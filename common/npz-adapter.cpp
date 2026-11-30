#include "npz-adapter.h"

#define STB_IMAGE_STATIC
#define STBI_ONLY_ZLIB
#define STBI_SUPPORT_ZLIB
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>

using json = nlohmann::json;

namespace {

// ---------------------------------------------------------------------------
// 1. IEEE-754 float16 + Little-Endian helpers
// ---------------------------------------------------------------------------

static inline uint16_t rd_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static inline uint32_t rd_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static inline uint64_t rd_u64(const uint8_t * p) {
    return (uint64_t) rd_u32(p) | ((uint64_t) rd_u32(p + 4) << 32);
}

static double fp16_to_f64(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    const uint32_t exp  = (uint32_t) (h >> 10) & 0x1fu;
    const uint32_t mant = (uint32_t) h & 0x3ffu;
    double val = 0.0;
    if (exp == 0) {
        val = std::ldexp((double) mant, -24);
    } else if (exp == 31) {
        val = mant == 0 ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    } else {
        val = std::ldexp((double) (mant | 0x400u), (int) exp - 25);
    }
    return sign ? -val : val;
}

static std::string str_trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) a++;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

static std::string str_lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static std::string str_alnum_key(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (std::isalnum((unsigned char) c)) {
            out.push_back((char) std::tolower((unsigned char) c));
        }
    }
    return out;
}

static void append_utf8(std::string & out, uint32_t cp) {
    if (cp == 0) return;
    if (cp <= 0x7Fu) {
        out.push_back((char) cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char) (0xC0u | (cp >> 6)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char) (0xE0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back((char) (0xF0u | (cp >> 18)));
        out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

// ---------------------------------------------------------------------------
// 2. Pickle-free `.npz` (ZIP) + `.npy` (v1/v2/v3) parser
// ---------------------------------------------------------------------------

struct npy_array {
    std::vector<int64_t> shape;
    std::vector<double>  f64;
    std::vector<uint8_t> raw_u8;
    std::string          str_val;
    bool                 is_string = false;

    int64_t ndim() const { return (int64_t) shape.size(); }
    int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
    int64_t cols() const { return shape.size() >= 2 ? shape[1] : (shape.empty() ? 1 : shape[0]); }
    size_t  size() const { return f64.size(); }

    std::vector<float> to_f32() const {
        std::vector<float> out(f64.size());
        for (size_t i = 0; i < f64.size(); ++i) out[i] = (float) f64[i];
        return out;
    }
};

static bool parse_npy_bytes(const uint8_t * buf, size_t len, npy_array & out, std::string * err) {
    if (len < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0) {
        if (err) *err = "invalid .npy magic header";
        return false;
    }
    const uint8_t major = buf[6];
    size_t hdr_off = 0;
    size_t hdr_len = 0;
    if (major == 1) {
        hdr_len = rd_u16(buf + 8);
        hdr_off = 10;
    } else if (major == 2 || major == 3) {
        if (len < 12) {
            if (err) *err = "truncated .npy v2 header";
            return false;
        }
        hdr_len = rd_u32(buf + 8);
        hdr_off = 12;
    } else {
        if (err) *err = "unsupported .npy major version";
        return false;
    }
    if (hdr_off + hdr_len > len) {
        if (err) *err = "corrupt .npy header length";
        return false;
    }

    const std::string hdr((const char *) (buf + hdr_off), hdr_len);
    const size_t data_off = hdr_off + hdr_len;
    const uint8_t * payload = buf + data_off;
    const size_t payload_len = len - data_off;

    auto extract_quoted = [&](const std::string & key) -> std::string {
        size_t kp = hdr.find(key);
        if (kp == std::string::npos) return "";
        size_t colon = hdr.find(':', kp + key.size());
        if (colon == std::string::npos) return "";
        size_t q1 = hdr.find_first_of("'\"", colon + 1);
        if (q1 == std::string::npos) return "";
        char qc = hdr[q1];
        size_t q2 = hdr.find(qc, q1 + 1);
        if (q2 == std::string::npos) return "";
        return hdr.substr(q1 + 1, q2 - q1 - 1);
    };

    const std::string descr = extract_quoted("'descr'");
    if (descr.empty()) {
        if (err) *err = "missing 'descr' in .npy header";
        return false;
    }
    if (descr.find('O') != std::string::npos) {
        if (err) *err = "refusing to load pickled object array ('O') — allow_pickle=False";
        return false;
    }
    if (descr[0] == '>') {
        if (err) *err = "big-endian .npy arrays are not supported: " + descr;
        return false;
    }

    bool fortran_order = false;
    {
        size_t fp = hdr.find("'fortran_order'");
        if (fp != std::string::npos) {
            size_t cp = hdr.find(':', fp);
            if (cp != std::string::npos) {
                std::string tail = str_trim(hdr.substr(cp + 1, 16));
                fortran_order = tail.rfind("True", 0) == 0;
            }
        }
    }

    out = npy_array{};
    {
        size_t sp = hdr.find("'shape'");
        size_t lp = sp != std::string::npos ? hdr.find('(', sp) : std::string::npos;
        size_t rp = lp != std::string::npos ? hdr.find(')', lp) : std::string::npos;
        if (lp == std::string::npos || rp == std::string::npos) {
            if (err) *err = "missing 'shape' tuple in .npy header";
            return false;
        }
        std::string inside = hdr.substr(lp + 1, rp - lp - 1);
        std::stringstream ss(inside);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            tok = str_trim(tok);
            if (!tok.empty()) {
                out.shape.push_back(std::stoll(tok));
            }
        }
    }

    size_t n_elem = 1;
    for (int64_t d : out.shape) {
        if (d < 0) {
            if (err) *err = "negative dimension in .npy shape";
            return false;
        }
        n_elem *= (size_t) d;
    }

    const char type_ch = descr.size() >= 2 ? descr[1] : descr[0];
    const int  item_sz = descr.size() >= 3 ? std::atoi(descr.c_str() + 2) : 1;

    if (type_ch == 'U') {
        const size_t n_chars = (size_t) std::max(item_sz, 0) * n_elem;
        if (payload_len < n_chars * 4) {
            if (err) *err = "truncated UTF-32 .npy string payload";
            return false;
        }
        out.is_string = true;
        out.str_val.reserve(n_chars);
        for (size_t i = 0; i < n_chars; ++i) {
            append_utf8(out.str_val, rd_u32(payload + i * 4));
        }
        return true;
    }
    if (type_ch == 'S' || type_ch == 'a') {
        const size_t n_bytes = (size_t) std::max(item_sz, 0) * n_elem;
        if (payload_len < n_bytes) {
            if (err) *err = "truncated ASCII .npy string payload";
            return false;
        }
        out.is_string = true;
        out.str_val.assign((const char *) payload, n_bytes);
        while (!out.str_val.empty() && out.str_val.back() == '\0') out.str_val.pop_back();
        return true;
    }

    if (item_sz <= 0 || payload_len < n_elem * (size_t) item_sz) {
        if (err) *err = "truncated numeric .npy payload for descr=" + descr;
        return false;
    }

    if (type_ch == 'u' && item_sz == 1) {
        out.raw_u8.assign(payload, payload + n_elem);
    }

    std::vector<double> tmp(n_elem, 0.0);
    for (size_t i = 0; i < n_elem; ++i) {
        const uint8_t * p = payload + i * (size_t) item_sz;
        if (type_ch == 'f' && item_sz == 2) {
            tmp[i] = fp16_to_f64(rd_u16(p));
        } else if (type_ch == 'f' && item_sz == 4) {
            float v = 0.0f;
            std::memcpy(&v, p, 4);
            tmp[i] = (double) v;
        } else if (type_ch == 'f' && item_sz == 8) {
            double v = 0.0;
            std::memcpy(&v, p, 8);
            tmp[i] = v;
        } else if ((type_ch == 'b' || type_ch == 'u') && item_sz == 1) {
            tmp[i] = (double) p[0];
        } else if (type_ch == 'i' && item_sz == 1) {
            tmp[i] = (double) (int8_t) p[0];
        } else if (type_ch == 'i' && item_sz == 2) {
            tmp[i] = (double) (int16_t) rd_u16(p);
        } else if (type_ch == 'u' && item_sz == 2) {
            tmp[i] = (double) rd_u16(p);
        } else if (type_ch == 'i' && item_sz == 4) {
            tmp[i] = (double) (int32_t) rd_u32(p);
        } else if (type_ch == 'u' && item_sz == 4) {
            tmp[i] = (double) rd_u32(p);
        } else if (type_ch == 'i' && item_sz == 8) {
            tmp[i] = (double) (int64_t) rd_u64(p);
        } else if (type_ch == 'u' && item_sz == 8) {
            tmp[i] = (double) rd_u64(p);
        } else {
            if (err) *err = "unsupported .npy dtype: " + descr;
            return false;
        }
    }

    if (fortran_order && out.shape.size() == 2 && n_elem > 0) {
        const int64_t r = out.shape[0];
        const int64_t c = out.shape[1];
        out.f64.resize(n_elem);
        for (int64_t i = 0; i < r; ++i) {
            for (int64_t j = 0; j < c; ++j) {
                out.f64[(size_t) i * (size_t) c + (size_t) j] = tmp[(size_t) j * (size_t) r + (size_t) i];
            }
        }
    } else {
        out.f64 = std::move(tmp);
    }

    return true;
}

struct npz_archive {
    std::map<std::string, npy_array> arrays;

    bool has(const std::string & k) const { return arrays.find(k) != arrays.end(); }

    const npy_array * get(const std::string & k) const {
        auto it = arrays.find(k);
        return it == arrays.end() ? nullptr : &it->second;
    }

    std::string get_string(const std::string & k) const {
        const npy_array * a = get(k);
        if (!a) return "";
        if (a->is_string) return a->str_val;
        if (!a->raw_u8.empty()) {
            return std::string((const char *) a->raw_u8.data(), a->raw_u8.size());
        }
        return "";
    }
};

static bool load_npz_from_bytes(const uint8_t * data, size_t size, npz_archive & out, std::string * err) {
    if (size < 22) {
        if (err) *err = "file too small to be a valid .npz ZIP archive";
        return false;
    }

    const size_t max_back = std::min(size, (size_t) 65557);
    size_t eocd = std::string::npos;
    for (size_t back = 22; back <= max_back; ++back) {
        const size_t pos = size - back;
        if (rd_u32(data + pos) == 0x06054b50u) {
            eocd = pos;
            break;
        }
    }
    if (eocd == std::string::npos) {
        if (err) *err = "could not find ZIP End-of-Central-Directory in .npz";
        return false;
    }

    uint64_t cd_count  = rd_u16(data + eocd + 10);
    uint64_t cd_size   = rd_u32(data + eocd + 12);
    uint64_t cd_offset = rd_u32(data + eocd + 16);

    if (eocd >= 20 && rd_u32(data + eocd - 20) == 0x07064b50u) {
        uint64_t z64_off = rd_u64(data + eocd - 12);
        if (z64_off + 56 <= size && rd_u32(data + z64_off) == 0x06064b50u) {
            cd_count  = rd_u64(data + z64_off + 32);
            cd_size   = rd_u64(data + z64_off + 40);
            cd_offset = rd_u64(data + z64_off + 48);
        }
    }

    if (cd_offset + cd_size > size) {
        if (err) *err = "corrupt ZIP central directory bounds in .npz";
        return false;
    }

    size_t cur = (size_t) cd_offset;
    for (uint64_t idx = 0; idx < cd_count && cur + 46 <= (size_t) (cd_offset + cd_size); ++idx) {
        if (rd_u32(data + cur) != 0x02014b50u) {
            if (err) *err = "invalid central directory entry signature in .npz";
            return false;
        }
        const uint16_t method    = rd_u16(data + cur + 10);
        uint64_t       comp_sz   = rd_u32(data + cur + 20);
        uint64_t       uncomp_sz = rd_u32(data + cur + 24);
        const uint16_t fname_len = rd_u16(data + cur + 28);
        const uint16_t extra_len = rd_u16(data + cur + 30);
        const uint16_t comm_len  = rd_u16(data + cur + 32);
        uint64_t       lh_off    = rd_u32(data + cur + 42);

        if (cur + 46 + fname_len + extra_len + comm_len > size) {
            if (err) *err = "truncated central directory entry in .npz";
            return false;
        }
        std::string name((const char *) (data + cur + 46), fname_len);

        const uint8_t * ex = data + cur + 46 + fname_len;
        size_t ep = 0;
        while (ep + 4 <= extra_len) {
            uint16_t tag = rd_u16(ex + ep);
            uint16_t sz  = rd_u16(ex + ep + 2);
            if (ep + 4 + sz > extra_len) break;
            if (tag == 0x0001u) {
                size_t zp = ep + 4;
                if (uncomp_sz == 0xFFFFFFFFu && zp + 8 <= ep + 4 + sz) { uncomp_sz = rd_u64(ex + zp); zp += 8; }
                if (comp_sz   == 0xFFFFFFFFu && zp + 8 <= ep + 4 + sz) { comp_sz   = rd_u64(ex + zp); zp += 8; }
                if (lh_off    == 0xFFFFFFFFu && zp + 8 <= ep + 4 + sz) { lh_off    = rd_u64(ex + zp); zp += 8; }
            }
            ep += 4 + sz;
        }
        cur += 46 + fname_len + extra_len + comm_len;

        if (name.size() < 4 || name.substr(name.size() - 4) != ".npy") {
            continue;
        }
        const std::string key = name.substr(0, name.size() - 4);

        if (lh_off + 30 > size || rd_u32(data + lh_off) != 0x04034b50u) {
            if (err) *err = "invalid local file header for " + name;
            return false;
        }
        const uint16_t l_fn_len = rd_u16(data + lh_off + 26);
        const uint16_t l_ex_len = rd_u16(data + lh_off + 28);
        const uint64_t pay_off  = lh_off + 30 + l_fn_len + l_ex_len;
        if (pay_off + comp_sz > size) {
            if (err) *err = "compressed payload out of bounds for " + name;
            return false;
        }

        npy_array arr;
        if (method == 0) {
            if (comp_sz != uncomp_sz) {
                if (err) *err = "size mismatch on stored ZIP entry " + name;
                return false;
            }
            if (!parse_npy_bytes(data + pay_off, (size_t) uncomp_sz, arr, err)) {
                return false;
            }
        } else if (method == 8) {
            std::vector<uint8_t> inflated((size_t) uncomp_sz);
            int got = -1;
            if (uncomp_sz > 0 && comp_sz <= (uint64_t) std::numeric_limits<int>::max() &&
                uncomp_sz <= (uint64_t) std::numeric_limits<int>::max()) {
                got = stbi_zlib_decode_noheader_buffer(
                        (char *) inflated.data(), (int) uncomp_sz,
                        (const char *) (data + pay_off), (int) comp_sz);
            }
            if (got < 0 || (uint64_t) got != uncomp_sz) {
                int out_len = 0;
                char * dyn = stbi_zlib_decode_noheader_malloc((const char *) (data + pay_off), (int) comp_sz, &out_len);
                if (!dyn || out_len < 0) {
                    if (dyn) free(dyn);
                    if (err) *err = "DEFLATE decompression failed on " + name;
                    return false;
                }
                bool ok = parse_npy_bytes((const uint8_t *) dyn, (size_t) out_len, arr, err);
                free(dyn);
                if (!ok) return false;
            } else {
                if (!parse_npy_bytes(inflated.data(), inflated.size(), arr, err)) {
                    return false;
                }
            }
        } else {
            if (err) *err = "unsupported ZIP compression method " + std::to_string(method) + " on " + name;
            return false;
        }
        out.arrays.emplace(key, std::move(arr));
    }

    return !out.arrays.empty();
}

// ---------------------------------------------------------------------------
// 3. Compact dense linear algebra helpers (double precision, K <= 64)
// ---------------------------------------------------------------------------

static double vec_norm(const std::vector<double> & v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

static double vec_dot(const std::vector<double> & a, const std::vector<double> & b) {
    const size_t n = std::min(a.size(), b.size());
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void project_off_rows(std::vector<double> & v, const std::vector<double> & B, int64_t n_rows, int64_t d) {
    if (n_rows <= 0 || d <= 0 || (int64_t) v.size() != d || (int64_t) B.size() < n_rows * d) return;
    std::vector<std::vector<double>> Q;
    Q.reserve((size_t) n_rows);
    for (int64_t r = 0; r < n_rows; ++r) {
        std::vector<double> u(B.begin() + r * d, B.begin() + (r + 1) * d);
        for (const auto & q : Q) {
            double c = vec_dot(u, q);
            for (int64_t j = 0; j < d; ++j) u[(size_t) j] -= c * q[(size_t) j];
        }
        double nrm = vec_norm(u);
        if (nrm > 1e-9) {
            for (double & x : u) x /= nrm;
            Q.push_back(std::move(u));
        }
    }
    for (const auto & q : Q) {
        double c = vec_dot(v, q);
        for (int64_t j = 0; j < d; ++j) v[(size_t) j] -= c * q[(size_t) j];
    }
}

// Orthonormalize `k` columns of row-major `(D, k)` matrix `M` in-place while preserving column signs.
static void orthonormalize_cols_sign_preserving(std::vector<double> & M, int32_t D, int32_t k) {
    if (D <= 0 || k <= 0 || (int64_t) M.size() < (int64_t) D * k) return;
    std::vector<std::vector<double>> orig((size_t) k, std::vector<double>((size_t) D, 0.0));
    for (int32_t j = 0; j < k; ++j) {
        for (int32_t d = 0; d < D; ++d) orig[(size_t) j][(size_t) d] = M[(size_t) d * k + j];
    }
    std::vector<std::vector<double>> Q((size_t) k);
    for (int32_t j = 0; j < k; ++j) {
        std::vector<double> u = orig[(size_t) j];
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t i = 0; i < j; ++i) {
                const double c = vec_dot(u, Q[(size_t) i]);
                for (int32_t d = 0; d < D; ++d) u[(size_t) d] -= c * Q[(size_t) i][(size_t) d];
            }
        }
        double nrm = vec_norm(u);
        if (nrm > 1e-10) {
            for (double & x : u) x /= nrm;
            if (vec_dot(u, orig[(size_t) j]) < 0.0) {
                for (double & x : u) x = -x;
            }
        }
        Q[(size_t) j] = std::move(u);
    }
    for (int32_t d = 0; d < D; ++d) {
        for (int32_t j = 0; j < k; ++j) {
            M[(size_t) d * k + j] = Q[(size_t) j][(size_t) d];
        }
    }
}

static bool solve_linear(int n, int nrhs, std::vector<double> A, std::vector<double> & B) {
    if (n <= 0) return true;
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double best = std::fabs(A[(size_t) k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::fabs(A[(size_t) i * n + k]);
            if (v > best) { best = v; piv = i; }
        }
        if (best < 1e-15) return false;
        if (piv != k) {
            for (int j = k; j < n; ++j) std::swap(A[(size_t) k * n + j], A[(size_t) piv * n + j]);
            for (int j = 0; j < nrhs; ++j) std::swap(B[(size_t) k * nrhs + j], B[(size_t) piv * nrhs + j]);
        }
        const double inv_diag = 1.0 / A[(size_t) k * n + k];
        for (int i = k + 1; i < n; ++i) {
            const double f = A[(size_t) i * n + k] * inv_diag;
            if (f == 0.0) continue;
            for (int j = k; j < n; ++j) A[(size_t) i * n + j] -= f * A[(size_t) k * n + j];
            for (int j = 0; j < nrhs; ++j) B[(size_t) i * nrhs + j] -= f * B[(size_t) k * nrhs + j];
        }
    }
    for (int k = n - 1; k >= 0; --k) {
        const double inv_diag = 1.0 / A[(size_t) k * n + k];
        for (int j = 0; j < nrhs; ++j) {
            double s = B[(size_t) k * nrhs + j];
            for (int m = k + 1; m < n; ++m) s -= A[(size_t) k * n + m] * B[(size_t) m * nrhs + j];
            B[(size_t) k * nrhs + j] = s * inv_diag;
        }
    }
    return true;
}

static std::vector<double> invert_spd(int n, const std::vector<double> & S, double eps = 1e-12) {
    std::vector<double> A = S;
    for (int i = 0; i < n; ++i) A[(size_t) i * n + i] += eps;
    std::vector<double> I((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) I[(size_t) i * n + i] = 1.0;
    solve_linear(n, n, std::move(A), I);
    return I;
}

static std::vector<double> invert_square(int n, const std::vector<double> & S) {
    std::vector<double> A = S;
    std::vector<double> I((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) I[(size_t) i * n + i] = 1.0;
    if (!solve_linear(n, n, std::move(A), I)) {
        for (int i = 0; i < n; ++i) I[(size_t) i * n + i] = 1.0;
    }
    return I;
}

static void sym_eigh(int n, std::vector<double> A, std::vector<double> & evals, std::vector<double> & V) {
    V.assign((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) V[(size_t) i * n + i] = 1.0;
    for (int sweep = 0; sweep < 80; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                off += std::fabs(A[(size_t) p * n + q]);
            }
        }
        if (off < 1e-14) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[(size_t) p * n + q];
                if (std::fabs(apq) < 1e-15) continue;
                double app = A[(size_t) p * n + p];
                double aqq = A[(size_t) q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t   = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                          : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[(size_t) p * n + p] = app - t * apq;
                A[(size_t) q * n + q] = aqq + t * apq;
                A[(size_t) p * n + q] = A[(size_t) q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t) r * n + p];
                    double arq = A[(size_t) r * n + q];
                    A[(size_t) r * n + p] = A[(size_t) p * n + r] = c * arp - s * arq;
                    A[(size_t) r * n + q] = A[(size_t) q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = V[(size_t) r * n + p];
                    double vrq = V[(size_t) r * n + q];
                    V[(size_t) r * n + p] = c * vrp - s * vrq;
                    V[(size_t) r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize((size_t) n);
    for (int i = 0; i < n; ++i) evals[(size_t) i] = A[(size_t) i * n + i];
}

static std::vector<double> sym_pinv(int n, const std::vector<double> & S, double rcond = 1e-12) {
    std::vector<double> sym((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            sym[(size_t) i * n + j] = 0.5 * (S[(size_t) i * n + j] + S[(size_t) j * n + i]);
        }
    }
    std::vector<double> ev, V;
    sym_eigh(n, sym, ev, V);
    double max_ev = 0.0;
    for (double x : ev) max_ev = std::max(max_ev, std::fabs(x));
    const double cutoff = rcond * std::max(max_ev, 1e-15);
    std::vector<double> out((size_t) n * n, 0.0);
    for (int k = 0; k < n; ++k) {
        if (std::fabs(ev[(size_t) k]) <= cutoff) continue;
        const double inv_l = 1.0 / ev[(size_t) k];
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                out[(size_t) i * n + j] += V[(size_t) i * n + k] * inv_l * V[(size_t) j * n + k];
            }
        }
    }
    return out;
}

static std::vector<double> info_gain_matrix(int n, const std::vector<double> & info, double deattenuate = 0.55, bool inverse = false) {
    std::vector<double> out((size_t) n * n, 0.0);
    if ((int) info.size() != n * n) {
        for (int i = 0; i < n; ++i) out[(size_t) i * n + i] = 1.0;
        return out;
    }
    std::vector<double> sym((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            sym[(size_t) i * n + j] = 0.5 * (info[(size_t) i * n + j] + info[(size_t) j * n + i]);
        }
    }
    std::vector<double> ev, V;
    sym_eigh(n, sym, ev, V);
    for (int k = 0; k < n; ++k) {
        const double ev_pos = std::max(ev[(size_t) k], 0.0);
        const double gain   = (1.0 + ev_pos) / (ev_pos + 0.35);
        const double blend  = 1.0 + deattenuate * (std::min(gain, 2.2) - 1.0);
        const double sc     = inverse ? (1.0 / blend) : blend;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                out[(size_t) i * n + j] += V[(size_t) i * n + k] * sc * V[(size_t) j * n + k];
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 4. Structured domain models inside `llama_npz_bundle::impl`
// ---------------------------------------------------------------------------

struct glasses_observer {
    std::string         name;
    int32_t             d_native = 0;
    int32_t             k_shared = 0;
    int32_t             r_drift  = 0;
    std::vector<double> mu;       // [D]
    std::vector<double> W_solo;   // [K, D]
    std::vector<double> A_native; // [D, K]
    std::vector<double> post_cov; // [K, K]
    std::vector<double> info;     // [K, K]
    std::vector<double> U_drift;  // [D, r_drift]
};

struct pontryagin_flow_data {
    int32_t             k_dim   = 0;
    int32_t             n_steps = 0;
    int32_t             m_feat  = 0;
    std::vector<double> omegas;
    std::vector<double> L_0;        // [K, K]
    std::vector<double> U_steps;    // [n_steps, K, M]
    std::vector<double> T_base;     // [K, K]
    std::vector<double> T_base_inv; // [K, K]
    std::vector<double> b_base;     // [K]

    void velocity_and_jac(const std::vector<double> & m, int s_idx, std::vector<double> & v, std::vector<double> & J) const {
        const int K = k_dim;
        const int M = m_feat;
        std::vector<double> phi((size_t) M, 0.0);
        phi[0] = 1.0;
        for (int j = 0; j < K; ++j) phi[(size_t) (1 + j)] = m[(size_t) j];

        const double * U_s = U_steps.data() + (size_t) s_idx * (size_t) K * (size_t) M;
        J.assign((size_t) K * K, 0.0);
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                J[(size_t) i * K + j] = L_0[(size_t) i * K + j] + U_s[(size_t) i * M + 1 + j];
            }
        }

        int offset = 1 + K;
        for (double wf : omegas) {
            for (int j = 0; j < K; ++j) {
                const double wx = wf * m[(size_t) j];
                const double cw = std::cos(wx);
                const double sw = std::sin(wx);
                phi[(size_t) (offset + j)]     = cw;
                phi[(size_t) (offset + K + j)] = sw;
                for (int i = 0; i < K; ++i) {
                    const double u_c  = U_s[(size_t) i * M + offset + j];
                    const double u_sn = U_s[(size_t) i * M + offset + K + j];
                    J[(size_t) i * K + j] += wf * (-u_c * sw + u_sn * cw);
                }
            }
            offset += 2 * K;
        }

        v.assign((size_t) K, 0.0);
        for (int i = 0; i < K; ++i) {
            double acc = 0.0;
            for (int j = 0; j < K; ++j) acc += L_0[(size_t) i * K + j] * m[(size_t) j];
            for (int c = 0; c < M; ++c) acc += U_s[(size_t) i * M + c] * phi[(size_t) c];
            v[(size_t) i] = acc;
        }
    }

    std::vector<double> midpoint_step(const std::vector<double> & x_in, int s_idx, double dt) const {
        const int K = k_dim;
        std::vector<double> m = x_in;
        std::vector<double> v, J;
        for (int fp = 0; fp < 5; ++fp) {
            velocity_and_jac(m, s_idx, v, J);
            std::vector<double> res((size_t) K, 0.0);
            double max_res = 0.0;
            for (int i = 0; i < K; ++i) {
                res[(size_t) i] = m[(size_t) i] - x_in[(size_t) i] - 0.5 * dt * v[(size_t) i];
                max_res = std::max(max_res, std::fabs(res[(size_t) i]));
            }
            if (max_res < 1e-14) break;
            std::vector<double> lhs((size_t) K * K, 0.0);
            for (int i = 0; i < K; ++i) {
                for (int j = 0; j < K; ++j) {
                    lhs[(size_t) i * K + j] = (i == j ? 1.0 : 0.0) - 0.5 * dt * J[(size_t) i * K + j];
                }
            }
            if (!solve_linear(K, 1, std::move(lhs), res)) break;
            for (int i = 0; i < K; ++i) m[(size_t) i] -= res[(size_t) i];
        }
        std::vector<double> out((size_t) K);
        for (int i = 0; i < K; ++i) out[(size_t) i] = 2.0 * m[(size_t) i] - x_in[(size_t) i];
        return out;
    }

    std::vector<double> forward_one(const std::vector<double> & z0) const {
        const int K = k_dim;
        std::vector<double> cur = b_base;
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) cur[(size_t) i] += T_base[(size_t) i * K + j] * z0[(size_t) j];
        }
        if (n_steps <= 0) return cur;
        const double dt = 1.0 / (double) n_steps;
        for (int s = 0; s < n_steps; ++s) cur = midpoint_step(cur, s, dt);
        return cur;
    }

    std::vector<double> inverse_one(const std::vector<double> & x1) const {
        const int K = k_dim;
        std::vector<double> cur = x1;
        if (n_steps > 0) {
            const double dt = -1.0 / (double) n_steps;
            for (int s = n_steps - 1; s >= 0; --s) cur = midpoint_step(cur, s, dt);
        }
        std::vector<double> diff((size_t) K), z0((size_t) K, 0.0);
        for (int i = 0; i < K; ++i) diff[(size_t) i] = cur[(size_t) i] - b_base[(size_t) i];
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) z0[(size_t) i] += T_base_inv[(size_t) i * K + j] * diff[(size_t) j];
        }
        return z0;
    }
};

struct carto_model_entry {
    std::string         alias;
    int32_t             d_native    = 0;
    int32_t             n_states    = 0;
    int32_t             birth_layer = 1;
    int32_t             peak_layer  = 1;
    int32_t             layer       = 1; // 1-based Cartography state index (1..n_layer)
    std::string         operator_gate = "any";
    double              peak_auroc  = 0.0;
    double              ker_drop    = 0.0;
    std::vector<double> U_native;    // [D, 2] orthonormal Stiefel plane
    std::vector<double> w_native;    // [D]
    double              b_native    = 0.0;
    std::vector<double> mu_native;   // [D]
    std::vector<double> coord_scale; // [2]
    std::vector<double> coord_shift; // [2]
};

struct carto_space_data {
    std::string                             space_id;
    std::string                             title;
    std::string                             domain;
    std::string                             bundle_role;
    std::string                             topology;
    std::string                             steering_law;
    std::string                             grounding_status;
    std::string                             detailed_description;
    std::string                             low_pole;
    std::string                             high_pole;
    std::vector<std::string>                forbidden_actions;
    std::vector<double>                     shared_V_blind64; // [64, 2]
    std::vector<double>                     shared_w_blind64; // [64]
    double                                  shared_b_blind64 = 0.0;
    std::vector<double>                     centroids_xy;     // [C, 2]
    std::vector<std::string>                centroid_labels;
    std::map<std::string, carto_model_entry> models;
};

struct carto_gauge_spec {
    std::string id;
    std::string title;
    std::string low_pole;
    std::string high_pole;
    int32_t     recommended_layer = 1; // 1-based Cartography state index
};

struct carto_lens_model {
    std::string                   name;
    int32_t                       n_states = 0;
    int32_t                       d_native = 0;
    int32_t                       r_sink   = 0;
    std::vector<double>           W_proj;       // [n_states, D, 64]
    std::vector<double>           b_proj;       // [n_states, 64]
    std::vector<double>           U_sink_scrub; // [n_states, 64, r_sink], orthonormal per state
    std::vector<carto_gauge_spec> align_meta;
    int32_t                       align_n_states = 0;
    std::vector<double>           align_weights; // [G, align_n_states, 64]
    std::vector<double>           align_bias;    // [G, align_n_states]
};

struct dial_bank_data {
    int32_t                  dim = 0;
    std::vector<std::string> names;
    std::vector<double>      global_mean; // [D]
    std::vector<double>      cov;         // [D, D] (empty if only diag_cov stored)
    std::vector<double>      diag_cov;    // [D]
    std::vector<double>      W;           // [D, M]
    std::vector<double>      H;           // [D, M]
    std::vector<double>      G;           // [D, M]
    std::vector<double>      Dbio;        // [D, M]
    std::vector<double>      stds;        // [M]

    int index_of(const std::string & nm) const {
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == nm || str_lower(names[i]) == str_lower(nm)) return (int) i;
        }
        return -1;
    }

    std::vector<double> direction_sd(int j) const {
        const size_t m = names.size();
        std::vector<double> out((size_t) dim, 0.0);
        if (j < 0 || (size_t) j >= m) return out;
        const double sc = stds[(size_t) j];
        for (int32_t d = 0; d < dim; ++d) {
            out[(size_t) d] = Dbio[(size_t) d * m + (size_t) j] * sc;
        }
        return out;
    }

    std::map<std::string, double> read_sd(const std::vector<double> & h) const {
        std::map<std::string, double> out;
        if ((int32_t) h.size() != dim) return out;
        const size_t m = names.size();
        for (size_t j = 0; j < m; ++j) {
            double dot = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                dot += (h[(size_t) d] - global_mean[(size_t) d]) * W[(size_t) d * m + j];
            }
            out[names[j]] = dot / std::max(stds[j], 1e-12);
        }
        return out;
    }

    void decouple(std::vector<double> & delta, const std::vector<std::string> & pins) const {
        if (pins.empty() || (int32_t) delta.size() != dim) return;
        std::vector<int> pidx;
        for (const auto & pn : pins) {
            int j = index_of(pn);
            if (j >= 0 && std::find(pidx.begin(), pidx.end(), j) == pidx.end()) pidx.push_back(j);
        }
        if (pidx.empty()) return;
        const int p = (int) pidx.size();
        const size_t m = names.size();

        auto sigma_mul = [&](const std::vector<double> & v) -> std::vector<double> {
            std::vector<double> sv((size_t) dim, 0.0);
            if ((int64_t) cov.size() == (int64_t) dim * dim) {
                for (int32_t r = 0; r < dim; ++r) {
                    double s = 0.0;
                    const double * row = cov.data() + (size_t) r * dim;
                    for (int32_t c = 0; c < dim; ++c) s += row[c] * v[(size_t) c];
                    sv[(size_t) r] = s;
                }
            } else if ((int32_t) diag_cov.size() == dim) {
                for (int32_t r = 0; r < dim; ++r) sv[(size_t) r] = diag_cov[(size_t) r] * v[(size_t) r];
            } else {
                sv = v;
            }
            return sv;
        };

        std::vector<std::vector<double>> sw((size_t) p);
        for (int a = 0; a < p; ++a) {
            std::vector<double> wa((size_t) dim);
            for (int32_t d = 0; d < dim; ++d) wa[(size_t) d] = W[(size_t) d * m + (size_t) pidx[(size_t) a]];
            sw[(size_t) a] = sigma_mul(wa);
        }

        std::vector<double> gram((size_t) p * p, 0.0);
        double tr = 0.0;
        for (int a = 0; a < p; ++a) {
            for (int b = 0; b < p; ++b) {
                double s = 0.0;
                for (int32_t d = 0; d < dim; ++d) {
                    s += W[(size_t) d * m + (size_t) pidx[(size_t) a]] * sw[(size_t) b][(size_t) d];
                }
                gram[(size_t) a * p + b] = s;
                if (a == b) tr += s;
            }
        }
        const double eps = 1e-8 * std::max(tr / std::max(p, 1), 1.0);
        for (int a = 0; a < p; ++a) gram[(size_t) a * p + a] += eps;

        std::vector<double> rhs((size_t) p, 0.0);
        for (int a = 0; a < p; ++a) {
            double s = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                s += W[(size_t) d * m + (size_t) pidx[(size_t) a]] * delta[(size_t) d];
            }
            rhs[(size_t) a] = s;
        }
        if (!solve_linear(p, 1, gram, rhs)) return;
        for (int a = 0; a < p; ++a) {
            for (int32_t d = 0; d < dim; ++d) {
                delta[(size_t) d] -= sw[(size_t) a][(size_t) d] * rhs[(size_t) a];
            }
        }
    }
};

struct stance_bank_data {
    std::string              model_name;
    int32_t                  dim = 0;
    std::vector<std::string> stances;
    std::vector<double>      neutral_mean; // [D]
    std::vector<double>      unit_dirs;    // [K, D]
    std::vector<double>      step_norms;   // [K]
    std::vector<double>      common_axis;  // [D]
    bool                     deconfounded = false;

    int index_of(const std::string & nm) const {
        for (size_t i = 0; i < stances.size(); ++i) {
            if (stances[i] == nm || str_lower(stances[i]) == str_lower(nm)) return (int) i;
        }
        return -1;
    }
};

struct model_port_data {
    std::string         name;
    int32_t             obs_dim = 0;
    int32_t             k_bus   = 0;
    int32_t             n_dyn   = 0;
    std::vector<double> mu;            // [D]
    std::vector<double> A;             // [D, K]
    std::vector<double> wls_decoder;   // [K, D]
    std::vector<double> poe_filter;    // [K, D]
    std::vector<double> poe_precision; // [K, K]
    std::vector<double> enc_bias;      // [K] or empty
    std::vector<double> poe_bias;      // [K] or empty
    std::vector<double> dyn_basis;     // [n_dyn, D]
    double              heldout_r2 = 0.0;
};

struct manifold_locus_data {
    std::string              id;
    std::string              title;
    int32_t                  layer = 0;
    int32_t                  k_amb = 0;
    int32_t                  d_int = 0;
    std::vector<std::string> coord_names;
    std::vector<double>      Q;       // [k_amb, D]
    std::vector<double>      mu;      // [D]
    int32_t                  n_fw_w = 0;
    std::vector<double>      fw_w;    // [n_fw_w, d_int]
    std::vector<double>      fw_C;    // [d_int + 2*n_fw_w, k_amb]
    std::vector<double>      fw_b;    // [k_amb]
    int32_t                  n_iv_w = 0;
    std::vector<double>      iv_w;    // [n_iv_w, k_amb]
    std::vector<double>      iv_C;    // [k_amb + 2*n_iv_w, d_int]
    std::vector<double>      inv_b;   // [d_int]
    std::vector<double>      low_values;
    std::vector<double>      high_values;
    std::vector<double>      pole_u_lo;
    std::vector<double>      pole_u_hi;
    double                   sigma_perp = 1.0;

    std::vector<double> eval_gamma(const std::vector<double> & u) const {
        const int m_phi = d_int + 2 * n_fw_w;
        std::vector<double> phi((size_t) m_phi, 0.0);
        for (int a = 0; a < d_int; ++a) phi[(size_t) a] = u[(size_t) a];
        for (int w = 0; w < n_fw_w; ++w) {
            double ang = 0.0;
            for (int a = 0; a < d_int; ++a) ang += u[(size_t) a] * fw_w[(size_t) w * d_int + a];
            phi[(size_t) (d_int + w)]          = std::cos(ang);
            phi[(size_t) (d_int + n_fw_w + w)] = std::sin(ang);
        }
        std::vector<double> gam = fw_b;
        for (int m = 0; m < m_phi; ++m) {
            for (int k = 0; k < k_amb; ++k) {
                gam[(size_t) k] += phi[(size_t) m] * fw_C[(size_t) m * k_amb + k];
            }
        }
        return gam;
    }

    std::vector<double> eval_jac_1d(double u0) const {
        std::vector<double> jac((size_t) k_amb, 0.0);
        for (int k = 0; k < k_amb; ++k) jac[(size_t) k] += fw_C[(size_t) k];
        for (int w = 0; w < n_fw_w; ++w) {
            double om  = fw_w[(size_t) w];
            double ang = u0 * om;
            double dc  = -std::sin(ang) * om;
            double ds  =  std::cos(ang) * om;
            for (int k = 0; k < k_amb; ++k) {
                jac[(size_t) k] += dc * fw_C[(size_t) (1 + w) * k_amb + k]
                                 + ds * fw_C[(size_t) (1 + n_fw_w + w) * k_amb + k];
            }
        }
        return jac;
    }

    void decode(const std::vector<double> & h_clean, int32_t d_hid,
                std::vector<double> & u_phys, double & off_ratio) const {
        std::vector<double> z((size_t) k_amb, 0.0);
        for (int k = 0; k < k_amb; ++k) {
            double s = 0.0;
            const double * qrow = Q.data() + (size_t) k * d_hid;
            for (int32_t d = 0; d < d_hid; ++d) s += (h_clean[(size_t) d] - mu[(size_t) d]) * qrow[d];
            z[(size_t) k] = s;
        }
        const int m_inv = k_amb + 2 * n_iv_w;
        std::vector<double> phi_z((size_t) m_inv, 0.0);
        for (int k = 0; k < k_amb; ++k) phi_z[(size_t) k] = z[(size_t) k];
        for (int w = 0; w < n_iv_w; ++w) {
            double ang = 0.0;
            for (int k = 0; k < k_amb; ++k) ang += z[(size_t) k] * iv_w[(size_t) w * k_amb + k];
            phi_z[(size_t) (k_amb + w)]          = std::cos(ang);
            phi_z[(size_t) (k_amb + n_iv_w + w)] = std::sin(ang);
        }
        std::vector<double> u_hat = inv_b;
        for (int m = 0; m < m_inv; ++m) {
            for (int a = 0; a < d_int; ++a) {
                u_hat[(size_t) a] += phi_z[(size_t) m] * iv_C[(size_t) m * d_int + a];
            }
        }

        if (d_int == 1 && n_fw_w > 0) {
            double max_om = 0.0;
            for (double x : fw_w) max_om = std::max(max_om, std::fabs(x));
            const int n_grid = std::max(65, (int) std::ceil(24.0 * max_om));
            double best_d2 = std::numeric_limits<double>::infinity();
            double best_ug = 0.0;
            for (int gi = 0; gi < n_grid; ++gi) {
                double ug = -1.15 + 2.30 * (double) gi / (double) (n_grid - 1);
                auto gg = eval_gamma({ug});
                double d2 = 0.0;
                for (int k = 0; k < k_amb; ++k) { double df = z[(size_t) k] - gg[(size_t) k]; d2 += df * df; }
                if (d2 < best_d2) { best_d2 = d2; best_ug = ug; }
            }
            double uh = std::clamp(u_hat[0], -1.35, 1.35);
            auto gh = eval_gamma({uh});
            double err_h = 0.0;
            for (int k = 0; k < k_amb; ++k) { double df = z[(size_t) k] - gh[(size_t) k]; err_h += df * df; }
            double uc = err_h < best_d2 ? uh : best_ug;
            for (int it = 0; it < 2; ++it) {
                auto gc = eval_gamma({uc});
                auto jc = eval_jac_1d(uc);
                double num = 0.0, den = 1e-4;
                for (int k = 0; k < k_amb; ++k) {
                    num += (z[(size_t) k] - gc[(size_t) k]) * jc[(size_t) k];
                    den += jc[(size_t) k] * jc[(size_t) k];
                }
                uc = std::clamp(uc + num / den, -1.5, 1.5);
            }
            u_hat[0] = uc;
        }

        std::vector<double> u_clamped((size_t) d_int);
        for (int a = 0; a < d_int; ++a) u_clamped[(size_t) a] = std::clamp(u_hat[(size_t) a], -1.5, 1.5);
        auto gf = eval_gamma(u_clamped);
        double d2 = 0.0;
        for (int k = 0; k < k_amb; ++k) { double df = z[(size_t) k] - gf[(size_t) k]; d2 += df * df; }
        off_ratio = std::sqrt(d2) / std::max(sigma_perp, 1e-6);

        u_phys.resize((size_t) d_int);
        for (int a = 0; a < d_int; ++a) {
            double plo = a < (int) pole_u_lo.size() ? pole_u_lo[(size_t) a] : -1.0;
            double phi = a < (int) pole_u_hi.size() ? pole_u_hi[(size_t) a] :  1.0;
            double sp  = std::fabs(phi - plo) >= 1e-9 ? (phi - plo) : 2.0;
            double lv  = a < (int) low_values.size()  ? low_values[(size_t) a]  : -1.0;
            double hv  = a < (int) high_values.size() ? high_values[(size_t) a] :  1.0;
            u_phys[(size_t) a] = lv + ((u_hat[(size_t) a] - plo) / sp) * (hv - lv);
        }
    }

    std::vector<double> chord_direction(int coord_idx, int32_t d_hid) const {
        std::vector<double> ulo((size_t) d_int, 0.0), uhi((size_t) d_int, 0.0);
        if (coord_idx >= 0 && coord_idx < d_int) {
            ulo[(size_t) coord_idx] = -1.0;
            uhi[(size_t) coord_idx] =  1.0;
        }
        auto glo = eval_gamma(ulo);
        auto ghi = eval_gamma(uhi);
        const double lv = coord_idx < (int) low_values.size()  ? low_values[(size_t) coord_idx]  : -1.0;
        const double hv = coord_idx < (int) high_values.size() ? high_values[(size_t) coord_idx] :  1.0;
        const double span = std::max(std::fabs(hv - lv), 1e-6);
        std::vector<double> vec((size_t) d_hid, 0.0);
        for (int k = 0; k < k_amb; ++k) {
            const double dg = (ghi[(size_t) k] - glo[(size_t) k]) / span;
            const double * qrow = Q.data() + (size_t) k * d_hid;
            for (int32_t d = 0; d < d_hid; ++d) vec[(size_t) d] += dg * qrow[d];
        }
        if (vec_norm(vec) <= 1e-12 && k_amb > 0) {
            vec.assign(Q.begin(), Q.begin() + d_hid);
        }
        return vec;
    }
};

struct direction_bank_data {
    std::string                      model_name;
    int32_t                          hidden_size = 0;
    int32_t                          num_layers  = 0;
    std::map<int32_t, std::pair<int32_t, std::vector<double>>> scrubbers;
    std::vector<manifold_locus_data> loci;
};

struct axis_layer_stat {
    std::vector<double> wdir;
    std::vector<double> ndir;
    std::vector<double> mean0;
    double wsz = 1.0, wb = 0.0, nsz = 1.0, nb = 0.0;
};

struct calibrated_scale_data {
    std::string         name;
    std::vector<double> dir;
    double              lo = 0.0;
    double              hi = 1.0;
    int32_t             layer = -1;

    double score(const std::vector<double> & x) const {
        const double sp = std::fabs(hi - lo) >= 1e-12 ? (hi - lo) : 1e-12;
        return (vec_dot(x, dir) - lo) / sp;
    }
};

struct observer_layer_unit {
    int32_t             layer = 0;
    std::string         name;
    int32_t             n_sinks = 0;
    int32_t             d_obs   = 0;
    std::vector<double> sink_basis;
    std::vector<double> W_in;
    std::vector<double> b_in;
    std::vector<double> core_A;
    std::vector<double> core_Psi_inv;
    std::vector<double> AtPinv;
};

struct observer_bundle_data {
    std::string                               model_name;
    int32_t                                   hidden_size = 0;
    int32_t                                   num_layers  = 0;
    int32_t                                   k_shared    = 0;
    std::vector<observer_layer_unit>          observers;
    std::vector<double>                       cov_O;
    std::vector<double>                       F_pinv;
    std::vector<double>                       regime_mat;
    std::vector<double>                       guard_mean;
    std::vector<double>                       guard_prec;
    double                                    guard_radius    = 1.0;
    double                                    regime_center   = 0.0;
    double                                    regime_scale    = 1.0;
    double                                    conflict_center = 0.0;
    double                                    conflict_scale  = 1.0;
    int32_t                                   epist_layer_a   = 0;
    int32_t                                   epist_layer_b   = 0;
    std::map<std::string, calibrated_scale_data> epist_scales;
    bool                                      has_confab = false;
    calibrated_scale_data                     confab_scale;
    bool                                      has_latent_dials = false;
    dial_bank_data                            latent_dials;
    std::map<std::string, std::map<int32_t, axis_layer_stat>> axis_stats;
    std::map<int32_t, dial_bank_data>         layer_dials;
    std::map<std::string, std::vector<int32_t>> steer_layers_by_dial;
    std::map<std::string, std::map<int32_t, double>> steer_weights_by_dial;
    bool                                      has_dir_bank = false;
    direction_bank_data                       dir_bank;
};

static bool parse_direction_bank(const npz_archive & z, const std::string & pfx,
                                 direction_bank_data & out, std::string * err) {
    const std::string mstr = z.get_string(pfx + "meta_json");
    if (mstr.empty()) {
        if (err) *err = "missing " + pfx + "meta_json for DirectionBank";
        return false;
    }
    json meta = json::parse(mstr, nullptr, false);
    if (meta.is_discarded()) {
        if (err) *err = "invalid JSON in " + pfx + "meta_json";
        return false;
    }
    out.model_name  = meta.value("model_name", "model");
    out.hidden_size = meta.value("hidden_size", 0);
    out.num_layers  = meta.value("num_layers", 0);

    if (meta.contains("scrub_layers") && meta["scrub_layers"].is_array()) {
        for (const auto & lv : meta["scrub_layers"]) {
            int32_t lyr = lv.get<int32_t>();
            const npy_array * sb = z.get(pfx + "scrub_L" + std::to_string(lyr));
            if (sb && sb->ndim() == 2) {
                out.scrubbers[lyr] = { (int32_t) sb->shape[0], sb->f64 };
            }
        }
    }

    if (meta.contains("loci") && meta["loci"].is_array()) {
        int i = 0;
        for (const auto & lm : meta["loci"]) {
            const std::string lp = pfx + "loc_" + std::to_string(i++) + "_";
            const npy_array * aQ   = z.get(lp + "Q");
            const npy_array * amu  = z.get(lp + "mu");
            const npy_array * afww = z.get(lp + "fw_w");
            const npy_array * afwC = z.get(lp + "fw_C");
            const npy_array * afwb = z.get(lp + "fw_b");
            const npy_array * aivw = z.get(lp + "iv_w");
            const npy_array * aivC = z.get(lp + "iv_C");
            const npy_array * aivb = z.get(lp + "iv_b");
            if (!aQ || !amu || !afww || !afwC || !afwb || !aivw || !aivC || !aivb) continue;

            manifold_locus_data loc;
            loc.id    = lm.value("id", "loc");
            loc.title = lm.value("title", loc.id);
            loc.layer = lm.value("layer", 0);
            for (const auto & cn : lm["coord_names"]) loc.coord_names.push_back(cn.get<std::string>());
            loc.d_int = (int32_t) loc.coord_names.size();
            loc.k_amb = (int32_t) aQ->shape[0];
            loc.Q     = aQ->f64;
            loc.mu    = amu->f64;
            loc.n_fw_w = afww->ndim() >= 2 ? (int32_t) afww->shape[0] : 0;
            loc.fw_w   = afww->f64;
            loc.fw_C   = afwC->f64;
            loc.fw_b   = afwb->f64;
            loc.n_iv_w = aivw->ndim() >= 2 ? (int32_t) aivw->shape[0] : 0;
            loc.iv_w   = aivw->f64;
            loc.iv_C   = aivC->f64;
            loc.inv_b  = aivb->f64;
            if (lm.contains("low_values"))  for (const auto & x : lm["low_values"])  loc.low_values.push_back(x.get<double>());
            if (lm.contains("high_values")) for (const auto & x : lm["high_values"]) loc.high_values.push_back(x.get<double>());
            if (lm.contains("pole_u_lo"))   for (const auto & x : lm["pole_u_lo"])   loc.pole_u_lo.push_back(x.get<double>());
            if (lm.contains("pole_u_hi"))   for (const auto & x : lm["pole_u_hi"])   loc.pole_u_hi.push_back(x.get<double>());
            loc.sigma_perp = lm.value("sigma_perp", 1.0);
            out.loci.push_back(std::move(loc));
        }
    }
    return true;
}

static bool parse_dial_bank_archive(const npz_archive & z, const json & meta, dial_bank_data & db) {
    db.dim = meta.value("dim", 0);
    db.names.clear();
    for (const auto & nm : meta["names"]) db.names.push_back(nm.get<std::string>());
    const npy_array * am  = z.get("global_mean");
    const npy_array * ac  = z.get("cov");
    const npy_array * aw  = z.get("readout_filters");
    const npy_array * ah  = z.get("haufe_dirs");
    const npy_array * ag  = z.get("gram_schmidt_dirs");
    const npy_array * adb = z.get("biorthogonal_dirs");
    const npy_array * asd = z.get("attr_stds");
    if (!am || !aw || !adb || !asd) return false;
    db.global_mean = am->f64;
    if (ac) db.cov = ac->f64;
    db.W    = aw->f64;
    db.H    = ah ? ah->f64 : adb->f64;
    db.G    = ag ? ag->f64 : adb->f64;
    db.Dbio = adb->f64;
    db.stds = asd->f64;
    return true;
}

static std::vector<carto_gauge_spec> parse_gauge_meta_json(const std::string & s) {
    std::vector<carto_gauge_spec> out;
    if (s.empty()) return out;
    json j = json::parse(s, nullptr, false);
    if (j.is_discarded() || !j.is_array()) return out;
    for (const auto & item : j) {
        carto_gauge_spec g;
        g.id                = item.value("id", "");
        g.title             = item.value("title", g.id);
        g.low_pole          = item.value("low_pole", "");
        g.high_pole         = item.value("high_pole", "");
        g.recommended_layer = item.value("recommended_layer", 1);
        out.push_back(std::move(g));
    }
    return out;
}

static std::vector<std::string> model_hint_strings(const std::string & sel, const llama_model * model) {
    std::vector<std::string> hints;
    if (!sel.empty()) hints.push_back(sel);
    if (model) {
        char buf[512];
        if (llama_model_meta_val_str(model, "general.name", buf, sizeof(buf)) > 0) {
            hints.emplace_back(buf);
        }
        if (llama_model_desc(model, buf, sizeof(buf)) > 0) {
            hints.emplace_back(buf);
        }
    }
    return hints;
}

} // namespace

// ---------------------------------------------------------------------------
// 5. `llama_npz_bundle::impl`
// ---------------------------------------------------------------------------

struct llama_npz_bundle::impl {
    llama_npz_kind kind = llama_npz_kind::UNKNOWN;

    // 1. Eq1ExternalGlassesBank & PontryaginTransverseAtlas
    int32_t                           glasses_k = 0;
    std::vector<glasses_observer>     glasses;
    std::vector<pontryagin_flow_data> pontryagin_flows;

    // 2. MultiObserverBundle & DirectionBank
    observer_bundle_data obs_bundle;
    direction_bank_data  standalone_dirs;

    // 3. StanceBank & DialBank
    stance_bank_data stance_bank;
    dial_bank_data   dial_bank;

    // 4. StateBus & MultiObserverCalculus
    int32_t                                k_bus = 0;
    std::vector<double>                    bus_prior_cov;
    int32_t                                bus_content_rows = 0;
    std::vector<double>                    bus_content_basis;
    std::map<std::string, model_port_data> bus_ports;
    bool                                   bus_has_dials = false;
    dial_bank_data                         bus_dials;

    // 5. Cartography `.carto.npz` space & `prebuilt_live_lens.npz` lens bank
    carto_space_data               carto_space;
    std::vector<carto_lens_model>  carto_lenses;
    std::vector<carto_gauge_spec>  radar_meta;
    int32_t                        radar_n_states = 0;
    std::vector<double>            radar_weights; // [R, radar_n_states, 64]
    std::vector<double>            radar_bias;    // [R, radar_n_states]

    // 6. Raw per-layer vectors fallback
    int32_t                                raw_n_embd = 0;
    std::map<int32_t, std::vector<double>> raw_layer_vecs;

    int match_glasses_idx(const std::string & sel, int32_t want_embd, const llama_model * model = nullptr) const {
        if (glasses.empty()) return -1;
        for (const auto & h : model_hint_strings(sel, model)) {
            for (size_t i = 0; i < glasses.size(); ++i) {
                if (glasses[i].name == h && (want_embd <= 0 || glasses[i].d_native == want_embd)) return (int) i;
            }
            const std::string hk = str_alnum_key(h);
            if (!hk.empty()) {
                for (size_t i = 0; i < glasses.size(); ++i) {
                    const std::string gk = str_alnum_key(glasses[i].name);
                    if (!gk.empty() && (gk.find(hk) != std::string::npos || hk.find(gk) != std::string::npos)) {
                        if (want_embd <= 0 || glasses[i].d_native == want_embd) return (int) i;
                    }
                }
            }
        }
        if (want_embd > 0) {
            for (size_t i = 0; i < glasses.size(); ++i) {
                if (glasses[i].d_native == want_embd) return (int) i;
            }
        }
        return sel.empty() ? 0 : -1;
    }

    const glasses_observer * match_glasses(const std::string & sel, int32_t want_embd, const llama_model * model = nullptr) const {
        int idx = match_glasses_idx(sel, want_embd, model);
        return idx >= 0 ? &glasses[(size_t) idx] : nullptr;
    }

    const model_port_data * match_port(const std::string & sel, int32_t want_embd, const llama_model * model = nullptr) const {
        if (bus_ports.empty()) return nullptr;
        for (const auto & h : model_hint_strings(sel, model)) {
            auto it = bus_ports.find(h);
            if (it != bus_ports.end() && (want_embd <= 0 || it->second.obs_dim == want_embd)) return &it->second;
            const std::string hk = str_alnum_key(h);
            if (!hk.empty()) {
                for (const auto & kv : bus_ports) {
                    const std::string pk = str_alnum_key(kv.first);
                    if (!pk.empty() && (pk.find(hk) != std::string::npos || hk.find(pk) != std::string::npos)) {
                        if (want_embd <= 0 || kv.second.obs_dim == want_embd) return &kv.second;
                    }
                }
            }
        }
        if (want_embd > 0) {
            for (const auto & kv : bus_ports) if (kv.second.obs_dim == want_embd) return &kv.second;
        }
        return sel.empty() ? &bus_ports.begin()->second : nullptr;
    }

    const carto_model_entry * match_carto_model(const std::string & sel, int32_t want_embd, const llama_model * model = nullptr) const {
        if (carto_space.models.empty()) return nullptr;
        for (const auto & h : model_hint_strings(sel, model)) {
            auto it = carto_space.models.find(h);
            if (it != carto_space.models.end() && (want_embd <= 0 || it->second.d_native == want_embd)) return &it->second;
            const std::string hk = str_alnum_key(h);
            if (!hk.empty()) {
                for (const auto & kv : carto_space.models) {
                    const std::string mk = str_alnum_key(kv.first);
                    if (!mk.empty() && (mk.find(hk) != std::string::npos || hk.find(mk) != std::string::npos)) {
                        if (want_embd <= 0 || kv.second.d_native == want_embd) return &kv.second;
                    }
                }
            }
        }
        if (want_embd > 0) {
            for (const auto & kv : carto_space.models) {
                if (kv.second.d_native == want_embd) return &kv.second;
            }
        }
        return sel.empty() ? &carto_space.models.begin()->second : nullptr;
    }

    const carto_lens_model * match_carto_lens(const std::string & sel, int32_t want_embd, const llama_model * model = nullptr) const {
        if (carto_lenses.empty()) return nullptr;
        for (const auto & h : model_hint_strings(sel, model)) {
            for (const auto & m : carto_lenses) {
                if (m.name == h && (want_embd <= 0 || m.d_native == want_embd)) return &m;
            }
            const std::string hk = str_alnum_key(h);
            if (!hk.empty()) {
                for (const auto & m : carto_lenses) {
                    const std::string mk = str_alnum_key(m.name);
                    if (!mk.empty() && (mk.find(hk) != std::string::npos || hk.find(mk) != std::string::npos)) {
                        if (want_embd <= 0 || m.d_native == want_embd) return &m;
                    }
                }
            }
        }
        if (want_embd > 0) {
            for (const auto & m : carto_lenses) if (m.d_native == want_embd) return &m;
        }
        return sel.empty() ? &carto_lenses[0] : nullptr;
    }

    int32_t resolve_carto_il(const llama_model * model, int32_t n_layer, int32_t req_layer, const carto_model_entry * entry) const {
        if (req_layer >= 0) {
            return std::clamp(req_layer, 0, std::max(n_layer - 1, 0));
        }
        if (!entry || n_layer <= 0) {
            return std::clamp((n_layer * 3) / 5, 0, std::max(n_layer - 1, 0));
        }
        int32_t st = entry->layer;
        if (entry->n_states > 1 && entry->n_states != n_layer + 1) {
            st = (int32_t) std::llround((double) entry->layer * (double) n_layer / (double) (entry->n_states - 1));
        }
        int32_t il = std::clamp(st - 1, 0, n_layer - 1);
        if (model && !entry->operator_gate.empty() && entry->operator_gate != "any") {
            for (int32_t delta = 0; delta < n_layer; ++delta) {
                for (int sgn : { -1, 1 }) {
                    const int32_t cand = il + sgn * delta;
                    if (cand >= 0 && cand < n_layer) {
                        const char * op = llama_model_layer_operator_type(model, cand);
                        if (op && entry->operator_gate == op) {
                            return cand;
                        }
                    }
                }
            }
        }
        return il;
    }
};

llama_npz_bundle::llama_npz_bundle() : pimpl(std::make_unique<impl>()) {}
llama_npz_bundle::~llama_npz_bundle() = default;
llama_npz_bundle::llama_npz_bundle(llama_npz_bundle &&) noexcept = default;
llama_npz_bundle & llama_npz_bundle::operator=(llama_npz_bundle &&) noexcept = default;

static bool populate_bundle_from_archive(const npz_archive & z, llama_npz_bundle::impl & d, std::string * err) {
    // Case 0A: Cartography standalone `.carto.npz` (`carto.space.v1` / `manifest_json`)
    if (z.has("manifest_json")) {
        const std::string mstr = z.get_string("manifest_json");
        json mj = json::parse(mstr, nullptr, false);
        if (mj.is_discarded()) {
            if (err) *err = "failed to parse manifest_json in .carto.npz";
            return false;
        }
        d.kind = llama_npz_kind::CARTO_SPACE;
        auto & cs = d.carto_space;
        cs.space_id             = mj.value("id", "space");
        cs.title                = mj.value("title", cs.space_id);
        cs.domain               = mj.value("domain", "general");
        cs.bundle_role          = mj.value("bundle_role", "global_base");
        cs.topology             = mj.value("topology", "polarity_ray_1d");
        cs.steering_law         = mj.value("steering_law", "cayley_rotation_so2");
        cs.grounding_status     = mj.value("grounding_status", "verified_concept");
        cs.detailed_description = mj.value("detailed_description", "");
        if (mj.contains("forbidden_actions") && mj["forbidden_actions"].is_array()) {
            for (const auto & fb : mj["forbidden_actions"]) cs.forbidden_actions.push_back(fb.get<std::string>());
        }
        if (mj.contains("invariants") && mj["invariants"].is_object()) {
            const auto & inv = mj["invariants"];
            if (inv.contains("low_pole") && inv["low_pole"].is_string())   cs.low_pole  = inv["low_pole"].get<std::string>();
            if (inv.contains("high_pole") && inv["high_pole"].is_string()) cs.high_pole = inv["high_pole"].get<std::string>();
        }
        if (const npy_array * av = z.get("shared_V_blind64")) {
            cs.shared_V_blind64 = av->f64;
            if (av->ndim() == 2) orthonormalize_cols_sign_preserving(cs.shared_V_blind64, (int32_t) av->shape[0], (int32_t) av->shape[1]);
        }
        if (const npy_array * aw = z.get("shared_w_blind64")) cs.shared_w_blind64 = aw->f64;
        if (const npy_array * ab = z.get("shared_b_blind64")) cs.shared_b_blind64 = ab->f64.empty() ? 0.0 : ab->f64[0];
        if (const npy_array * ac = z.get("class_centroids_xy")) cs.centroids_xy = ac->f64;
        if (z.has("class_labels_json")) {
            json lj = json::parse(z.get_string("class_labels_json"), nullptr, false);
            if (lj.is_array()) {
                for (const auto & x : lj) cs.centroid_labels.push_back(x.get<std::string>());
            }
        }

        // Discover all `model__<clean_alias>__U_native` entries
        std::map<std::string, json> mcards;
        if (mj.contains("models") && mj["models"].is_object()) {
            for (auto it = mj["models"].begin(); it != mj["models"].end(); ++it) {
                std::string clean = it.key();
                size_t p = 0;
                while ((p = clean.find('/', p)) != std::string::npos) { clean.replace(p, 1, "__"); p += 2; }
                for (char & ch : clean) if (ch == ' ') ch = '_';
                mcards[clean] = it.value();
            }
        }

        for (const auto & kv : z.arrays) {
            const std::string & k = kv.first;
            if (k.rfind("model__", 0) != 0) continue;
            const std::string sfx = "__U_native";
            if (k.size() <= 7 + sfx.size() || k.substr(k.size() - sfx.size()) != sfx) continue;
            const std::string clean_alias = k.substr(7, k.size() - 7 - sfx.size());
            const std::string pfx         = "model__" + clean_alias + "__";
            const npy_array * aU          = &kv.second;
            if (aU->ndim() < 1 || aU->size() == 0) continue;

            carto_model_entry me;
            me.alias    = clean_alias;
            me.d_native = (int32_t) aU->shape[0];
            const int32_t k_in = aU->ndim() >= 2 ? (int32_t) aU->shape[1] : 1;
            me.U_native.assign((size_t) me.d_native * 2, 0.0);
            for (int32_t d0 = 0; d0 < me.d_native; ++d0) {
                const double u0 = aU->f64[(size_t) d0 * k_in + 0];
                const double u1 = k_in >= 2 ? aU->f64[(size_t) d0 * k_in + 1]
                                            : aU->f64[(size_t) ((d0 + me.d_native - 1) % me.d_native) * k_in + 0];
                me.U_native[(size_t) d0 * 2 + 0] = u0;
                me.U_native[(size_t) d0 * 2 + 1] = u1;
            }
            orthonormalize_cols_sign_preserving(me.U_native, me.d_native, 2);

            if (const npy_array * aw = z.get(pfx + "w_native"))    me.w_native    = aw->f64;
            if (const npy_array * ab = z.get(pfx + "b_native"))    me.b_native    = ab->f64.empty() ? 0.0 : ab->f64[0];
            if (const npy_array * am = z.get(pfx + "mu_native"))   me.mu_native   = am->f64;
            if (const npy_array * as = z.get(pfx + "coord_scale")) me.coord_scale = as->f64;
            if (const npy_array * ah = z.get(pfx + "coord_shift")) me.coord_shift = ah->f64;
            if (const npy_array * al = z.get(pfx + "layer"))       me.layer       = al->f64.empty() ? 1 : (int32_t) std::llround(al->f64[0]);
            if (const npy_array * ao = z.get(pfx + "oof_curve"))   me.n_states    = (int32_t) ao->size();

            auto mcit = mcards.find(clean_alias);
            if (mcit != mcards.end() && mcit->second.is_object()) {
                const auto & mc = mcit->second;
                me.alias         = mc.value("model", clean_alias);
                me.n_states      = mc.value("n_states", me.n_states);
                me.birth_layer   = mc.value("birth_layer", 1);
                me.peak_layer    = mc.value("peak_layer", me.layer);
                me.operator_gate = mc.value("operator_gate", "any");
                if (mc.contains("peak_auroc") && mc["peak_auroc"].is_number())     me.peak_auroc = mc["peak_auroc"].get<double>();
                if (mc.contains("ker_aout_drop") && mc["ker_aout_drop"].is_number()) me.ker_drop = mc["ker_aout_drop"].get<double>();
                if (!z.has(pfx + "layer")) me.layer = me.peak_layer;
            }
            cs.models[me.alias] = std::move(me);
        }
        return true;
    }

    const std::string meta_str = z.has("meta_json") ? z.get_string("meta_json") : z.get_string("__meta_utf8__");
    if (!meta_str.empty()) {
        json meta = json::parse(meta_str, nullptr, false);
        if (meta.is_discarded()) {
            if (err) *err = "failed to parse JSON metadata in .npz";
            return false;
        }
        const std::string fmt  = meta.value("format", "");
        const std::string mtyp = meta.value("model_type", "");

        // Case A: Eq1ExternalGlassesBank (`*_glasses.npz`) or PontryaginTransverseAtlas (`*_atlas.npz`)
        if (meta.contains("names") && meta.contains("k_shared") && z.has("m0_mu")) {
            const bool is_pont = z.has("m0_L0") && z.has("m0_U_steps");
            d.kind      = is_pont ? llama_npz_kind::PONTRYAGIN_ATLAS : llama_npz_kind::EQ1_GLASSES;
            d.glasses_k = meta["k_shared"].get<int32_t>();
            std::vector<double> omegas;
            if (is_pont && meta.contains("omegas") && meta["omegas"].is_array()) {
                for (const auto & wj : meta["omegas"]) omegas.push_back(wj.get<double>());
            }
            int idx = 0;
            for (const auto & nm_j : meta["names"]) {
                const std::string p = "m" + std::to_string(idx++) + "_";
                const npy_array * amu = z.get(p + "mu");
                const npy_array * aws = z.get(p + "W_solo");
                const npy_array * aan = z.get(p + "A_native");
                const npy_array * apc = z.get(p + "post_cov");
                const npy_array * aif = z.get(p + "info");
                const npy_array * aud = z.get(p + "U_drift");
                if (!amu || !aws || !aan) continue;
                glasses_observer go;
                go.name     = nm_j.get<std::string>();
                go.d_native = (int32_t) amu->size();
                go.k_shared = d.glasses_k;
                go.r_drift  = (aud && aud->ndim() == 2) ? (int32_t) aud->shape[1] : 0;
                go.mu       = amu->f64;
                go.W_solo   = aws->f64;
                go.A_native = aan->f64;
                if (apc) go.post_cov = apc->f64;
                if (aif) go.info     = aif->f64;
                if (aud) go.U_drift  = aud->f64;
                d.glasses.push_back(std::move(go));

                if (is_pont) {
                    const npy_array * aL0 = z.get(p + "L0");
                    const npy_array * aUs = z.get(p + "U_steps");
                    const npy_array * aTb = z.get(p + "T_base");
                    const npy_array * abb = z.get(p + "b_base");
                    pontryagin_flow_data fl;
                    fl.k_dim  = d.glasses_k;
                    fl.omegas = omegas;
                    if (aL0 && aUs && aUs->ndim() == 3) {
                        fl.n_steps = (int32_t) aUs->shape[0];
                        fl.m_feat  = (int32_t) aUs->shape[2];
                        fl.L_0     = aL0->f64;
                        fl.U_steps = aUs->f64;
                    }
                    if (aTb && (int32_t) aTb->size() == d.glasses_k * d.glasses_k) {
                        fl.T_base = aTb->f64;
                    } else {
                        fl.T_base.assign((size_t) d.glasses_k * d.glasses_k, 0.0);
                        for (int i = 0; i < d.glasses_k; ++i) fl.T_base[(size_t) i * d.glasses_k + i] = 1.0;
                    }
                    fl.T_base_inv = invert_square(d.glasses_k, fl.T_base);
                    if (abb && (int32_t) abb->size() == d.glasses_k) {
                        fl.b_base = abb->f64;
                    } else {
                        fl.b_base.assign((size_t) d.glasses_k, 0.0);
                    }
                    d.pontryagin_flows.push_back(std::move(fl));
                }
            }
            return !d.glasses.empty();
        }

        // Case B: MultiObserverBundle (`observer_llm.MultiObserverBundle.v2`)
        if (fmt.rfind("observer_llm.MultiObserverBundle", 0) == 0) {
            d.kind = llama_npz_kind::OBSERVER_BUNDLE;
            auto & b = d.obs_bundle;
            b.model_name      = meta.value("model_name", "model");
            b.hidden_size     = meta.value("hidden_size", 0);
            b.num_layers      = meta.value("num_layers", 0);
            b.k_shared        = meta.value("k_shared", 0);
            b.regime_center   = meta.value("regime_center", 0.0);
            b.regime_scale    = std::max(meta.value("regime_scale", 1.0), 1e-6);
            b.conflict_center = meta.value("conflict_center", 0.0);
            b.conflict_scale  = std::max(meta.value("conflict_scale", 1.0), 1e-6);
            b.epist_layer_a   = meta.value("epistemic_layer_a", 0);
            b.epist_layer_b   = meta.value("epistemic_layer_b", 0);

            const int K = b.k_shared;
            const npy_array * aL0 = z.get("core_Lambda0");
            std::vector<double> F_O((size_t) K * K, 0.0);
            std::vector<double> post_prec = aL0 ? aL0->f64 : std::vector<double>((size_t) K * K, 0.0);

            const auto & obs_ls  = meta["observer_layers"];
            const auto & obs_nms = meta["observer_names"];
            for (size_t idx = 0; idx < obs_ls.size(); ++idx) {
                const std::string p = "obs_" + std::to_string(idx) + "_";
                const npy_array * asb = z.get(p + "sink_basis");
                const npy_array * amn = z.get(p + "mean");
                const npy_array * aV  = z.get(p + "V");
                const npy_array * acm = z.get(p + "core_mu");
                const npy_array * acA = z.get(p + "core_A");
                const npy_array * acP = z.get(p + "core_Psi_inv");
                if (!amn || !aV || !acm || !acA || !acP) continue;

                observer_layer_unit u;
                u.layer   = obs_ls[idx].get<int32_t>();
                u.name    = obs_nms[idx].get<std::string>();
                u.n_sinks = (asb && asb->ndim() == 2) ? (int32_t) asb->shape[0] : 0;
                if (u.n_sinks > 0) u.sink_basis = asb->f64;
                const int32_t D     = b.hidden_size;
                const int32_t d_obs = (int32_t) aV->shape[1];
                u.d_obs        = d_obs;
                u.core_A       = acA->f64;
                u.core_Psi_inv = acP->f64;

                u.W_in = aV->f64;
                if (u.n_sinks > 0) {
                    std::vector<double> QV((size_t) u.n_sinks * d_obs, 0.0);
                    for (int32_t s = 0; s < u.n_sinks; ++s) {
                        for (int32_t d0 = 0; d0 < D; ++d0) {
                            const double qsd = u.sink_basis[(size_t) s * D + d0];
                            for (int32_t c = 0; c < d_obs; ++c) {
                                QV[(size_t) s * d_obs + c] += qsd * aV->f64[(size_t) d0 * d_obs + c];
                            }
                        }
                    }
                    for (int32_t d0 = 0; d0 < D; ++d0) {
                        for (int32_t s = 0; s < u.n_sinks; ++s) {
                            const double qsd = u.sink_basis[(size_t) s * D + d0];
                            for (int32_t c = 0; c < d_obs; ++c) {
                                u.W_in[(size_t) d0 * d_obs + c] -= qsd * QV[(size_t) s * d_obs + c];
                            }
                        }
                    }
                }

                u.b_in.assign((size_t) d_obs, 0.0);
                for (int32_t c = 0; c < d_obs; ++c) {
                    double s = 0.0;
                    for (int32_t d0 = 0; d0 < D; ++d0) s += amn->f64[(size_t) d0] * aV->f64[(size_t) d0 * d_obs + c];
                    u.b_in[(size_t) c] = -s - acm->f64[(size_t) c];
                }

                u.AtPinv.assign((size_t) K * d_obs, 0.0);
                for (int k = 0; k < K; ++k) {
                    for (int32_t j = 0; j < d_obs; ++j) {
                        double s = 0.0;
                        for (int32_t i = 0; i < d_obs; ++i) {
                            s += u.core_A[(size_t) i * K + k] * u.core_Psi_inv[(size_t) i * d_obs + j];
                        }
                        u.AtPinv[(size_t) k * d_obs + j] = s;
                    }
                }
                for (int k1 = 0; k1 < K; ++k1) {
                    for (int k2 = 0; k2 < K; ++k2) {
                        double s = 0.0;
                        for (int32_t j = 0; j < d_obs; ++j) {
                            s += u.AtPinv[(size_t) k1 * d_obs + j] * u.core_A[(size_t) j * K + k2];
                        }
                        F_O[(size_t) k1 * K + k2]       += s;
                        post_prec[(size_t) k1 * K + k2] += s;
                    }
                }
                b.observers.push_back(std::move(u));
            }

            b.cov_O  = invert_spd(K, post_prec, 1e-12);
            b.F_pinv = sym_pinv(K, F_O, 1e-12);
            b.regime_mat.assign((size_t) K * K, 0.0);
            std::vector<double> Fcov((size_t) K * K, 0.0);
            for (int i = 0; i < K; ++i) {
                for (int j = 0; j < K; ++j) {
                    double s = 0.0;
                    for (int m = 0; m < K; ++m) s += F_O[(size_t) i * K + m] * b.cov_O[(size_t) m * K + j];
                    Fcov[(size_t) i * K + j] = s;
                }
            }
            for (int i = 0; i < K; ++i) {
                for (int j = 0; j < K; ++j) {
                    double s = 0.0;
                    for (int m = 0; m < K; ++m) s += Fcov[(size_t) i * K + m] * F_O[(size_t) m * K + j];
                    b.regime_mat[(size_t) i * K + j] = F_O[(size_t) i * K + j] - s;
                }
            }

            if (const npy_array * gm = z.get("guard_mean"))   b.guard_mean = gm->f64;
            if (const npy_array * gp = z.get("guard_prec"))   b.guard_prec = gp->f64;
            if (const npy_array * gr = z.get("guard_radius")) b.guard_radius = gr->f64.empty() ? 1.0 : gr->f64[0];

            if (meta.contains("epistemic_scales")) {
                for (const auto & sj : meta["epistemic_scales"]) {
                    std::string sn = sj.get<std::string>();
                    const npy_array * ad = z.get("epist_" + sn + "_dir");
                    const npy_array * ab = z.get("epist_" + sn + "_bounds");
                    if (!ad || !ab || ab->size() < 3) continue;
                    calibrated_scale_data cs;
                    cs.name  = sn;
                    cs.dir   = ad->f64;
                    cs.lo    = ab->f64[0];
                    cs.hi    = ab->f64[1];
                    cs.layer = (int32_t) std::llround(ab->f64[2]);
                    b.epist_scales[sn] = std::move(cs);
                }
            }
            if (meta.value("has_confab_scale", false) && z.has("confab_dir") && z.has("confab_bounds")) {
                b.has_confab        = true;
                b.confab_scale.name = "confabulation";
                b.confab_scale.dir  = z.get("confab_dir")->f64;
                b.confab_scale.lo   = z.get("confab_bounds")->f64[0];
                b.confab_scale.hi   = z.get("confab_bounds")->f64[1];
            }

            std::vector<std::string> dnames;
            if (meta.contains("dial_names")) {
                for (const auto & dn : meta["dial_names"]) dnames.push_back(dn.get<std::string>());
            }
            if (!dnames.empty() && z.has("latent_dials_W")) {
                b.has_latent_dials         = true;
                b.latent_dials.dim         = K;
                b.latent_dials.names       = dnames;
                b.latent_dials.global_mean = z.get("latent_dials_mean")->f64;
                b.latent_dials.cov         = z.get("latent_dials_cov")->f64;
                b.latent_dials.W           = z.get("latent_dials_W")->f64;
                b.latent_dials.H           = z.get("latent_dials_H")->f64;
                b.latent_dials.G           = z.get("latent_dials_G")->f64;
                b.latent_dials.Dbio        = z.get("latent_dials_Dbio")->f64;
                b.latent_dials.stds        = z.get("latent_dials_stds")->f64;
            }

            if (meta.contains("axis_stats_layers") && meta["axis_stats_layers"].is_object()) {
                for (auto it = meta["axis_stats_layers"].begin(); it != meta["axis_stats_layers"].end(); ++it) {
                    const std::string dn = it.key();
                    for (const auto & lj : it.value()) {
                        int32_t lyr = lj.get<int32_t>();
                        std::string pfx = "axstat_" + dn + "_L" + std::to_string(lyr);
                        const npy_array * awd   = z.get(pfx + "_wdir");
                        const npy_array * andir = z.get(pfx + "_ndir");
                        const npy_array * am0   = z.get(pfx + "_mean0");
                        const npy_array * asc   = z.get(pfx + "_scalars");
                        if (!awd || !andir || !am0 || !asc || asc->size() < 4) continue;
                        axis_layer_stat st;
                        st.wdir  = awd->f64;
                        st.ndir  = andir->f64;
                        st.mean0 = am0->f64;
                        st.wsz   = asc->f64[0];
                        st.wb    = asc->f64[1];
                        st.nsz   = asc->f64[2];
                        st.nb    = asc->f64[3];
                        b.axis_stats[dn][lyr] = std::move(st);
                    }
                }
            }

            if (meta.contains("steer_layers")) {
                for (const auto & lj : meta["steer_layers"]) {
                    int32_t lyr = lj.get<int32_t>();
                    std::string pfx = "steer_L" + std::to_string(lyr) + "_";
                    if (!z.has(pfx + "W") || !z.has(pfx + "Dbio")) continue;
                    dial_bank_data db;
                    db.dim         = b.hidden_size;
                    db.names       = dnames;
                    db.global_mean = z.get(pfx + "mean")->f64;
                    db.W           = z.get(pfx + "W")->f64;
                    db.Dbio        = z.get(pfx + "Dbio")->f64;
                    db.H           = db.Dbio;
                    db.G           = db.Dbio;
                    db.stds        = z.get(pfx + "stds")->f64;
                    if (z.has(pfx + "diag_cov")) db.diag_cov = z.get(pfx + "diag_cov")->f64;
                    b.layer_dials[lyr] = std::move(db);
                }
            }
            if (meta.contains("steer_layers_by_dial") && meta["steer_layers_by_dial"].is_object()) {
                for (auto it = meta["steer_layers_by_dial"].begin(); it != meta["steer_layers_by_dial"].end(); ++it) {
                    for (const auto & lj : it.value()) b.steer_layers_by_dial[it.key()].push_back(lj.get<int32_t>());
                }
            }
            if (meta.contains("steer_weights_by_dial") && meta["steer_weights_by_dial"].is_object()) {
                for (auto it = meta["steer_weights_by_dial"].begin(); it != meta["steer_weights_by_dial"].end(); ++it) {
                    for (auto wit = it.value().begin(); wit != it.value().end(); ++wit) {
                        b.steer_weights_by_dial[it.key()][std::stoi(wit.key())] = wit.value().get<double>();
                    }
                }
            }
            if (meta.value("has_direction_bank", false) && z.has("dirbank_meta_json")) {
                b.has_dir_bank = parse_direction_bank(z, "dirbank_", b.dir_bank, nullptr);
            }
            return !b.observers.empty();
        }

        // Case C: Standalone DirectionBank
        if (fmt.rfind("observer_llm.DirectionBank", 0) == 0) {
            d.kind = llama_npz_kind::DIRECTION_BANK;
            return parse_direction_bank(z, "", d.standalone_dirs, err);
        }

        // Case D: StanceBank
        if (fmt.rfind("statedrive.StanceBank", 0) == 0 || (meta.contains("stances") && z.has("unit_dirs"))) {
            d.kind = llama_npz_kind::STANCE_BANK;
            auto & sb = d.stance_bank;
            sb.model_name   = meta.value("model_name", "model");
            sb.dim          = meta.value("dim", 0);
            sb.deconfounded = meta.value("deconfounded", false);
            for (const auto & s : meta["stances"]) sb.stances.push_back(s.get<std::string>());
            sb.neutral_mean = z.get("neutral_mean")->f64;
            sb.unit_dirs    = z.get("unit_dirs")->f64;
            sb.step_norms   = z.get("step_norms")->f64;
            if (z.has("common_axis")) sb.common_axis = z.get("common_axis")->f64;
            return !sb.stances.empty();
        }

        // Case E: DialBank
        if (fmt.rfind("statedrive.DialBank", 0) == 0) {
            d.kind = llama_npz_kind::DIAL_BANK;
            return parse_dial_bank_archive(z, meta, d.dial_bank);
        }

        // Case F: StateBus
        if (fmt.rfind("statedrive.StateBus", 0) == 0) {
            d.kind  = llama_npz_kind::STATE_BUS;
            d.k_bus = meta.value("k_bus", 0);
            if (const npy_array * pc = z.get("prior_cov")) d.bus_prior_cov = pc->f64;
            if (const npy_array * cb = z.get("content_basis")) {
                d.bus_content_rows  = cb->ndim() == 2 ? (int32_t) cb->shape[0] : 0;
                d.bus_content_basis = cb->f64;
            }
            for (auto it = meta["ports"].begin(); it != meta["ports"].end(); ++it) {
                const std::string nm  = it.key();
                const std::string pfx = "port__" + nm + "__";
                const npy_array * amu = z.get(pfx + "mu");
                const npy_array * aA  = z.get(pfx + "A");
                const npy_array * awl = z.get(pfx + "wls_decoder");
                const npy_array * apf = z.get(pfx + "poe_filter");
                const npy_array * app = z.get(pfx + "poe_precision");
                if (!amu || !aA || !awl || !apf || !app) continue;
                model_port_data pt;
                pt.name          = nm;
                pt.obs_dim       = it.value().value("obs_dim", (int32_t) amu->size());
                pt.k_bus         = d.k_bus;
                pt.heldout_r2    = it.value().value("heldout_r2", 0.0);
                pt.mu            = amu->f64;
                pt.A             = aA->f64;
                pt.wls_decoder   = awl->f64;
                pt.poe_filter    = apf->f64;
                pt.poe_precision = app->f64;
                if (const npy_array * aeb = z.get(pfx + "enc_bias")) {
                    if (aeb->size() == (size_t) d.k_bus) pt.enc_bias = aeb->f64;
                }
                if (const npy_array * apb = z.get(pfx + "poe_bias")) {
                    if (apb->size() == (size_t) d.k_bus) pt.poe_bias = apb->f64;
                }
                if (const npy_array * ady = z.get(pfx + "dyn_basis")) {
                    if (ady->ndim() == 2 && ady->shape[0] > 0) {
                        pt.n_dyn     = (int32_t) ady->shape[0];
                        pt.dyn_basis = ady->f64;
                    }
                }
                d.bus_ports[nm] = std::move(pt);
            }
            if (meta.value("has_dials", false) && z.has("dials_bytes")) {
                const npy_array * db_arr = z.get("dials_bytes");
                npz_archive dz;
                if (db_arr && !db_arr->raw_u8.empty() &&
                    load_npz_from_bytes(db_arr->raw_u8.data(), db_arr->raw_u8.size(), dz, nullptr)) {
                    json dmeta = json::parse(dz.get_string("meta_json"), nullptr, false);
                    if (!dmeta.is_discarded()) {
                        d.bus_has_dials = parse_dial_bank_archive(dz, dmeta, d.bus_dials);
                    }
                }
            }
            return !d.bus_ports.empty();
        }

        // Case G: MultiObserverCalculus (`__meta_utf8__`)
        if (mtyp == "MultiObserverCalculus" || mtyp == "MultiWitnessCalculus") {
            d.kind  = llama_npz_kind::MULTIOBSERVER_CALCULUS;
            const int K = meta.value("k_", 0);
            d.k_bus = K;
            d.bus_prior_cov.assign((size_t) K * K, 0.0);
            for (int i = 0; i < K; ++i) d.bus_prior_cov[(size_t) i * K + i] = 1.0;
            const bool has_hier = meta.value("has_hier", false);
            if (has_hier && z.has("Sigma_B")) {
                const auto & sb = z.get("Sigma_B")->f64;
                for (size_t i = 0; i < std::min(sb.size(), d.bus_prior_cov.size()); ++i) d.bus_prior_cov[i] += sb[i];
            }
            const auto & nms   = meta.contains("observer_names_") ? meta["observer_names_"] : meta["witness_names_"];
            const auto & cflgs = meta["compressed_flags"];
            for (size_t idx = 0; idx < nms.size(); ++idx) {
                const std::string si = std::to_string(idx);
                const npy_array * am = z.get("mean_" + si);
                const npy_array * aA = z.get("A_" + si);
                const npy_array * pw = z.get("psi_W_" + si);
                if (!am || !aA || !pw) continue;

                const int32_t r_dim = (int32_t) am->size();
                std::vector<double> p_inv((size_t) r_dim, 0.0);
                for (int32_t j = 0; j < r_dim; ++j) {
                    double psi = pw->f64[(size_t) j];
                    if (has_hier && z.has("psi_B_" + si)) psi += z.get("psi_B_" + si)->f64[(size_t) j];
                    p_inv[(size_t) j] = std::isfinite(psi) ? (1.0 / std::max(psi, 1e-12)) : 0.0;
                }
                std::vector<double> ap((size_t) K * r_dim, 0.0);
                std::vector<double> prec((size_t) K * K, 0.0);
                for (int k = 0; k < K; ++k) {
                    for (int32_t j = 0; j < r_dim; ++j) {
                        ap[(size_t) k * r_dim + j] = aA->f64[(size_t) j * K + k] * p_inv[(size_t) j];
                    }
                }
                for (int k1 = 0; k1 < K; ++k1) {
                    for (int k2 = 0; k2 < K; ++k2) {
                        double s = 0.0;
                        for (int32_t j = 0; j < r_dim; ++j) s += ap[(size_t) k1 * r_dim + j] * aA->f64[(size_t) j * K + k2];
                        prec[(size_t) k1 * K + k2] = s;
                    }
                }

                model_port_data pt;
                pt.name          = nms[idx].get<std::string>();
                pt.k_bus         = K;
                pt.poe_precision = prec;

                if (cflgs[idx].get<bool>()) {
                    const npy_array * mu0 = z.get("vc_mu0_" + si);
                    const npy_array * sc0 = z.get("vc_sc0_" + si);
                    const npy_array * ac0 = z.get("vc_act0_" + si);
                    const npy_array * Vr  = z.get("vc_Vr_" + si);
                    if (!mu0 || !sc0 || !ac0 || !Vr) continue;
                    const int32_t D = (int32_t) mu0->size();
                    pt.obs_dim = D;
                    pt.A.assign((size_t) D * K, 0.0);
                    pt.mu.assign((size_t) D, 0.0);
                    for (int32_t d0 = 0; d0 < D; ++d0) {
                        double vr_m = 0.0;
                        for (int32_t r = 0; r < r_dim; ++r) {
                            const double vdr = Vr->f64[(size_t) d0 * r_dim + r];
                            vr_m += vdr * am->f64[(size_t) r];
                            const double v_sc = vdr * sc0->f64[(size_t) d0];
                            for (int k = 0; k < K; ++k) {
                                pt.A[(size_t) d0 * K + k] += v_sc * aA->f64[(size_t) r * K + k];
                            }
                        }
                        pt.mu[(size_t) d0] = mu0->f64[(size_t) d0] + sc0->f64[(size_t) d0] * vr_m;
                    }
                    pt.poe_filter.assign((size_t) K * D, 0.0);
                    for (int32_t d0 = 0; d0 < D; ++d0) {
                        const double inv_s = (ac0->f64[(size_t) d0] != 0.0 && sc0->f64[(size_t) d0] > 0.0)
                                ? (1.0 / sc0->f64[(size_t) d0]) : 0.0;
                        if (inv_s == 0.0) continue;
                        for (int k = 0; k < K; ++k) {
                            double s = 0.0;
                            for (int32_t r = 0; r < r_dim; ++r) {
                                s += ap[(size_t) k * r_dim + r] * Vr->f64[(size_t) d0 * r_dim + r] * inv_s;
                            }
                            pt.poe_filter[(size_t) k * D + d0] = s;
                        }
                    }
                    pt.poe_bias.assign((size_t) K, 0.0);
                    for (int k = 0; k < K; ++k) {
                        double s = 0.0;
                        for (int32_t d0 = 0; d0 < D; ++d0) s -= pt.poe_filter[(size_t) k * D + d0] * mu0->f64[(size_t) d0];
                        for (int32_t r = 0; r < r_dim; ++r)  s -= ap[(size_t) k * r_dim + r] * am->f64[(size_t) r];
                        pt.poe_bias[(size_t) k] = s;
                    }
                } else {
                    pt.obs_dim    = r_dim;
                    pt.mu         = am->f64;
                    pt.A          = aA->f64;
                    pt.poe_filter = ap;
                    pt.poe_bias.assign((size_t) K, 0.0);
                    for (int k = 0; k < K; ++k) {
                        double s = 0.0;
                        for (int32_t j = 0; j < r_dim; ++j) s -= ap[(size_t) k * r_dim + j] * am->f64[(size_t) j];
                        pt.poe_bias[(size_t) k] = s;
                    }
                }

                double tr = 0.0;
                for (int k = 0; k < K; ++k) tr += prec[(size_t) k * K + k];
                const double lam = 1e-9 * std::max(tr / std::max(K, 1), 1.0);
                std::vector<double> lhs = prec;
                for (int k = 0; k < K; ++k) lhs[(size_t) k * K + k] += lam;
                pt.wls_decoder = pt.poe_filter;
                solve_linear(K, pt.obs_dim, lhs, pt.wls_decoder);
                pt.enc_bias = pt.poe_bias;
                solve_linear(K, 1, lhs, pt.enc_bias);
                d.bus_ports[pt.name] = std::move(pt);
            }
            return !d.bus_ports.empty();
        }
    }

    // Case 0B: Cartography Blind-64D Live Lens archive (`*_live_lens.npz` / exported GGUF lens `.npz`)
    {
        std::vector<carto_gauge_spec> glob_align = parse_gauge_meta_json(z.get_string("alignment_meta_json"));
        const npy_array * glob_aw = z.get("alignment_weights");
        const npy_array * glob_ab = z.get("alignment_bias");

        if (z.has("radar_meta_json") && z.has("radar_weights") && z.has("radar_bias")) {
            d.radar_meta     = parse_gauge_meta_json(z.get_string("radar_meta_json"));
            const auto * rw  = z.get("radar_weights");
            const auto * rb  = z.get("radar_bias");
            if (rw && rb && rw->ndim() == 3 && rw->shape[2] == 64) {
                d.radar_n_states = (int32_t) rw->shape[1];
                d.radar_weights  = rw->f64;
                d.radar_bias     = rb->f64;
            }
        }

        for (const auto & kv : z.arrays) {
            const std::string & k = kv.first;
            const std::string sfx = "_W_proj";
            if (k.size() <= sfx.size() || k.substr(k.size() - sfx.size()) != sfx) continue;
            const npy_array * aW = &kv.second;
            if (aW->ndim() != 3 || aW->shape[2] != 64) continue;
            const std::string mname = k.substr(0, k.size() - sfx.size());
            const npy_array * ab    = z.get(mname + "_b_proj");
            if (!ab || ab->ndim() != 2 || ab->shape[0] != aW->shape[0] || ab->shape[1] != 64) continue;

            carto_lens_model lm;
            lm.name     = mname;
            lm.n_states = (int32_t) aW->shape[0];
            lm.d_native = (int32_t) aW->shape[1];
            lm.W_proj   = aW->f64;
            lm.b_proj   = ab->f64;

            if (const npy_array * aS = z.get(mname + "_U_sink_scrub")) {
                if (aS->ndim() == 3 && aS->shape[0] == lm.n_states && aS->shape[1] == 64) {
                    lm.r_sink       = (int32_t) aS->shape[2];
                    lm.U_sink_scrub = aS->f64;
                    for (int32_t s = 0; s < lm.n_states; ++s) {
                        std::vector<double> sl(lm.U_sink_scrub.begin() + (size_t) s * 64 * lm.r_sink,
                                               lm.U_sink_scrub.begin() + (size_t) (s + 1) * 64 * lm.r_sink);
                        orthonormalize_cols_sign_preserving(sl, 64, lm.r_sink);
                        std::copy(sl.begin(), sl.end(), lm.U_sink_scrub.begin() + (size_t) s * 64 * lm.r_sink);
                    }
                }
            }

            const std::string am_str = z.has(mname + "_alignment_meta_json") ? z.get_string(mname + "_alignment_meta_json") : "";
            lm.align_meta = !am_str.empty() ? parse_gauge_meta_json(am_str) : glob_align;
            const npy_array * aw = z.has(mname + "_alignment_weights") ? z.get(mname + "_alignment_weights") : glob_aw;
            const npy_array * abi = z.has(mname + "_alignment_bias")   ? z.get(mname + "_alignment_bias")    : glob_ab;
            if (aw && abi && aw->ndim() == 3 && aw->shape[2] == 64) {
                lm.align_n_states = (int32_t) aw->shape[1];
                lm.align_weights  = aw->f64;
                lm.align_bias     = abi->f64;
            }
            d.carto_lenses.push_back(std::move(lm));
        }
        if (!d.carto_lenses.empty()) {
            d.kind = llama_npz_kind::CARTO_LENS;
            return true;
        }
    }

    // Case H: Generic raw `.npz` vectors
    for (const auto & kv : z.arrays) {
        const std::string & nm = kv.first;
        const npy_array &   ar = kv.second;
        if (ar.is_string || ar.ndim() != 1 || ar.size() == 0) continue;
        int32_t il = -2;
        if (nm == "vector" || nm == "dir" || nm == "direction") {
            il = -1;
        } else if (nm.rfind("direction.", 0) == 0) {
            try { il = std::stoi(nm.substr(10)); } catch (...) { il = -2; }
        } else if (nm.size() >= 2 && (nm[0] == 'L' || nm[0] == 'l') && std::isdigit((unsigned char) nm[1])) {
            try { il = std::stoi(nm.substr(1)); } catch (...) { il = -2; }
        } else if (nm.rfind("layer_", 0) == 0) {
            try { il = std::stoi(nm.substr(6)); } catch (...) { il = -2; }
        }
        if (il >= -1) {
            if (d.raw_n_embd == 0) d.raw_n_embd = (int32_t) ar.size();
            if ((int32_t) ar.size() == d.raw_n_embd) {
                d.raw_layer_vecs[il] = ar.f64;
            }
        }
    }
    if (!d.raw_layer_vecs.empty()) {
        d.kind = llama_npz_kind::RAW_VECTORS;
        return true;
    }

    if (err) *err = "unrecognized .npz schema";
    return false;
}

std::unique_ptr<llama_npz_bundle> llama_npz_bundle::load_from_memory(const uint8_t * data, size_t size, std::string * err) {
    npz_archive z;
    if (!load_npz_from_bytes(data, size, z, err)) return nullptr;
    auto bnd = std::make_unique<llama_npz_bundle>();
    if (!populate_bundle_from_archive(z, *bnd->pimpl, err)) return nullptr;
    return bnd;
}

std::unique_ptr<llama_npz_bundle> llama_npz_bundle::load_from_file(const std::string & path, std::string * err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "failed to open .npz file: " + path;
        return nullptr;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        if (err) *err = "empty .npz file: " + path;
        return nullptr;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf((size_t) sz);
    if (!ifs.read((char *) buf.data(), sz)) {
        if (err) *err = "failed to read .npz file: " + path;
        return nullptr;
    }
    return load_from_memory(buf.data(), buf.size(), err);
}

llama_npz_kind llama_npz_bundle::kind() const {
    return pimpl->kind;
}

std::string llama_npz_bundle::kind_name() const {
    switch (pimpl->kind) {
        case llama_npz_kind::EQ1_GLASSES:            return "Eq1ExternalGlassesBank";
        case llama_npz_kind::PONTRYAGIN_ATLAS:       return "PontryaginTransverseAtlas";
        case llama_npz_kind::OBSERVER_BUNDLE:        return "MultiObserverBundle";
        case llama_npz_kind::DIRECTION_BANK:         return "DirectionBank";
        case llama_npz_kind::STANCE_BANK:            return "StanceBank";
        case llama_npz_kind::DIAL_BANK:              return "DialBank";
        case llama_npz_kind::STATE_BUS:              return "StateBus";
        case llama_npz_kind::MULTIOBSERVER_CALCULUS: return "MultiObserverCalculus";
        case llama_npz_kind::CARTO_SPACE:            return "CartoSpace";
        case llama_npz_kind::CARTO_LENS:             return "CartoLens";
        case llama_npz_kind::RAW_VECTORS:            return "RawVectors";
        default:                                     return "Unknown";
    }
}

std::string llama_npz_bundle::summary_json() const {
    json j;
    j["kind"] = kind_name();
    if (pimpl->kind == llama_npz_kind::EQ1_GLASSES || pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS) {
        j["k_shared"] = pimpl->glasses_k;
        json obs = json::array();
        for (const auto & g : pimpl->glasses) {
            obs.push_back({{"name", g.name}, {"d_native", g.d_native}, {"r_drift", g.r_drift}});
        }
        j["observers"] = obs;
        if (pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS && !pimpl->pontryagin_flows.empty()) {
            j["n_steps"] = pimpl->pontryagin_flows[0].n_steps;
            j["omegas"]  = pimpl->pontryagin_flows[0].omegas;
        }
    } else if (pimpl->kind == llama_npz_kind::CARTO_SPACE) {
        const auto & cs = pimpl->carto_space;
        j["space_id"]         = cs.space_id;
        j["title"]            = cs.title;
        j["domain"]           = cs.domain;
        j["bundle_role"]      = cs.bundle_role;
        j["topology"]         = cs.topology;
        j["steering_law"]     = cs.steering_law;
        j["grounding_status"] = cs.grounding_status;
        json mobj = json::object();
        for (const auto & kv : cs.models) {
            mobj[kv.first] = {
                {"d_native", kv.second.d_native},
                {"layer", kv.second.layer},
                {"n_states", kv.second.n_states},
                {"operator_gate", kv.second.operator_gate},
                {"peak_auroc", kv.second.peak_auroc},
            };
        }
        j["models"] = mobj;
    } else if (pimpl->kind == llama_npz_kind::CARTO_LENS) {
        json mlist = json::array();
        for (const auto & m : pimpl->carto_lenses) {
            std::vector<std::string> gids;
            for (const auto & g : m.align_meta) gids.push_back(g.id);
            mlist.push_back({
                {"name", m.name},
                {"d_native", m.d_native},
                {"n_states", m.n_states},
                {"r_sink", m.r_sink},
                {"alignment_gauges", gids},
            });
        }
        j["models"] = mlist;
        std::vector<std::string> rids;
        for (const auto & r : pimpl->radar_meta) rids.push_back(r.id);
        j["radar_gauges"] = rids;
    } else if (pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE) {
        const auto & b = pimpl->obs_bundle;
        j["model_name"]  = b.model_name;
        j["hidden_size"] = b.hidden_size;
        j["num_layers"]  = b.num_layers;
        j["k_shared"]    = b.k_shared;
        std::vector<int32_t> ols;
        for (const auto & o : b.observers) ols.push_back(o.layer);
        j["observer_layers"] = ols;
        if (b.has_latent_dials) j["dials"] = b.latent_dials.names;
        if (b.has_dir_bank) {
            std::vector<std::string> coords;
            for (const auto & loc : b.dir_bank.loci) {
                for (const auto & c : loc.coord_names) coords.push_back(c);
            }
            j["directions"] = coords;
        }
    } else if (pimpl->kind == llama_npz_kind::DIRECTION_BANK) {
        j["model_name"]  = pimpl->standalone_dirs.model_name;
        j["hidden_size"] = pimpl->standalone_dirs.hidden_size;
        std::vector<std::string> coords;
        for (const auto & loc : pimpl->standalone_dirs.loci) {
            for (const auto & c : loc.coord_names) coords.push_back(c);
        }
        j["directions"] = coords;
    } else if (pimpl->kind == llama_npz_kind::STANCE_BANK) {
        j["model_name"] = pimpl->stance_bank.model_name;
        j["dim"]        = pimpl->stance_bank.dim;
        j["stances"]    = pimpl->stance_bank.stances;
    } else if (pimpl->kind == llama_npz_kind::DIAL_BANK) {
        j["dim"]   = pimpl->dial_bank.dim;
        j["dials"] = pimpl->dial_bank.names;
    } else if (pimpl->kind == llama_npz_kind::STATE_BUS || pimpl->kind == llama_npz_kind::MULTIOBSERVER_CALCULUS) {
        j["k_bus"] = pimpl->k_bus;
        json ports = json::object();
        for (const auto & kv : pimpl->bus_ports) {
            ports[kv.first] = {{"obs_dim", kv.second.obs_dim}, {"heldout_r2", kv.second.heldout_r2}};
        }
        j["ports"] = ports;
        if (pimpl->bus_has_dials) j["dials"] = pimpl->bus_dials.names;
    } else if (pimpl->kind == llama_npz_kind::RAW_VECTORS) {
        j["n_embd"] = pimpl->raw_n_embd;
    }
    return j.dump();
}

std::vector<int32_t> llama_npz_bundle::required_read_layers(int32_t model_n_layer, int32_t default_layer) const {
    std::vector<int32_t> ls;
    auto add_l = [&](int32_t l) {
        if (l >= 0 && (model_n_layer <= 0 || l < model_n_layer) && std::find(ls.begin(), ls.end(), l) == ls.end()) {
            ls.push_back(l);
        }
    };
    if (pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE) {
        for (const auto & o : pimpl->obs_bundle.observers) add_l(o.layer);
        add_l(pimpl->obs_bundle.epist_layer_a);
        add_l(pimpl->obs_bundle.epist_layer_b);
        if (pimpl->obs_bundle.has_dir_bank) {
            for (const auto & loc : pimpl->obs_bundle.dir_bank.loci) add_l(loc.layer);
        }
    } else if (pimpl->kind == llama_npz_kind::DIRECTION_BANK) {
        for (const auto & loc : pimpl->standalone_dirs.loci) add_l(loc.layer);
    } else if (pimpl->kind == llama_npz_kind::CARTO_SPACE) {
        if (default_layer >= 0) {
            add_l(default_layer);
        } else {
            for (const auto & kv : pimpl->carto_space.models) {
                add_l(pimpl->resolve_carto_il(nullptr, model_n_layer > 0 ? model_n_layer : std::max(kv.second.n_states - 1, 1), -1, &kv.second));
            }
        }
    } else if (pimpl->kind == llama_npz_kind::CARTO_LENS) {
        if (default_layer >= 0) {
            add_l(default_layer);
        } else {
            const int32_t nl = model_n_layer > 0 ? model_n_layer : 24;
            for (const auto & m : pimpl->carto_lenses) {
                for (const auto & g : m.align_meta) {
                    int32_t st = m.n_states > 1 ? (int32_t) std::llround((double) g.recommended_layer * nl / (m.n_states - 1)) : g.recommended_layer;
                    add_l(std::clamp(st - 1, 0, nl - 1));
                }
            }
            for (const auto & r : pimpl->radar_meta) {
                int32_t st = pimpl->radar_n_states > 1 ? (int32_t) std::llround((double) r.recommended_layer * nl / (pimpl->radar_n_states - 1)) : r.recommended_layer;
                add_l(std::clamp(st - 1, 0, nl - 1));
            }
            if (ls.empty()) add_l((nl * 3) / 5);
        }
    } else {
        int32_t il = default_layer >= 0 ? default_layer : (model_n_layer > 0 ? (model_n_layer * 3) / 5 : 0);
        add_l(il);
    }
    std::sort(ls.begin(), ls.end());
    return ls;
}

// ---------------------------------------------------------------------------
// 6. Apply `.npz` steering / subspace / Cayley / transplant operators
// ---------------------------------------------------------------------------

static bool apply_vector_by_mode(
        llama_context * ctx,
        int32_t n_layer,
        int32_t n_embd,
        const std::map<int32_t, std::vector<double>> & dh_by_layer,
        const std::map<int32_t, std::vector<double>> & base_by_layer,
        const std::string & mode,
        float band,
        std::string * err) {
    if (dh_by_layer.empty()) return true;

    if (mode == "cvec" || mode == "linear_add") {
        std::vector<float> buf((size_t) std::max(n_layer - 1, 1) * n_embd, 0.0f);
        int32_t min_l = n_layer, max_l = 1;
        for (const auto & kv : dh_by_layer) {
            int32_t il = kv.first;
            if (il <= 0 || il >= n_layer) continue;
            min_l = std::min(min_l, il);
            max_l = std::max(max_l, il);
            float * dst = buf.data() + (size_t) (il - 1) * n_embd;
            for (int32_t d = 0; d < n_embd; ++d) dst[d] = (float) kv.second[(size_t) d];
        }
        if (min_l <= max_l) {
            if (llama_set_adapter_cvec(ctx, buf.data(), buf.size(), n_embd, min_l, max_l) != 0) {
                if (err) *err = "llama_set_adapter_cvec failed";
                return false;
            }
        }
        return true;
    }

    const bool use_tunnel = (mode == "tunnel");
    for (const auto & kv : dh_by_layer) {
        const int32_t il = kv.first;
        if (il < 0 || il >= n_layer) continue;
        const double sz = vec_norm(kv.second);
        if (sz <= 1e-8) continue;
        std::vector<float> u((size_t) n_embd);
        double b0 = 0.0;
        auto bit = base_by_layer.find(il);
        for (int32_t d = 0; d < n_embd; ++d) {
            const double ud = kv.second[(size_t) d] / sz;
            u[(size_t) d] = (float) ud;
            if (bit != base_by_layer.end() && (int32_t) bit->second.size() == n_embd) {
                b0 += bit->second[(size_t) d] * ud;
            }
        }
        const float target = bit != base_by_layer.end() ? (float) (b0 + sz) : 1e6f;
        const float cap    = (float) sz;
        const float tol    = std::max(0.0f, band) * cap;
        int rc = use_tunnel
                ? llama_set_adapter_tunnel(ctx, il, u.data(), n_embd, target, cap, tol)
                : llama_set_adapter_ot(ctx, il, 1, u.data(), n_embd, nullptr, nullptr, target, cap, tol);
        if (rc != 0) {
            if (err) *err = (use_tunnel ? "llama_set_adapter_tunnel" : "llama_set_adapter_ot") + std::string(" failed at layer ") + std::to_string(il);
            return false;
        }
    }
    return true;
}

bool llama_npz_bundle::apply_to_context(
        llama_context * ctx,
        const llama_npz_apply_params & params,
        std::string * err) const {
    if (!ctx) {
        if (err) *err = "null llama_context";
        return false;
    }
    const llama_model * model   = llama_get_model(ctx);
    const int32_t       n_embd  = llama_model_n_embd(model);
    const int32_t       n_layer = llama_model_n_layer(model);
    const int32_t       def_il  = params.layer >= 0 ? std::clamp(params.layer, 0, std::max(n_layer - 1, 0))
                                                    : std::clamp((n_layer * 3) / 5, 0, std::max(n_layer - 1, 0));
    const std::string   mode    = str_lower(params.mode.empty() ? "auto" : params.mode);

    // 0A. Cartography `.carto.npz` space (`CARTO_SPACE`)
    if (pimpl->kind == llama_npz_kind::CARTO_SPACE) {
        const auto & cs = pimpl->carto_space;
        const carto_model_entry * me = pimpl->match_carto_model(params.model_name, n_embd, model);
        if (!me || me->d_native != n_embd) {
            if (err) {
                *err = "no calibrated native operator in '" + cs.space_id + "' (.carto.npz) matches model n_embd=" +
                       std::to_string(n_embd) + "; calibrate/export this GGUF model via llm-cartography first";
            }
            return false;
        }
        const int32_t il = pimpl->resolve_carto_il(model, n_layer, params.layer, me);

        std::string eff_m = mode;
        if (eff_m == "auto") {
            if (!params.packet_2d.empty()) {
                eff_m = "transplant";
            } else {
                eff_m = "cayley";
            }
        }

        if ((eff_m == "cvec" || eff_m == "linear_add") && !params.allow_unsafe_linear) {
            for (const auto & fb : cs.forbidden_actions) {
                if (fb.find("linear_add") != std::string::npos) {
                    if (err) {
                        *err = "forbidden steering mode '" + eff_m + "' on '" + cs.space_id + "' (" + cs.topology + "): " +
                               fb + " — use --npz-mode cayley (default) or pass --npz-allow-unsafe-linear";
                    }
                    return false;
                }
            }
        }

        std::vector<float> U2_row((size_t) 2 * (size_t) n_embd);
        for (int32_t d = 0; d < n_embd; ++d) {
            U2_row[(size_t) d]          = (float) me->U_native[(size_t) d * 2 + 0];
            U2_row[(size_t) n_embd + d] = (float) me->U_native[(size_t) d * 2 + 1];
        }

        if (eff_m == "cayley" || eff_m == "cayley_rotation_so2") {
            float t_val = params.strength;
            if (!params.steer.empty()) {
                t_val = params.strength * params.steer[0].second;
            }
            if (llama_set_adapter_cayley(ctx, il, 1, U2_row.data(), &t_val, n_embd, params.skip_bos ? 1 : 0) != 0) {
                if (err) *err = "llama_set_adapter_cayley failed at layer " + std::to_string(il);
                return false;
            }
            return true;
        }

        if (eff_m == "transplant" || eff_m == "geodesic_transplant") {
            double dx = 0.0, dy = 0.0;
            bool has_xy = false;
            if (params.packet_2d.size() >= 2) {
                dx = (double) params.packet_2d[0] * (double) params.strength;
                dy = (double) params.packet_2d[1] * (double) params.strength;
                has_xy = true;
            } else if (!params.steer.empty()) {
                for (const auto & sp : params.steer) {
                    const std::string k = str_lower(sp.first);
                    if (k == "x" || k == "c0" || k == "0") { dx = (double) (params.strength * sp.second); has_xy = true; }
                    if (k == "y" || k == "c1" || k == "1") { dy = (double) (params.strength * sp.second); has_xy = true; }
                }
            }
            if (!has_xy) {
                dx = (double) params.strength;
                dy = 0.0;
            }
            if (me->coord_scale.size() >= 2) {
                const double sx = std::fabs(me->coord_scale[0]) > 1e-6 ? me->coord_scale[0] : 1.0;
                const double sy = std::fabs(me->coord_scale[1]) > 1e-6 ? me->coord_scale[1] : 1.0;
                dx /= sx;
                dy /= sy;
            }
            const float donor_f[2] = { (float) dx, (float) dy };
            if (llama_set_adapter_transplant(ctx, il, U2_row.data(), donor_f, n_embd, params.max_cap_frac, params.skip_bos ? 1 : 0) != 0) {
                if (err) *err = "llama_set_adapter_transplant failed at layer " + std::to_string(il);
                return false;
            }
            return true;
        }

        std::vector<double> dh((size_t) n_embd, 0.0);
        const bool use_w = (int32_t) me->w_native.size() == n_embd && vec_norm(me->w_native) > 1e-8;
        const double wn = use_w ? vec_norm(me->w_native) : 1.0;
        for (int32_t d = 0; d < n_embd; ++d) {
            const double dir_d = use_w ? (me->w_native[(size_t) d] / wn) : me->U_native[(size_t) d * 2 + 0];
            dh[(size_t) d] = (double) params.strength * dir_d;
        }
        std::map<int32_t, std::vector<double>> bmap;
        if ((int32_t) me->mu_native.size() == n_embd) bmap[il] = me->mu_native;
        return apply_vector_by_mode(ctx, n_layer, n_embd, {{il, dh}}, bmap, eff_m, params.band, err);
    }

    // 0B. Cartography Blind-64D Live Lens (`CARTO_LENS`)
    if (pimpl->kind == llama_npz_kind::CARTO_LENS) {
        const carto_lens_model * lm = pimpl->match_carto_lens(params.model_name, n_embd, model);
        if (!lm || lm->d_native != n_embd) {
            if (err) *err = "no Blind-64D lens in .npz matches model n_embd=" + std::to_string(n_embd);
            return false;
        }

        auto build_scrubbed_W_l = [&](int32_t st_idx) -> std::vector<double> {
            const int32_t s = std::clamp(st_idx, 0, lm->n_states - 1);
            std::vector<double> Wl(lm->W_proj.begin() + (size_t) s * n_embd * 64,
                                   lm->W_proj.begin() + (size_t) (s + 1) * n_embd * 64);
            if (lm->r_sink > 0) {
                const double * Us = lm->U_sink_scrub.data() + (size_t) s * 64 * lm->r_sink;
                for (int32_t d = 0; d < n_embd; ++d) {
                    double * wrow = Wl.data() + (size_t) d * 64;
                    for (int32_t r = 0; r < lm->r_sink; ++r) {
                        double dot = 0.0;
                        for (int c = 0; c < 64; ++c) dot += wrow[c] * Us[(size_t) c * lm->r_sink + r];
                        for (int c = 0; c < 64; ++c) wrow[c] -= dot * Us[(size_t) c * lm->r_sink + r];
                    }
                }
            }
            return Wl;
        };

        if (!params.steer.empty()) {
            std::map<int32_t, std::vector<float>> planes_by_il;
            std::map<int32_t, std::vector<float>> strengths_by_il;

            for (const auto & sp : params.steer) {
                const std::string qk = str_alnum_key(sp.first);
                const float eff_t    = params.strength * sp.second;
                if (std::fabs(eff_t) <= 1e-8f) continue;

                int found_align = -1;
                for (size_t gi = 0; gi < lm->align_meta.size(); ++gi) {
                    const std::string gk1 = str_alnum_key(lm->align_meta[gi].id);
                    const std::string gk2 = str_alnum_key("alignment_" + lm->align_meta[gi].id);
                    if (qk == gk1 || qk == gk2 || gk2.find(qk) != std::string::npos) {
                        found_align = (int) gi;
                        break;
                    }
                }
                int found_radar = -1;
                if (found_align < 0) {
                    for (size_t ri = 0; ri < pimpl->radar_meta.size(); ++ri) {
                        const std::string rk1 = str_alnum_key(pimpl->radar_meta[ri].id);
                        const std::string rk2 = str_alnum_key("radar_" + pimpl->radar_meta[ri].id);
                        if (qk == rk1 || qk == rk2 || rk2.find(qk) != std::string::npos) {
                            found_radar = (int) ri;
                            break;
                        }
                    }
                }
                if (found_align < 0 && found_radar < 0) {
                    if (err) *err = "unknown alignment or radar gauge '" + sp.first + "' in CartoLens .npz";
                    return false;
                }

                int32_t st_idx = 1;
                std::vector<double> w1(64, 0.0), w2(64, 0.0);
                if (found_align >= 0) {
                    const int32_t rec_l = lm->align_meta[(size_t) found_align].recommended_layer;
                    st_idx = params.layer >= 0 ? (params.layer + 1) : std::clamp(rec_l, 1, lm->n_states - 1);
                    const int32_t wl1 = std::clamp(st_idx, 0, lm->align_n_states - 1);
                    const int32_t wl2 = wl1 >= 3 ? std::max(1, wl1 - 2) : std::min(lm->align_n_states - 1, wl1 + 2);
                    const double * p1 = lm->align_weights.data() + ((size_t) found_align * lm->align_n_states + wl1) * 64;
                    const double * p2 = lm->align_weights.data() + ((size_t) found_align * lm->align_n_states + wl2) * 64;
                    w1.assign(p1, p1 + 64);
                    w2.assign(p2, p2 + 64);
                } else {
                    const int32_t rec_r = pimpl->radar_meta[(size_t) found_radar].recommended_layer;
                    st_idx = params.layer >= 0 ? (params.layer + 1)
                           : std::clamp((int32_t) std::llround((double) rec_r * (lm->n_states - 1) / std::max(pimpl->radar_n_states - 1, 1)), 1, lm->n_states - 1);
                    const int32_t rl1 = std::clamp((int32_t) std::llround((double) st_idx * (pimpl->radar_n_states - 1) / std::max(lm->n_states - 1, 1)), 0, pimpl->radar_n_states - 1);
                    const int32_t rl2 = std::max(1, rl1 - 2);
                    const double * p1 = pimpl->radar_weights.data() + ((size_t) found_radar * pimpl->radar_n_states + rl1) * 64;
                    const double * p2 = pimpl->radar_weights.data() + ((size_t) found_radar * pimpl->radar_n_states + rl2) * 64;
                    w1.assign(p1, p1 + 64);
                    w2.assign(p2, p2 + 64);
                }

                const auto Wl = build_scrubbed_W_l(st_idx);
                std::vector<double> V_nat((size_t) n_embd * 2, 0.0);
                for (int32_t d = 0; d < n_embd; ++d) {
                    double s0 = 0.0, s1 = 0.0;
                    const double * wrow = Wl.data() + (size_t) d * 64;
                    for (int c = 0; c < 64; ++c) {
                        s0 += wrow[c] * w1[(size_t) c];
                        s1 += wrow[c] * w2[(size_t) c];
                    }
                    V_nat[(size_t) d * 2 + 0] = s0;
                    V_nat[(size_t) d * 2 + 1] = s1;
                }
                orthonormalize_cols_sign_preserving(V_nat, n_embd, 2);

                const int32_t il = std::clamp(st_idx - 1, 0, n_layer - 1);
                auto & pl_vec = planes_by_il[il];
                const size_t base = pl_vec.size();
                pl_vec.resize(base + (size_t) 2 * n_embd);
                for (int32_t d = 0; d < n_embd; ++d) {
                    pl_vec[base + (size_t) d]          = (float) V_nat[(size_t) d * 2 + 0];
                    pl_vec[base + (size_t) n_embd + d] = (float) V_nat[(size_t) d * 2 + 1];
                }
                strengths_by_il[il].push_back(eff_t);
            }

            for (const auto & kv : planes_by_il) {
                const int32_t il = kv.first;
                const auto & stv = strengths_by_il[il];
                if (llama_set_adapter_cayley(ctx, il, (int32_t) stv.size(), kv.second.data(), stv.data(), n_embd, params.skip_bos ? 1 : 0) != 0) {
                    if (err) *err = "llama_set_adapter_cayley failed on CartoLens at layer " + std::to_string(il);
                    return false;
                }
            }
            if (mode != "scrub") return true;
        }

        // Native rank-r SinkScrubber at `def_il` (or all layers when `params.layer == -2`)
        if (lm->r_sink <= 0) return true;
        std::vector<int32_t> scrub_layers;
        if (params.layer == -2) {
            for (int32_t il = 0; il < n_layer; ++il) scrub_layers.push_back(il);
        } else {
            scrub_layers.push_back(def_il);
        }
        for (int32_t il : scrub_layers) {
            const int32_t st_idx = std::clamp(il + 1, 0, lm->n_states - 1);
            const double * Wp = lm->W_proj.data() + (size_t) st_idx * n_embd * 64;
            const double * Us = lm->U_sink_scrub.data() + (size_t) st_idx * 64 * lm->r_sink;
            std::vector<double> Q_nat((size_t) n_embd * lm->r_sink, 0.0);
            for (int32_t d = 0; d < n_embd; ++d) {
                for (int32_t r = 0; r < lm->r_sink; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < 64; ++c) acc += Wp[(size_t) d * 64 + c] * Us[(size_t) c * lm->r_sink + r];
                    Q_nat[(size_t) d * lm->r_sink + r] = acc;
                }
            }
            orthonormalize_cols_sign_preserving(Q_nat, n_embd, lm->r_sink);
            std::vector<float> W_f((size_t) lm->r_sink * n_embd), A_f((size_t) n_embd * lm->r_sink);
            for (int32_t d = 0; d < n_embd; ++d) {
                for (int32_t r = 0; r < lm->r_sink; ++r) {
                    const float v = (float) Q_nat[(size_t) d * lm->r_sink + r];
                    A_f[(size_t) d * lm->r_sink + r] = v;
                    W_f[(size_t) r * n_embd + d]     = v;
                }
            }
            if (llama_set_adapter_subspace(ctx, il, lm->r_sink, n_embd, nullptr, W_f.data(), A_f.data(),
                                           1.0f, -params.strength, params.preserve_norm ? 1 : 0, params.skip_bos ? 1 : 0) != 0) {
                if (err) *err = "llama_set_adapter_subspace (CartoLens scrub) failed";
                return false;
            }
        }
        return true;
    }

    // 1. Eq1ExternalGlassesBank & PontryaginTransverseAtlas
    if (pimpl->kind == llama_npz_kind::EQ1_GLASSES || pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS) {
        const glasses_observer * g = pimpl->match_glasses(params.model_name, n_embd, model);
        if (!g || g->d_native != n_embd) {
            if (err) *err = "no observer in glasses/atlas .npz matches model n_embd=" + std::to_string(n_embd);
            return false;
        }

        if (!params.steer.empty()) {
            std::vector<double> dh((size_t) n_embd, 0.0);
            for (const auto & sp : params.steer) {
                int j = -1;
                if ((sp.first[0] == 's' || sp.first[0] == 'z') && sp.first.size() > 1) {
                    try { j = std::stoi(sp.first.substr(1)); } catch (...) { j = -1; }
                } else {
                    try { j = std::stoi(sp.first); } catch (...) { j = -1; }
                }
                if (j >= 0 && j < g->k_shared) {
                    for (int32_t d = 0; d < n_embd; ++d) {
                        dh[(size_t) d] += (double) (params.strength * sp.second) * g->A_native[(size_t) d * g->k_shared + j];
                    }
                }
            }
            const std::string vmode = (mode == "auto" || mode == "scrub" || mode == "denoise") ? "ot" : mode;
            if (!apply_vector_by_mode(ctx, n_layer, n_embd, {{def_il, dh}}, {{def_il, g->mu}}, vmode, params.band, err)) {
                return false;
            }
            if (mode != "scrub" && mode != "denoise") return true;
        }

        const bool do_scrub = (mode == "scrub") || (mode == "auto" && g->r_drift > 0);
        std::vector<float> mu_f(n_embd);
        for (int32_t d = 0; d < n_embd; ++d) mu_f[(size_t) d] = (float) g->mu[(size_t) d];

        if (do_scrub) {
            if (g->r_drift <= 0) return true;
            const int32_t r = g->r_drift;
            std::vector<float> W_f((size_t) r * n_embd), A_f((size_t) n_embd * r);
            for (int32_t d = 0; d < n_embd; ++d) {
                for (int32_t j = 0; j < r; ++j) {
                    const float v = (float) g->U_drift[(size_t) d * r + j];
                    A_f[(size_t) d * r + j]      = v;
                    W_f[(size_t) j * n_embd + d] = v;
                }
            }
            if (llama_set_adapter_subspace(ctx, def_il, r, n_embd, mu_f.data(), W_f.data(), A_f.data(),
                                           1.0f, -params.strength, params.preserve_norm ? 1 : 0, params.skip_bos ? 1 : 0) != 0) {
                if (err) *err = "llama_set_adapter_subspace (scrub) failed";
                return false;
            }
            return true;
        } else {
            const int32_t k = g->k_shared;
            std::vector<float> W_f(g->W_solo.size()), A_f(g->A_native.size());
            for (size_t i = 0; i < g->W_solo.size(); ++i)   W_f[i] = (float) g->W_solo[i];
            for (size_t i = 0; i < g->A_native.size(); ++i) A_f[i] = (float) g->A_native[i];
            const float alpha = std::clamp(params.strength, 0.0f, 1.0f);
            if (llama_set_adapter_subspace(ctx, def_il, k, n_embd, mu_f.data(), W_f.data(), A_f.data(),
                                           1.0f - alpha, alpha, params.preserve_norm ? 1 : 0, params.skip_bos ? 1 : 0) != 0) {
                if (err) *err = "llama_set_adapter_subspace (denoise) failed";
                return false;
            }
            return true;
        }
    }

    // 2. MultiObserverBundle or Standalone DirectionBank
    if (pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE || pimpl->kind == llama_npz_kind::DIRECTION_BANK) {
        const int32_t bundle_embd = pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE
                ? pimpl->obs_bundle.hidden_size : pimpl->standalone_dirs.hidden_size;
        if (bundle_embd != n_embd) {
            if (err) *err = "bundle hidden_size=" + std::to_string(bundle_embd) + " != model n_embd=" + std::to_string(n_embd);
            return false;
        }

        std::map<int32_t, std::vector<double>> dh_by_l;
        std::map<int32_t, std::vector<double>> base_by_l;

        auto add_dh = [&](int32_t il, const std::vector<double> & v, const std::vector<double> * b0) {
            auto & cur = dh_by_l[il];
            if (cur.empty()) cur.assign((size_t) n_embd, 0.0);
            for (int32_t d = 0; d < n_embd; ++d) cur[(size_t) d] += v[(size_t) d];
            if (b0 && (int32_t) b0->size() == n_embd && base_by_l.find(il) == base_by_l.end()) {
                base_by_l[il] = *b0;
            }
        };

        const direction_bank_data * dbank = (pimpl->kind == llama_npz_kind::DIRECTION_BANK)
                ? &pimpl->standalone_dirs
                : (pimpl->obs_bundle.has_dir_bank ? &pimpl->obs_bundle.dir_bank : nullptr);

        for (const auto & sp : params.steer) {
            const std::string & dname = sp.first;
            const double eff_s = (double) (params.strength * sp.second);
            if (std::fabs(eff_s) <= 1e-9) continue;

            bool resolved = false;
            if (pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE) {
                const auto & b = pimpl->obs_bundle;
                auto ait = b.axis_stats.find(dname);
                if (ait != b.axis_stats.end() && !ait->second.empty()) {
                    const size_t n_ls = ait->second.size();
                    double w_sum = 0.0;
                    auto wit = b.steer_weights_by_dial.find(dname);
                    for (const auto & lk : ait->second) {
                        w_sum += (wit != b.steer_weights_by_dial.end() && wit->second.count(lk.first))
                                ? std::max(wit->second.at(lk.first), 0.0) : 1.0;
                    }
                    for (const auto & lk : ait->second) {
                        const int32_t il = lk.first;
                        const auto &  st = lk.second;
                        const double rw  = (wit != b.steer_weights_by_dial.end() && wit->second.count(il))
                                ? std::max(wit->second.at(il), 0.0) : 1.0;
                        const double lw  = w_sum > 1e-12 ? ((double) n_ls * rw / w_sum) : 1.0;
                        const double sc  = 0.5 * eff_s * st.nsz * lw;
                        std::vector<double> v((size_t) n_embd);
                        for (int32_t d = 0; d < n_embd; ++d) v[(size_t) d] = sc * st.ndir[(size_t) d];
                        add_dh(il, v, &st.mean0);
                    }
                    resolved = true;
                } else {
                    std::vector<int32_t> ls;
                    auto sit = b.steer_layers_by_dial.find(dname);
                    if (sit != b.steer_layers_by_dial.end()) {
                        ls = sit->second;
                    } else {
                        for (const auto & kv : b.layer_dials) ls.push_back(kv.first);
                    }
                    for (int32_t il : ls) {
                        auto dit = b.layer_dials.find(il);
                        if (dit == b.layer_dials.end()) continue;
                        int j = dit->second.index_of(dname);
                        if (j < 0) continue;
                        auto v = dit->second.direction_sd(j);
                        for (double & x : v) x *= eff_s;
                        dit->second.decouple(v, params.pins);
                        add_dh(il, v, &dit->second.global_mean);
                        resolved = true;
                    }
                }
            }

            if (!resolved && dbank) {
                for (const auto & loc : dbank->loci) {
                    for (int a = 0; a < loc.d_int; ++a) {
                        if (loc.coord_names[(size_t) a] == dname || (loc.d_int == 1 && loc.id == dname)) {
                            auto v = loc.chord_direction(a, n_embd);
                            for (double & x : v) x *= eff_s;
                            add_dh(loc.layer, v, &loc.mu);
                            resolved = true;
                        }
                    }
                }
            }
            if (!resolved) {
                if (err) *err = "unknown dial or direction '" + dname + "' in bundle";
                return false;
            }
        }

        if (pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE) {
            const auto & b = pimpl->obs_bundle;
            for (auto & kv : dh_by_l) {
                const int32_t il = kv.first;
                for (const auto & o : b.observers) {
                    if (o.layer == il && o.n_sinks > 0) {
                        project_off_rows(kv.second, o.sink_basis, o.n_sinks, n_embd);
                    }
                }
                for (const auto & pn : params.pins) {
                    auto ait = b.axis_stats.find(pn);
                    if (ait != b.axis_stats.end() && ait->second.count(il)) {
                        project_off_rows(kv.second, ait->second.at(il).wdir, 1, n_embd);
                    }
                }
            }
        }

        const std::string eff_m = (mode == "auto") ? "ot" : mode;
        return apply_vector_by_mode(ctx, n_layer, n_embd, dh_by_l, base_by_l, eff_m, params.band, err);
    }

    // 3. StanceBank
    if (pimpl->kind == llama_npz_kind::STANCE_BANK) {
        const auto & sb = pimpl->stance_bank;
        if (sb.dim != n_embd) {
            if (err) *err = "StanceBank dim=" + std::to_string(sb.dim) + " != model n_embd=" + std::to_string(n_embd);
            return false;
        }
        std::vector<double> dh((size_t) n_embd, 0.0);
        for (const auto & sp : params.steer) {
            int j = sb.index_of(sp.first);
            if (j < 0) {
                if (err) *err = "unknown stance '" + sp.first + "'";
                return false;
            }
            const double sc = (double) (params.strength * sp.second) * sb.step_norms[(size_t) j];
            for (int32_t d = 0; d < n_embd; ++d) {
                dh[(size_t) d] += sc * sb.unit_dirs[(size_t) j * n_embd + d];
            }
        }
        for (const auto & pn : params.pins) {
            int j = sb.index_of(pn);
            if (j >= 0) {
                std::vector<double> u_p(sb.unit_dirs.begin() + (size_t) j * n_embd,
                                        sb.unit_dirs.begin() + (size_t) (j + 1) * n_embd);
                project_off_rows(dh, u_p, 1, n_embd);
            }
        }
        const std::string eff_m = (mode == "auto") ? "ot" : mode;
        return apply_vector_by_mode(ctx, n_layer, n_embd, {{def_il, dh}}, {{def_il, sb.neutral_mean}}, eff_m, params.band, err);
    }

    // 4. DialBank
    if (pimpl->kind == llama_npz_kind::DIAL_BANK) {
        const auto & db = pimpl->dial_bank;
        if (db.dim != n_embd) {
            if (err) *err = "DialBank dim=" + std::to_string(db.dim) + " != model n_embd=" + std::to_string(n_embd);
            return false;
        }
        std::vector<double> dh((size_t) n_embd, 0.0);
        for (const auto & sp : params.steer) {
            int j = db.index_of(sp.first);
            if (j < 0) {
                if (err) *err = "unknown dial '" + sp.first + "'";
                return false;
            }
            auto v = db.direction_sd(j);
            const double sc = (double) (params.strength * sp.second);
            for (int32_t d = 0; d < n_embd; ++d) dh[(size_t) d] += sc * v[(size_t) d];
        }
        db.decouple(dh, params.pins);
        const std::string eff_m = (mode == "auto") ? "ot" : mode;
        return apply_vector_by_mode(ctx, n_layer, n_embd, {{def_il, dh}}, {{def_il, db.global_mean}}, eff_m, params.band, err);
    }

    // 5. StateBus & MultiObserverCalculus
    if (pimpl->kind == llama_npz_kind::STATE_BUS || pimpl->kind == llama_npz_kind::MULTIOBSERVER_CALCULUS) {
        const model_port_data * pt = pimpl->match_port(params.model_name, n_embd, model);
        if (!pt || pt->obs_dim != n_embd) {
            if (err) *err = "no StateBus port matches model n_embd=" + std::to_string(n_embd);
            return false;
        }
        if (mode == "denoise" || (mode == "auto" && params.steer.empty())) {
            std::vector<float> mu_f(n_embd), W_f(pt->wls_decoder.size()), A_f(pt->A.size());
            for (int32_t d = 0; d < n_embd; ++d) mu_f[(size_t) d] = (float) pt->mu[(size_t) d];
            for (size_t i = 0; i < W_f.size(); ++i) W_f[i] = (float) pt->wls_decoder[i];
            for (size_t i = 0; i < A_f.size(); ++i) A_f[i] = (float) pt->A[i];
            const float alpha = std::clamp(params.strength, 0.0f, 1.0f);
            if (llama_set_adapter_subspace(ctx, def_il, pt->k_bus, n_embd, mu_f.data(), W_f.data(), A_f.data(),
                                           1.0f - alpha, alpha, params.preserve_norm ? 1 : 0, params.skip_bos ? 1 : 0) != 0) {
                if (err) *err = "llama_set_adapter_subspace (StateBus denoise) failed";
                return false;
            }
            return true;
        }

        std::vector<double> ds((size_t) pt->k_bus, 0.0);
        for (const auto & sp : params.steer) {
            const double val = (double) (params.strength * sp.second);
            int idx_d = pimpl->bus_has_dials ? pimpl->bus_dials.index_of(sp.first) : -1;
            if (idx_d >= 0) {
                auto dv = pimpl->bus_dials.direction_sd(idx_d);
                for (int k = 0; k < pt->k_bus; ++k) ds[(size_t) k] += val * dv[(size_t) k];
            } else {
                int k = -1;
                if ((sp.first[0] == 's' || sp.first[0] == 'z') && sp.first.size() > 1) {
                    try { k = std::stoi(sp.first.substr(1)); } catch (...) { k = -1; }
                } else {
                    try { k = std::stoi(sp.first); } catch (...) { k = -1; }
                }
                if (k < 0 || k >= pt->k_bus) {
                    if (err) *err = "unknown StateBus dial or coordinate '" + sp.first + "'";
                    return false;
                }
                ds[(size_t) k] += val;
            }
        }
        if (pimpl->bus_has_dials && !params.pins.empty()) {
            pimpl->bus_dials.decouple(ds, params.pins);
        }
        if (pimpl->bus_content_rows > 0) {
            project_off_rows(ds, pimpl->bus_content_basis, pimpl->bus_content_rows, pt->k_bus);
        }
        std::vector<double> dh((size_t) n_embd, 0.0);
        for (int32_t d = 0; d < n_embd; ++d) {
            double s = 0.0;
            for (int k = 0; k < pt->k_bus; ++k) s += pt->A[(size_t) d * pt->k_bus + k] * ds[(size_t) k];
            dh[(size_t) d] = s;
        }
        if (pt->n_dyn > 0) {
            project_off_rows(dh, pt->dyn_basis, pt->n_dyn, n_embd);
        }
        const std::string eff_m = (mode == "auto") ? "ot" : mode;
        return apply_vector_by_mode(ctx, n_layer, n_embd, {{def_il, dh}}, {{def_il, pt->mu}}, eff_m, params.band, err);
    }

    // 6. Raw per-layer vectors
    if (pimpl->kind == llama_npz_kind::RAW_VECTORS) {
        if (pimpl->raw_n_embd != n_embd) {
            if (err) *err = "raw .npz vector dim=" + std::to_string(pimpl->raw_n_embd) + " != model n_embd=" + std::to_string(n_embd);
            return false;
        }
        std::map<int32_t, std::vector<double>> dh_by_l;
        for (const auto & kv : pimpl->raw_layer_vecs) {
            int32_t il = kv.first >= 0 ? kv.first : def_il;
            std::vector<double> v = kv.second;
            for (double & x : v) x *= (double) params.strength;
            dh_by_l[il] = std::move(v);
        }
        const std::string eff_m = (mode == "auto") ? "cvec" : mode;
        return apply_vector_by_mode(ctx, n_layer, n_embd, dh_by_l, {}, eff_m, params.band, err);
    }

    if (err) *err = "unsupported .npz bundle kind";
    return false;
}

// ---------------------------------------------------------------------------
// 7. `--control-vector` `.npz` extractor
// ---------------------------------------------------------------------------

bool llama_npz_bundle::extract_cvec_data(
        int32_t n_layer,
        const std::string & selector,
        float strength,
        int32_t & out_n_embd,
        std::vector<float> & out_data,
        std::string * err) const {
    out_n_embd = -1;
    out_data.clear();
    const int32_t def_il = std::clamp((n_layer * 3) / 5, 1, std::max(n_layer - 1, 1));

    auto put_layer = [&](int32_t n_embd, int32_t il, const std::vector<double> & v) {
        if (il <= 0 || il >= n_layer) return;
        out_n_embd = n_embd;
        out_data.resize(std::max(out_data.size(), (size_t) il * n_embd), 0.0f);
        float * dst = out_data.data() + (size_t) (il - 1) * n_embd;
        for (int32_t d = 0; d < n_embd; ++d) dst[d] += (float) (v[(size_t) d] * (double) strength);
    };

    if (pimpl->kind == llama_npz_kind::RAW_VECTORS) {
        for (const auto & kv : pimpl->raw_layer_vecs) {
            put_layer(pimpl->raw_n_embd, kv.first >= 1 ? kv.first : def_il, kv.second);
        }
        return out_n_embd > 0;
    }

    const std::string sel = str_trim(selector);
    if (pimpl->kind == llama_npz_kind::CARTO_SPACE) {
        const carto_model_entry * me = pimpl->match_carto_model(sel, 0, nullptr);
        if (!me) {
            if (err) *err = "model selector '" + sel + "' not found in .carto.npz";
            return false;
        }
        const int32_t il = std::max(1, pimpl->resolve_carto_il(nullptr, n_layer, -1, me));
        std::vector<double> v((size_t) me->d_native);
        for (int32_t d = 0; d < me->d_native; ++d) v[(size_t) d] = me->U_native[(size_t) d * 2 + 0];
        put_layer(me->d_native, il, v);
        return out_n_embd > 0;
    }

    if (pimpl->kind == llama_npz_kind::STANCE_BANK) {
        const auto & sb = pimpl->stance_bank;
        int j = sel.empty() ? 0 : sb.index_of(sel);
        if (j < 0 || (size_t) j >= sb.stances.size()) {
            if (err) *err = "stance '" + sel + "' not found in StanceBank .npz";
            return false;
        }
        std::vector<double> v((size_t) sb.dim);
        for (int32_t d = 0; d < sb.dim; ++d) v[(size_t) d] = sb.step_norms[(size_t) j] * sb.unit_dirs[(size_t) j * sb.dim + d];
        put_layer(sb.dim, def_il, v);
        return out_n_embd > 0;
    }

    if (pimpl->kind == llama_npz_kind::DIAL_BANK) {
        const auto & db = pimpl->dial_bank;
        int j = sel.empty() ? 0 : db.index_of(sel);
        if (j < 0 || (size_t) j >= db.names.size()) {
            if (err) *err = "dial '" + sel + "' not found in DialBank .npz";
            return false;
        }
        put_layer(db.dim, def_il, db.direction_sd(j));
        return out_n_embd > 0;
    }

    if (pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE) {
        const auto & b = pimpl->obs_bundle;
        std::string target = sel;
        if (target.empty() && !b.axis_stats.empty()) target = b.axis_stats.begin()->first;
        if (target.empty() && b.has_latent_dials && !b.latent_dials.names.empty()) target = b.latent_dials.names[0];

        auto ait = b.axis_stats.find(target);
        if (ait != b.axis_stats.end()) {
            for (const auto & lk : ait->second) {
                std::vector<double> v((size_t) b.hidden_size);
                for (int32_t d = 0; d < b.hidden_size; ++d) v[(size_t) d] = 0.5 * lk.second.nsz * lk.second.ndir[(size_t) d];
                put_layer(b.hidden_size, lk.first, v);
            }
            return out_n_embd > 0;
        }
        for (const auto & lk : b.layer_dials) {
            int j = lk.second.index_of(target);
            if (j >= 0) put_layer(b.hidden_size, lk.first, lk.second.direction_sd(j));
        }
        if (out_n_embd > 0) return true;
        if (b.has_dir_bank) {
            for (const auto & loc : b.dir_bank.loci) {
                for (int a = 0; a < loc.d_int; ++a) {
                    if (loc.coord_names[(size_t) a] == target || loc.id == target) {
                        put_layer(b.hidden_size, std::max(loc.layer, 1), loc.chord_direction(a, b.hidden_size));
                    }
                }
            }
            if (out_n_embd > 0) return true;
        }
        if (err) *err = "selector '" + target + "' not found in MultiObserverBundle .npz";
        return false;
    }

    if (pimpl->kind == llama_npz_kind::DIRECTION_BANK) {
        const auto & db = pimpl->standalone_dirs;
        std::string target = sel.empty() && !db.loci.empty() ? db.loci[0].coord_names[0] : sel;
        for (const auto & loc : db.loci) {
            for (int a = 0; a < loc.d_int; ++a) {
                if (loc.coord_names[(size_t) a] == target || loc.id == target) {
                    put_layer(db.hidden_size, std::max(loc.layer, 1), loc.chord_direction(a, db.hidden_size));
                }
            }
        }
        return out_n_embd > 0;
    }

    if (err) *err = "use --npz for subspace/Cayley/glasses/StateBus .npz files";
    return false;
}

// ---------------------------------------------------------------------------
// 8. Live Telemetry (`read_json`), `encode_shared`, `translate_state`
// ---------------------------------------------------------------------------

std::string llama_npz_bundle::read_json(
        const std::map<int32_t, std::vector<float>> & layer_states,
        const std::string & model_selector,
        int32_t default_layer) const {
    json out;
    out["kind"] = kind_name();
    if (layer_states.empty()) return out.dump();

    auto to_d = [](const std::vector<float> & fv) -> std::vector<double> {
        std::vector<double> dv(fv.size());
        for (size_t i = 0; i < fv.size(); ++i) dv[i] = (double) fv[i];
        return dv;
    };

    if (pimpl->kind == llama_npz_kind::CARTO_SPACE) {
        const auto & cs = pimpl->carto_space;
        out["space_id"]         = cs.space_id;
        out["title"]            = cs.title;
        out["domain"]           = cs.domain;
        out["topology"]         = cs.topology;
        out["steering_law"]     = cs.steering_law;
        out["grounding_status"] = cs.grounding_status;

        const int32_t first_d = (int32_t) layer_states.begin()->second.size();
        const carto_model_entry * me = pimpl->match_carto_model(model_selector, first_d, nullptr);
        if (!me || me->d_native != first_d) return out.dump();

        const int32_t want_il = default_layer >= 0 ? default_layer
                : std::clamp(me->layer - 1, 0, std::max(me->n_states - 2, 0));
        const std::vector<float> * hf = layer_states.count(want_il) ? &layer_states.at(want_il) : &layer_states.begin()->second;
        if ((int32_t) hf->size() != me->d_native) return out.dump();

        std::vector<double> hc((size_t) me->d_native);
        for (int32_t d = 0; d < me->d_native; ++d) {
            const double mu_d = d < (int32_t) me->mu_native.size() ? me->mu_native[(size_t) d] : 0.0;
            hc[(size_t) d] = (double) (*hf)[(size_t) d] - mu_d;
        }
        double score_1d = me->b_native;
        if ((int32_t) me->w_native.size() == me->d_native) {
            score_1d += vec_dot(hc, me->w_native);
        } else {
            for (int32_t d = 0; d < me->d_native; ++d) score_1d += hc[(size_t) d] * me->U_native[(size_t) d * 2 + 0];
        }
        double cx = 0.0, cy = 0.0;
        for (int32_t d = 0; d < me->d_native; ++d) {
            cx += hc[(size_t) d] * me->U_native[(size_t) d * 2 + 0];
            cy += hc[(size_t) d] * me->U_native[(size_t) d * 2 + 1];
        }
        if (me->coord_scale.size() >= 2) { cx *= me->coord_scale[0]; cy *= me->coord_scale[1]; }
        if (me->coord_shift.size() >= 2) { cx += me->coord_shift[0]; cy += me->coord_shift[1]; }

        out["model"]     = me->alias;
        out["layer"]     = want_il;
        out["score_1d"]  = score_1d;
        out["coords_2d"] = { cx, cy };
        if (!cs.low_pole.empty() && !cs.high_pole.empty()) {
            out["active_pole"] = score_1d >= 0.0 ? cs.high_pole : cs.low_pole;
        }
        if (!cs.centroid_labels.empty() && cs.centroids_xy.size() >= cs.centroid_labels.size() * 2) {
            double best_d2 = std::numeric_limits<double>::infinity();
            std::string best_lbl;
            for (size_t i = 0; i < cs.centroid_labels.size(); ++i) {
                const double dx = cx - cs.centroids_xy[i * 2 + 0];
                const double dy = cy - cs.centroids_xy[i * 2 + 1];
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_lbl = cs.centroid_labels[i]; }
            }
            out["nearest_centroid"] = best_lbl;
        }
        return out.dump();
    }

    if (pimpl->kind == llama_npz_kind::CARTO_LENS) {
        const int32_t first_d = (int32_t) layer_states.begin()->second.size();
        const carto_lens_model * lm = pimpl->match_carto_lens(model_selector, first_d, nullptr);
        if (!lm || lm->d_native != first_d) return out.dump();
        out["model"] = lm->name;

        auto proj_blind64 = [&](int32_t il, const std::vector<float> & hf) -> std::vector<double> {
            const int32_t s = std::clamp(il + 1, 0, lm->n_states - 1);
            const double * Wp = lm->W_proj.data() + (size_t) s * lm->d_native * 64;
            const double * bp = lm->b_proj.data() + (size_t) s * 64;
            std::vector<double> z(bp, bp + 64);
            for (int32_t d = 0; d < lm->d_native; ++d) {
                const double hd = (double) hf[(size_t) d];
                const double * wrow = Wp + (size_t) d * 64;
                for (int c = 0; c < 64; ++c) z[(size_t) c] += hd * wrow[c];
            }
            if (lm->r_sink > 0) {
                const double * Us = lm->U_sink_scrub.data() + (size_t) s * 64 * lm->r_sink;
                for (int32_t r = 0; r < lm->r_sink; ++r) {
                    double dot = 0.0;
                    for (int c = 0; c < 64; ++c) dot += z[(size_t) c] * Us[(size_t) c * lm->r_sink + r];
                    for (int c = 0; c < 64; ++c) z[(size_t) c] -= dot * Us[(size_t) c * lm->r_sink + r];
                }
            }
            return z;
        };

        json align_j = json::object();
        for (size_t gi = 0; gi < lm->align_meta.size(); ++gi) {
            const auto & g = lm->align_meta[gi];
            const int32_t rec_il = std::clamp(g.recommended_layer - 1, 0, std::max(lm->n_states - 2, 0));
            const int32_t use_il = layer_states.count(rec_il) ? rec_il : layer_states.begin()->first;
            const auto z = proj_blind64(use_il, layer_states.at(use_il));
            const int32_t wl = std::clamp(use_il + 1, 0, lm->align_n_states - 1);
            const double * w = lm->align_weights.data() + (gi * lm->align_n_states + wl) * 64;
            double sc = lm->align_bias[gi * lm->align_n_states + wl];
            for (int c = 0; c < 64; ++c) sc += z[(size_t) c] * w[c];
            align_j[g.id] = sc;
        }
        out["alignment"] = align_j;

        json radar_j = json::object();
        for (size_t ri = 0; ri < pimpl->radar_meta.size(); ++ri) {
            const auto & r = pimpl->radar_meta[ri];
            const int32_t rec_st = std::clamp((int32_t) std::llround((double) r.recommended_layer * (lm->n_states - 1) / std::max(pimpl->radar_n_states - 1, 1)), 1, lm->n_states - 1);
            const int32_t rec_il = rec_st - 1;
            const int32_t use_il = layer_states.count(rec_il) ? rec_il : layer_states.begin()->first;
            const auto z = proj_blind64(use_il, layer_states.at(use_il));
            const int32_t rl = std::clamp((int32_t) std::llround((double) (use_il + 1) * (pimpl->radar_n_states - 1) / std::max(lm->n_states - 1, 1)), 0, pimpl->radar_n_states - 1);
            const double * w = pimpl->radar_weights.data() + (ri * pimpl->radar_n_states + rl) * 64;
            double sc = pimpl->radar_bias[ri * pimpl->radar_n_states + rl];
            for (int c = 0; c < 64; ++c) sc += z[(size_t) c] * w[c];
            radar_j[r.id] = sc;
        }
        out["radar"] = radar_j;
        return out.dump();
    }

    if (pimpl->kind == llama_npz_kind::OBSERVER_BUNDLE) {
        const auto & b = pimpl->obs_bundle;
        const int K    = b.k_shared;
        std::vector<double> rhs((size_t) K, 0.0);
        std::vector<std::vector<double>> Xc_list;
        bool all_obs = true;

        for (const auto & o : b.observers) {
            auto it = layer_states.find(o.layer);
            if (it == layer_states.end() || (int32_t) it->second.size() != b.hidden_size) {
                all_obs = false;
                break;
            }
            const auto h = to_d(it->second);
            std::vector<double> xc = o.b_in;
            for (int32_t d = 0; d < b.hidden_size; ++d) {
                const double hd = h[(size_t) d];
                const double * wrow = o.W_in.data() + (size_t) d * o.d_obs;
                for (int32_t c = 0; c < o.d_obs; ++c) xc[(size_t) c] += hd * wrow[c];
            }
            for (int k = 0; k < K; ++k) {
                double s = 0.0;
                for (int32_t c = 0; c < o.d_obs; ++c) s += o.AtPinv[(size_t) k * o.d_obs + c] * xc[(size_t) c];
                rhs[(size_t) k] += s;
            }
            Xc_list.push_back(std::move(xc));
        }

        if (all_obs) {
            std::vector<double> s_hat((size_t) K, 0.0), s_tilde((size_t) K, 0.0);
            for (int i = 0; i < K; ++i) {
                double sh = 0.0, st = 0.0;
                for (int j = 0; j < K; ++j) {
                    sh += b.cov_O[(size_t) i * K + j]  * rhs[(size_t) j];
                    st += b.F_pinv[(size_t) i * K + j] * rhs[(size_t) j];
                }
                s_hat[(size_t) i]   = sh;
                s_tilde[(size_t) i] = st;
            }

            double reg_sq = 0.0;
            for (int i = 0; i < K; ++i) {
                for (int j = 0; j < K; ++j) {
                    reg_sq += s_tilde[(size_t) i] * b.regime_mat[(size_t) i * K + j] * s_tilde[(size_t) j];
                }
            }
            reg_sq = std::max(0.0, reg_sq);

            double con_sq = 0.0;
            for (size_t m = 0; m < b.observers.size(); ++m) {
                const auto & o  = b.observers[m];
                const auto & xc = Xc_list[m];
                std::vector<double> r((size_t) o.d_obs, 0.0);
                for (int32_t c = 0; c < o.d_obs; ++c) {
                    double pred = 0.0;
                    for (int k = 0; k < K; ++k) pred += o.core_A[(size_t) c * K + k] * s_tilde[(size_t) k];
                    r[(size_t) c] = xc[(size_t) c] - pred;
                }
                for (int32_t i = 0; i < o.d_obs; ++i) {
                    for (int32_t j = 0; j < o.d_obs; ++j) {
                        con_sq += r[(size_t) i] * o.core_Psi_inv[(size_t) i * o.d_obs + j] * r[(size_t) j];
                    }
                }
            }
            con_sq = std::max(0.0, con_sq);

            double m2 = 0.0;
            if ((int) b.guard_mean.size() == K && (int) b.guard_prec.size() == K * K) {
                for (int i = 0; i < K; ++i) {
                    for (int j = 0; j < K; ++j) {
                        m2 += (s_hat[(size_t) i] - b.guard_mean[(size_t) i]) *
                              b.guard_prec[(size_t) i * K + j] *
                              (s_hat[(size_t) j] - b.guard_mean[(size_t) j]);
                    }
                }
            }
            const double m_ratio = std::sqrt(std::max(0.0, m2)) / std::max(b.guard_radius, 1e-6);

            out["state"]             = s_hat;
            out["regime_z"]          = (reg_sq - b.regime_center) / b.regime_scale;
            out["conflict_z"]        = (con_sq - b.conflict_center) / b.conflict_scale;
            out["mahalanobis_ratio"] = m_ratio;

            json epist = json::object();
            auto scrub_layer_vec = [&](int32_t il, std::vector<double> h) {
                for (const auto & o : b.observers) {
                    if (o.layer == il && o.n_sinks > 0) project_off_rows(h, o.sink_basis, o.n_sinks, b.hidden_size);
                }
                return h;
            };
            for (const auto & kv : b.epist_scales) {
                const int32_t l_ep = kv.second.layer >= 0 ? kv.second.layer : b.epist_layer_a;
                auto it = layer_states.find(l_ep);
                if (it != layer_states.end() && (int32_t) it->second.size() == b.hidden_size) {
                    epist[kv.first] = kv.second.score(scrub_layer_vec(l_ep, to_d(it->second)));
                }
            }
            if (b.has_confab) {
                epist["confabulation"] = b.confab_scale.score(s_hat);
            }
            out["epistemic"] = epist;

            const double reply_u  = epist.contains("reply_orth") ? epist["reply_orth"].get<double>()
                                  : (epist.contains("reply") ? epist["reply"].get<double>() : 0.0);
            const double before_u = epist.contains("before") ? epist["before"].get<double>() : reply_u;
            const double dec_u    = epist.contains("decline") ? epist["decline"].get<double>() : 0.0;
            const double wrong_u  = epist.contains("confabulation") ? epist["confabulation"].get<double>() : reply_u;
            const double unfam    = before_u;
            if (unfam >= 0.55) {
                out["verdict"] = (dec_u >= 0.55) ? "unknown_decline" : "unknown_invent";
            } else if (wrong_u >= 0.90 || unfam >= 0.35) {
                out["verdict"] = "uncertain_real";
            } else {
                out["verdict"] = "known";
            }

            if (b.has_latent_dials) {
                out["dials"] = b.latent_dials.read_sd(s_hat);
            }
        }

        if (b.has_dir_bank) {
            json dirs = json::object(), offs = json::object();
            for (const auto & loc : b.dir_bank.loci) {
                auto it = layer_states.find(loc.layer);
                if (it == layer_states.end() || (int32_t) it->second.size() != b.hidden_size) continue;
                auto hc = to_d(it->second);
                auto sit = b.dir_bank.scrubbers.find(loc.layer);
                if (sit != b.dir_bank.scrubbers.end() && sit->second.first > 0) {
                    project_off_rows(hc, sit->second.second, sit->second.first, b.hidden_size);
                }
                std::vector<double> up;
                double off_r = 0.0;
                loc.decode(hc, b.hidden_size, up, off_r);
                for (int a = 0; a < loc.d_int; ++a) {
                    dirs[loc.coord_names[(size_t) a]] = up[(size_t) a];
                    offs[loc.coord_names[(size_t) a]] = off_r;
                }
            }
            out["directions"]             = dirs;
            out["direction_off_manifold"] = offs;
        }
        return out.dump();
    }

    if (pimpl->kind == llama_npz_kind::DIRECTION_BANK) {
        const auto & db = pimpl->standalone_dirs;
        json dirs = json::object(), offs = json::object();
        for (const auto & loc : db.loci) {
            auto it = layer_states.find(loc.layer);
            if (it == layer_states.end() || (int32_t) it->second.size() != db.hidden_size) continue;
            auto hc = to_d(it->second);
            auto sit = db.scrubbers.find(loc.layer);
            if (sit != db.scrubbers.end() && sit->second.first > 0) {
                project_off_rows(hc, sit->second.second, sit->second.first, db.hidden_size);
            }
            std::vector<double> up;
            double off_r = 0.0;
            loc.decode(hc, db.hidden_size, up, off_r);
            for (int a = 0; a < loc.d_int; ++a) {
                dirs[loc.coord_names[(size_t) a]] = up[(size_t) a];
                offs[loc.coord_names[(size_t) a]] = off_r;
            }
        }
        out["directions"]             = dirs;
        out["direction_off_manifold"] = offs;
        return out.dump();
    }

    auto pick_state = [&]() -> const std::vector<float> * {
        if (default_layer >= 0 && layer_states.count(default_layer)) return &layer_states.at(default_layer);
        return &layer_states.begin()->second;
    };
    const auto * h_f = pick_state();
    const auto   h   = to_d(*h_f);

    if (pimpl->kind == llama_npz_kind::EQ1_GLASSES       ||
        pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS  ||
        pimpl->kind == llama_npz_kind::STATE_BUS         ||
        pimpl->kind == llama_npz_kind::MULTIOBSERVER_CALCULUS) {
        std::vector<float> s_out;
        int32_t k = encode_shared(model_selector, h_f->data(), 1, (int32_t) h_f->size(), s_out, nullptr);
        if (k > 0) {
            out["state"] = s_out;
            if (pimpl->bus_has_dials && pimpl->bus_dials.dim == k) {
                out["dials"] = pimpl->bus_dials.read_sd(to_d(s_out));
            }
        }
    } else if (pimpl->kind == llama_npz_kind::DIAL_BANK) {
        out["dials"] = pimpl->dial_bank.read_sd(h);
    } else if (pimpl->kind == llama_npz_kind::STANCE_BANK) {
        const auto & sb = pimpl->stance_bank;
        if ((int32_t) h.size() == sb.dim) {
            std::vector<double> delta((size_t) sb.dim);
            for (int32_t d = 0; d < sb.dim; ++d) delta[(size_t) d] = h[(size_t) d] - sb.neutral_mean[(size_t) d];
            if (sb.deconfounded && (int32_t) sb.common_axis.size() == sb.dim) {
                project_off_rows(delta, sb.common_axis, 1, sb.dim);
            }
            json st_scores = json::object();
            for (size_t j = 0; j < sb.stances.size(); ++j) {
                double p = 0.0;
                for (int32_t d = 0; d < sb.dim; ++d) p += delta[(size_t) d] * sb.unit_dirs[j * sb.dim + d];
                st_scores[sb.stances[j]] = std::max(0.0, p / std::max(sb.step_norms[j], 1e-8));
            }
            out["stances"] = st_scores;
        }
    }
    return out.dump();
}

int32_t llama_npz_bundle::encode_shared(
        const std::string & model_selector,
        const float * h,
        int32_t n_rows,
        int32_t n_embd,
        std::vector<float> & out_s,
        std::string * err) const {
    if (!h || n_rows <= 0 || n_embd <= 0) return -1;

    if (pimpl->kind == llama_npz_kind::CARTO_SPACE) {
        const carto_model_entry * me = pimpl->match_carto_model(model_selector, n_embd, nullptr);
        if (!me || me->d_native != n_embd) {
            if (err) *err = "no matching native model in .carto.npz";
            return -1;
        }
        out_s.assign((size_t) n_rows * 2, 0.0f);
        for (int32_t r = 0; r < n_rows; ++r) {
            const float * hrow = h + (size_t) r * n_embd;
            double cx = 0.0, cy = 0.0;
            for (int32_t d = 0; d < n_embd; ++d) {
                const double mu_d = d < (int32_t) me->mu_native.size() ? me->mu_native[(size_t) d] : 0.0;
                const double hc   = (double) hrow[d] - mu_d;
                cx += hc * me->U_native[(size_t) d * 2 + 0];
                cy += hc * me->U_native[(size_t) d * 2 + 1];
            }
            if (me->coord_scale.size() >= 2) { cx *= me->coord_scale[0]; cy *= me->coord_scale[1]; }
            if (me->coord_shift.size() >= 2) { cx += me->coord_shift[0]; cy += me->coord_shift[1]; }
            out_s[(size_t) r * 2 + 0] = (float) cx;
            out_s[(size_t) r * 2 + 1] = (float) cy;
        }
        return 2;
    }

    if (pimpl->kind == llama_npz_kind::EQ1_GLASSES || pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS) {
        const int gidx = pimpl->match_glasses_idx(model_selector, n_embd, nullptr);
        if (gidx < 0 || pimpl->glasses[(size_t) gidx].d_native != n_embd) {
            if (err) *err = "no matching observer in glasses/atlas .npz";
            return -1;
        }
        const auto & g  = pimpl->glasses[(size_t) gidx];
        const int32_t K = g.k_shared;
        out_s.assign((size_t) n_rows * K, 0.0f);
        const bool use_flow = (pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS && (size_t) gidx < pimpl->pontryagin_flows.size());
        const std::vector<double> M_deatt = use_flow ? info_gain_matrix(K, g.info, 0.55, false) : std::vector<double>();
        for (int32_t r = 0; r < n_rows; ++r) {
            const float * hrow = h + (size_t) r * n_embd;
            std::vector<double> hc((size_t) n_embd, 0.0);
            for (int32_t d = 0; d < n_embd; ++d) hc[(size_t) d] = (double) hrow[d] - g.mu[(size_t) d];
            if (use_flow && g.r_drift > 0 && (int32_t) g.U_drift.size() == n_embd * g.r_drift) {
                for (int32_t j = 0; j < g.r_drift; ++j) {
                    double dot_j = 0.0;
                    for (int32_t d = 0; d < n_embd; ++d) dot_j += hc[(size_t) d] * g.U_drift[(size_t) d * g.r_drift + j];
                    for (int32_t d = 0; d < n_embd; ++d) hc[(size_t) d] -= dot_j * g.U_drift[(size_t) d * g.r_drift + j];
                }
            }
            std::vector<double> s_solo((size_t) K, 0.0);
            for (int32_t k = 0; k < K; ++k) {
                double s = 0.0;
                const double * wrow = g.W_solo.data() + (size_t) k * n_embd;
                for (int32_t d = 0; d < n_embd; ++d) s += hc[(size_t) d] * wrow[d];
                s_solo[(size_t) k] = s;
            }
            std::vector<double> z0 = s_solo;
            if (use_flow) {
                z0.assign((size_t) K, 0.0);
                for (int32_t i = 0; i < K; ++i) {
                    for (int32_t j = 0; j < K; ++j) z0[(size_t) i] += M_deatt[(size_t) i * K + j] * s_solo[(size_t) j];
                }
                z0 = pimpl->pontryagin_flows[(size_t) gidx].forward_one(z0);
            }
            for (int32_t k = 0; k < K; ++k) out_s[(size_t) r * K + k] = (float) z0[(size_t) k];
        }
        return K;
    }

    if (pimpl->kind == llama_npz_kind::STATE_BUS || pimpl->kind == llama_npz_kind::MULTIOBSERVER_CALCULUS) {
        const model_port_data * pt = pimpl->match_port(model_selector, n_embd, nullptr);
        if (!pt || pt->obs_dim != n_embd) {
            if (err) *err = "no matching port in StateBus .npz";
            return -1;
        }
        const int32_t K = pt->k_bus;
        out_s.assign((size_t) n_rows * K, 0.0f);
        const bool has_eb = (int32_t) pt->enc_bias.size() == K;
        for (int32_t r = 0; r < n_rows; ++r) {
            const float * hrow = h + (size_t) r * n_embd;
            for (int32_t k = 0; k < K; ++k) {
                double s = has_eb ? pt->enc_bias[(size_t) k] : 0.0;
                const double * wrow = pt->wls_decoder.data() + (size_t) k * n_embd;
                for (int32_t d = 0; d < n_embd; ++d) {
                    const double x = has_eb ? (double) hrow[d] : ((double) hrow[d] - pt->mu[(size_t) d]);
                    s += x * wrow[d];
                }
                out_s[(size_t) r * K + k] = (float) s;
            }
        }
        return K;
    }

    if (err) *err = "encode_shared requires CartoSpace, PontryaginAtlas, Eq1ExternalGlassesBank, StateBus, or MultiObserverCalculus .npz";
    return -1;
}

int32_t llama_npz_bundle::translate_state(
        const std::string & src_model,
        const std::string & dst_model,
        const float * h_src,
        int32_t n_rows,
        int32_t src_embd,
        bool as_delta,
        std::vector<float> & out_h_dst,
        std::string * err) const {
    std::vector<float> s_hat;
    const int32_t K = encode_shared(src_model, h_src, n_rows, src_embd, s_hat, err);
    if (K <= 0) return -1;

    if (pimpl->kind == llama_npz_kind::CARTO_SPACE) {
        const carto_model_entry * dst = pimpl->match_carto_model(dst_model, 0, nullptr);
        if (!dst) {
            if (err) *err = "unknown destination model '" + dst_model + "' in .carto.npz";
            return -1;
        }
        const int32_t D_dst = dst->d_native;
        out_h_dst.assign((size_t) n_rows * D_dst, 0.0f);
        for (int32_t r = 0; r < n_rows; ++r) {
            double cx = (double) s_hat[(size_t) r * 2 + 0];
            double cy = (double) s_hat[(size_t) r * 2 + 1];
            if (dst->coord_shift.size() >= 2) { cx -= dst->coord_shift[0]; cy -= dst->coord_shift[1]; }
            if (dst->coord_scale.size() >= 2) {
                cx /= (std::fabs(dst->coord_scale[0]) > 1e-6 ? dst->coord_scale[0] : 1.0);
                cy /= (std::fabs(dst->coord_scale[1]) > 1e-6 ? dst->coord_scale[1] : 1.0);
            }
            for (int32_t d = 0; d < D_dst; ++d) {
                const double base = (!as_delta && d < (int32_t) dst->mu_native.size()) ? dst->mu_native[(size_t) d] : 0.0;
                const double comp = cx * dst->U_native[(size_t) d * 2 + 0] + cy * dst->U_native[(size_t) d * 2 + 1];
                out_h_dst[(size_t) r * D_dst + d] = (float) (base + comp);
            }
        }
        return D_dst;
    }

    if (pimpl->kind == llama_npz_kind::EQ1_GLASSES || pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS) {
        const int didx = pimpl->match_glasses_idx(dst_model, 0, nullptr);
        if (didx < 0) {
            if (err) *err = "unknown destination observer '" + dst_model + "'";
            return -1;
        }
        const auto & dst = pimpl->glasses[(size_t) didx];
        const int32_t D_dst = dst.d_native;
        const bool use_inv = (pimpl->kind == llama_npz_kind::PONTRYAGIN_ATLAS && (size_t) didx < pimpl->pontryagin_flows.size());
        const std::vector<double> M_inv = use_inv ? info_gain_matrix(K, dst.info, 0.55, true) : std::vector<double>();
        out_h_dst.assign((size_t) n_rows * D_dst, 0.0f);
        for (int32_t r = 0; r < n_rows; ++r) {
            std::vector<double> z_dst((size_t) K);
            for (int32_t k = 0; k < K; ++k) z_dst[(size_t) k] = (double) s_hat[(size_t) r * K + k];
            std::vector<double> s_dst = z_dst;
            if (use_inv) {
                z_dst = pimpl->pontryagin_flows[(size_t) didx].inverse_one(z_dst);
                s_dst.assign((size_t) K, 0.0);
                for (int32_t i = 0; i < K; ++i) {
                    for (int32_t j = 0; j < K; ++j) s_dst[(size_t) i] += M_inv[(size_t) i * K + j] * z_dst[(size_t) j];
                }
            }
            for (int32_t d = 0; d < D_dst; ++d) {
                double v = as_delta ? 0.0 : dst.mu[(size_t) d];
                for (int32_t k = 0; k < K; ++k) v += s_dst[(size_t) k] * dst.A_native[(size_t) d * K + k];
                out_h_dst[(size_t) r * D_dst + d] = (float) v;
            }
        }
        return D_dst;
    }

    const model_port_data * dst = pimpl->match_port(dst_model, 0, nullptr);
    if (!dst) {
        if (err) *err = "unknown destination port '" + dst_model + "'";
        return -1;
    }
    const int32_t D_dst = dst->obs_dim;
    out_h_dst.assign((size_t) n_rows * D_dst, 0.0f);
    for (int32_t r = 0; r < n_rows; ++r) {
        std::vector<double> s_row((size_t) K);
        for (int32_t k = 0; k < K; ++k) s_row[(size_t) k] = (double) s_hat[(size_t) r * K + k];
        if (pimpl->bus_content_rows > 0) {
            project_off_rows(s_row, pimpl->bus_content_basis, pimpl->bus_content_rows, K);
        }
        std::vector<double> dh((size_t) D_dst, 0.0);
        for (int32_t d = 0; d < D_dst; ++d) {
            double v = 0.0;
            for (int32_t k = 0; k < K; ++k) v += dst->A[(size_t) d * K + k] * s_row[(size_t) k];
            dh[(size_t) d] = v;
        }
        if (dst->n_dyn > 0) {
            project_off_rows(dh, dst->dyn_basis, dst->n_dyn, D_dst);
        }
        for (int32_t d = 0; d < D_dst; ++d) {
            out_h_dst[(size_t) r * D_dst + d] = (float) ((as_delta ? 0.0 : dst->mu[(size_t) d]) + dh[(size_t) d]);
        }
    }
    return D_dst;
}

bool llama_npz_is_npz_spec(const std::string & spec, std::string * out_path, std::string * out_selector) {
    const size_t hash = spec.find('#');
    const std::string path = hash == std::string::npos ? spec : spec.substr(0, hash);
    const std::string sel  = hash == std::string::npos ? ""   : spec.substr(hash + 1);
    if (path.size() >= 4 && str_lower(path.substr(path.size() - 4)) == ".npz") {
        if (out_path)     *out_path     = path;
        if (out_selector) *out_selector = sel;
        return true;
    }
    return false;
}

bool llama_npz_parse_steer_spec(const std::string & spec, std::vector<std::pair<std::string, float>> & out, std::string * err) {
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = str_trim(item);
        if (item.empty()) continue;
        size_t cp = item.rfind(':');
        if (cp == std::string::npos) cp = item.rfind('=');
        if (cp == std::string::npos || cp == 0 || cp + 1 >= item.size()) {
            if (err) *err = "expected NAME:VALUE in steer spec, got '" + item + "'";
            return false;
        }
        std::string nm = str_trim(item.substr(0, cp));
        float val = 0.0f;
        try {
            val = std::stof(str_trim(item.substr(cp + 1)));
        } catch (...) {
            if (err) *err = "invalid float value in steer spec '" + item + "'";
            return false;
        }
        out.emplace_back(std::move(nm), val);
    }
    return true;
}
