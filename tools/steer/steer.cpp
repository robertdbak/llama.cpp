// libsteer: a flat C API over llama.cpp for steering & cartography of GGUF models from another language.
//
// Preserves 100% ABI compatibility with `observer-llm` while adding full `llm-cartography` capabilities:
//   - L0 .. L_{n_layer} (`embd`, `l_out-0..n_layer-2`, `result_norm`) state capture (`steer_capture_carto`),
//   - Rational SO(2) / multi-plane SO(r) Stiefel Cayley steering (`steer_cayley`),
//   - Geodesic SO(3) \subset SO(D) 2D subspace transplant (`steer_transplant`),
//   - Float32 embedding-injection decode (`steer_decode_embd`) + hybrid recurrent mark/rewind for GPU JVP,
//   - Fast UTF-8 byte-offset tokenization (`steer_tokenize_with_offsets`),
//   - Dense FFN activation capture + Geva et al. (2022) vocabulary readout (`steer_capture_ffn`, `steer_neuron_vocab_logits`).

#include "llama.h"
#include "../../src/llama-ext.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "npz-adapter.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static const size_t MARKS_MAX   = 48; // marks kept at most (see steer_mark)
static const size_t MARKS_DENSE = 16; // of those, the newest that are never thinned

static thread_local std::string g_steer_npz_err;

struct steer_npz {
    std::unique_ptr<llama_npz_bundle> bundle;
    std::string summary_cache;
    std::string read_cache;
};

struct steer {
    llama_model       * model = nullptr;
    llama_context     * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;

    int n_embd  = 0;
    int n_layer = 0;
    int n_vocab = 0;
    int n_past  = 0;                        // tokens in the cache

    std::vector<float> logits;              // of the last decode: n_out x n_vocab
    int n_out = 0;

    bool capture = false;
    std::vector<uint8_t> capture_mask;      // empty = all layers when capture==true; else per-layer 0/1 mask
    int  n_new   = 0;                       // tokens of the decode in progress
    std::vector<std::vector<float>> states; // per layer: n_new x n_embd, of the last decode
    std::vector<int> state_tokens;          // per layer: how many tokens were captured

    // Cartography L0 .. L_{n_layer} (`n_layer + 1` states: 0=embd, 1..n_layer-1=l_out, n_layer=result_norm)
    bool capture_carto = false;
    std::vector<uint8_t> carto_mask;
    std::vector<std::vector<float>> carto_states;
    std::vector<int> carto_tokens;

    // Dense FFN pre-down activation capture (`[n_tokens, n_ff]`)
    bool capture_ffn = false;
    std::vector<uint8_t> ffn_mask;
    std::vector<uint8_t> layer_has_ffn_gate;
    std::vector<std::vector<float>> ffn_states;
    std::vector<int> ffn_tokens;
    std::vector<int> ffn_dims;

    int watch = -1;                         // the layer whose readings (before its tunnel acts) are kept
    std::vector<float> readings;            // of the last decode: one per token

    int watch_sub = -1;                     // the layer whose subspace_z projection [r, n_tokens] is kept
    int sub_r     = 0;                      // active subspace rank r of the last decode
    std::vector<float> sub_readings;        // n_tokens x sub_r row-major

    std::string last_read_json;

    std::vector<std::pair<int, std::vector<uint8_t>>> marks; // (tokens in the cache, the state then), oldest first
};

static bool match_prefix_layer(const char * tname, const char * pfx, int & out_il) {
    const size_t n = strlen(pfx);
    if (strncmp(tname, pfx, n) != 0) return false;
    const char * s = tname + n;
    if (*s < '0' || *s > '9') return false;
    char * endp = nullptr;
    const long v = strtol(s, &endp, 10);
    if (!endp || *endp != '\0') return false;
    out_il = (int) v;
    return true;
}

static bool steer_cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto * h = (steer *) user_data;

    if (h->watch >= 0 && strncmp(t->name, "tunnel_r-", 9) == 0 && atoi(t->name + 9) == h->watch) {
        const size_t n = (size_t) ggml_nelements(t);
        if (!ask && t->type == GGML_TYPE_F32 && h->readings.size() + n <= (size_t) h->n_new) {
            const size_t at = h->readings.size();
            h->readings.resize(at + n);
            ggml_backend_tensor_get(t, h->readings.data() + at, 0, ggml_nbytes(t));
        }
        return true;
    }

    if (h->watch_sub >= 0 && strncmp(t->name, "subspace_z-", 11) == 0 && atoi(t->name + 11) == h->watch_sub) {
        if (!ask && t->type == GGML_TYPE_F32 && t->ne[0] > 0) {
            const int r_cur = (int) t->ne[0];
            const int n_tok = (int) t->ne[1];
            if (h->sub_readings.empty()) {
                h->sub_r = r_cur;
            }
            if (r_cur == h->sub_r && (int) (h->sub_readings.size() / (size_t) r_cur) + n_tok <= h->n_new) {
                const size_t at = h->sub_readings.size();
                h->sub_readings.resize(at + (size_t) r_cur * n_tok);
                ggml_backend_tensor_get(t, h->sub_readings.data() + at, 0, ggml_nbytes(t));
            }
        }
        return true;
    }

    // Cartography L0 ("embd" / "model.input_embed") and L_{n_layer} ("result_norm")
    if (h->capture_carto) {
        int carto_idx = -1;
        if (strcmp(t->name, "embd") == 0 || strcmp(t->name, "model.input_embed") == 0 || strcmp(t->name, "inp_embd") == 0) {
            carto_idx = 0;
        } else if (strcmp(t->name, "result_norm") == 0) {
            carto_idx = h->n_layer;
        }
        if (carto_idx >= 0 && (h->carto_mask.empty() || h->carto_mask[(size_t) carto_idx])) {
            if (ask) return true;
            if (t->type == GGML_TYPE_F32 && t->ne[0] == h->n_embd &&
                h->carto_tokens[(size_t) carto_idx] + (int) t->ne[1] <= h->n_new) {
                const size_t at = (size_t) h->carto_tokens[(size_t) carto_idx] * (size_t) h->n_embd;
                h->carto_states[(size_t) carto_idx].resize(at + (size_t) t->ne[1] * (size_t) h->n_embd);
                ggml_backend_tensor_get(t, h->carto_states[(size_t) carto_idx].data() + at, 0, ggml_nbytes(t));
                h->carto_tokens[(size_t) carto_idx] += (int) t->ne[1];
            }
            return true;
        }
    }

    // Dense FFN pre-down activation capture
    if (h->capture_ffn) {
        int il_g = -1;
        if (match_prefix_layer(t->name, "ffn_gate-", il_g) && il_g >= 0 && il_g < h->n_layer) {
            h->layer_has_ffn_gate[(size_t) il_g] = 1;
            return ask ? false : true;
        }
        int il_f = -1;
        bool is_gated_act =
            match_prefix_layer(t->name, "ffn_swiglu-", il_f) ||
            match_prefix_layer(t->name, "ffn_swiglu_limited-", il_f) ||
            match_prefix_layer(t->name, "ffn_swiglu_oai-", il_f) ||
            match_prefix_layer(t->name, "ffn_geglu-", il_f) ||
            match_prefix_layer(t->name, "ffn_geglu_erf-", il_f) ||
            match_prefix_layer(t->name, "ffn_reglu-", il_f) ||
            match_prefix_layer(t->name, "ffn_gate_par-", il_f);
        bool is_ungated_act = false;
        if (!is_gated_act) {
            is_ungated_act =
                match_prefix_layer(t->name, "ffn_silu-", il_f) ||
                match_prefix_layer(t->name, "ffn_gelu-", il_f) ||
                match_prefix_layer(t->name, "ffn_gelu_erf-", il_f) ||
                match_prefix_layer(t->name, "ffn_relu-", il_f) ||
                match_prefix_layer(t->name, "ffn_sqr(relu)-", il_f) ||
                match_prefix_layer(t->name, "ffn_act-", il_f);
        }
        if ((is_gated_act || is_ungated_act) && il_f >= 0 && il_f < h->n_layer) {
            const bool want_layer = h->ffn_mask.empty() || h->ffn_mask[(size_t) il_f] != 0;
            const bool valid_kind = is_gated_act || !h->layer_has_ffn_gate[(size_t) il_f];
            const int  expect_ff  = llama_model_n_ff(h->model, il_f);
            if (want_layer && valid_kind && expect_ff > 0 && t->ne[0] == expect_ff && t->ne[2] == 1) {
                if (ask) return true;
                if (t->type == GGML_TYPE_F32 && h->ffn_tokens[(size_t) il_f] + (int) t->ne[1] <= h->n_new) {
                    const size_t at = (size_t) h->ffn_tokens[(size_t) il_f] * (size_t) expect_ff;
                    h->ffn_states[(size_t) il_f].resize(at + (size_t) t->ne[1] * (size_t) expect_ff);
                    ggml_backend_tensor_get(t, h->ffn_states[(size_t) il_f].data() + at, 0, ggml_nbytes(t));
                    h->ffn_tokens[(size_t) il_f] += (int) t->ne[1];
                    h->ffn_dims[(size_t) il_f]    = expect_ff;
                }
                return true;
            }
        }
    }

    int il = -1;
    if (!match_prefix_layer(t->name, "l_out-", il) || il < 0 || il >= h->n_layer) {
        return ask ? false : true;
    }

    const bool want_std   = h->capture && (h->capture_mask.empty() || h->capture_mask[(size_t) il]);
    const int  carto_st   = il + 1;
    const bool want_carto = h->capture_carto && carto_st < h->n_layer &&
                            (h->carto_mask.empty() || h->carto_mask[(size_t) carto_st]);
    if (!want_std && !want_carto) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || t->ne[0] != h->n_embd) {
        return true;
    }

    if (want_std && h->state_tokens[il] + (int) t->ne[1] <= h->n_new) {
        const size_t at = (size_t) h->state_tokens[il] * (size_t) h->n_embd;
        h->states[il].resize(at + (size_t) t->ne[1] * (size_t) h->n_embd);
        ggml_backend_tensor_get(t, h->states[il].data() + at, 0, ggml_nbytes(t));
        h->state_tokens[il] += (int) t->ne[1];
    }

    if (want_carto && h->carto_tokens[(size_t) carto_st] + (int) t->ne[1] <= h->n_new) {
        const size_t at = (size_t) h->carto_tokens[(size_t) carto_st] * (size_t) h->n_embd;
        if (want_std && h->state_tokens[il] == h->carto_tokens[(size_t) carto_st] + (int) t->ne[1]) {
            // Reuse host buffer already copied from GPU above!
            h->carto_states[(size_t) carto_st].resize(at + (size_t) t->ne[1] * (size_t) h->n_embd);
            memcpy(h->carto_states[(size_t) carto_st].data() + at,
                   h->states[il].data() + at,
                   (size_t) t->ne[1] * (size_t) h->n_embd * sizeof(float));
        } else {
            h->carto_states[(size_t) carto_st].resize(at + (size_t) t->ne[1] * (size_t) h->n_embd);
            ggml_backend_tensor_get(t, h->carto_states[(size_t) carto_st].data() + at, 0, ggml_nbytes(t));
        }
        h->carto_tokens[(size_t) carto_st] += (int) t->ne[1];
    }
    return true;
}

static void steer_reset_decode_buffers(steer * h, int n_new) {
    h->n_new = n_new;
    h->readings.clear();
    h->sub_readings.clear();
    h->sub_r = 0;
    std::fill(h->state_tokens.begin(), h->state_tokens.end(), 0);
    std::fill(h->carto_tokens.begin(), h->carto_tokens.end(), 0);
    std::fill(h->ffn_tokens.begin(), h->ffn_tokens.end(), 0);
}

extern "C" {

steer * steer_open(const char * path, int n_ctx, int n_gpu_layers) {
    static bool init = false;
    if (!init) {
        llama_backend_init();
        init = true;
    }
    auto * h = new steer();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    h->model = llama_model_load_from_file(path, mp);
    if (!h->model) {
        delete h;
        return nullptr;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = n_ctx;
    cp.n_batch           = n_ctx;
    cp.cb_eval           = steer_cb_eval;
    cp.cb_eval_user_data = h;
    h->ctx = llama_init_from_model(h->model, cp);
    if (!h->ctx) {
        llama_model_free(h->model);
        delete h;
        return nullptr;
    }

    h->vocab   = llama_model_get_vocab(h->model);
    h->n_embd  = llama_model_n_embd(h->model);
    h->n_layer = llama_model_n_layer(h->model);
    h->n_vocab = llama_vocab_n_tokens(h->vocab);

    h->states.resize((size_t) h->n_layer);
    h->state_tokens.assign((size_t) h->n_layer, 0);

    h->carto_states.resize((size_t) (h->n_layer + 1));
    h->carto_tokens.assign((size_t) (h->n_layer + 1), 0);

    h->ffn_states.resize((size_t) h->n_layer);
    h->ffn_tokens.assign((size_t) h->n_layer, 0);
    h->ffn_dims.assign((size_t) h->n_layer, 0);
    h->layer_has_ffn_gate.assign((size_t) h->n_layer, 0);
    return h;
}

void steer_close(steer * h) {
    if (!h) {
        return;
    }
    llama_free(h->ctx);
    llama_model_free(h->model);
    delete h;
}

int steer_n_embd (const steer * h) { return h ? h->n_embd  : 0; }
int steer_n_layer(const steer * h) { return h ? h->n_layer : 0; }
int steer_n_vocab(const steer * h) { return h ? h->n_vocab : 0; }
int steer_n_past (const steer * h) { return h ? h->n_past  : 0; }
int steer_n_ctx  (const steer * h) { return h ? (int) llama_n_ctx(h->ctx) : 0; }
int steer_n_ff   (const steer * h, int il) { return h ? llama_model_n_ff(h->model, il) : 0; }

int steer_is_recurrent_or_hybrid(const steer * h) {
    if (!h || !h->model) return 0;
    return (llama_model_is_recurrent(h->model) || llama_model_is_hybrid(h->model)) ? 1 : 0;
}

const char * steer_layer_type(const steer * h, int il) {
    if (!h || !h->model) return "unknown";
    return llama_model_layer_operator_type(h->model, il);
}

int steer_model_desc(const steer * h, char * buf, int len) {
    if (!h || !h->model || !buf || len <= 0) return -1;
    return llama_model_desc(h->model, buf, (size_t) len);
}

int steer_model_meta(const steer * h, const char * key, char * buf, int len) {
    if (!h || !h->model || !key || !buf || len <= 0) return -1;
    return llama_model_meta_val_str(h->model, key, buf, (size_t) len);
}

// text -> tokens. Returns the number of tokens (negative: -needed, when `max` is too small).
int steer_tokenize(const steer * h, const char * text, int * out, int max, int add_special, int parse_special) {
    return llama_tokenize(h->vocab, text, (int32_t) strlen(text), out, max, add_special != 0, parse_special != 0);
}

// text -> tokens + UTF-8 byte offsets `[b0, b1)` in `text` for each token.
int steer_tokenize_with_offsets(
        const steer * h,
        const char * text,
        int * out_tokens,
        int * out_byte_starts,
        int * out_byte_ends,
        int max,
        int add_special,
        int parse_special) {
    if (!h || !text) return -1;
    const int32_t text_len = (int32_t) strlen(text);
    const int n = llama_tokenize(h->vocab, text, text_len, out_tokens, max, add_special != 0, parse_special != 0);
    if (n <= 0 || !out_tokens || !out_byte_starts || !out_byte_ends) {
        return n;
    }

    int32_t cursor = 0;
    std::vector<char> pbuf(256);
    for (int i = 0; i < n; ++i) {
        int plen = llama_token_to_piece(h->vocab, out_tokens[i], pbuf.data(), (int32_t) pbuf.size(), 0, false);
        if (plen < 0) {
            pbuf.resize((size_t) (-plen) + 8);
            plen = llama_token_to_piece(h->vocab, out_tokens[i], pbuf.data(), (int32_t) pbuf.size(), 0, false);
        }
        if (plen <= 0) {
            out_byte_starts[i] = cursor;
            out_byte_ends[i]   = cursor;
            continue;
        }
        // Exact match at cursor (common fast path for 99.9% of BPE / SentencePiece tokens)
        if (cursor + plen <= text_len && memcmp(text + cursor, pbuf.data(), (size_t) plen) == 0) {
            out_byte_starts[i] = cursor;
            cursor += plen;
            out_byte_ends[i]   = cursor;
            continue;
        }
        // SentencePiece leading space at start of string (`" Hello"` when text starts with `"Hello"`)
        if (cursor == 0 && pbuf[0] == ' ' && plen > 1 &&
            cursor + (plen - 1) <= text_len && memcmp(text, pbuf.data() + 1, (size_t) (plen - 1)) == 0) {
            out_byte_starts[i] = 0;
            cursor = plen - 1;
            out_byte_ends[i]   = cursor;
            continue;
        }
        // Bounded lookahead search in case of normalized whitespace or special token text
        int32_t found = -1;
        const int32_t max_scan = std::min(text_len - plen, cursor + 32);
        for (int32_t pos = cursor; pos <= max_scan; ++pos) {
            if (memcmp(text + pos, pbuf.data(), (size_t) plen) == 0) {
                found = pos;
                break;
            }
        }
        if (found >= 0) {
            out_byte_starts[i] = found;
            cursor = found + plen;
            out_byte_ends[i]   = cursor;
        } else {
            const int32_t adv  = std::min(plen, text_len - cursor);
            out_byte_starts[i] = cursor;
            cursor += std::max(adv, 0);
            out_byte_ends[i]   = cursor;
        }
    }
    return n;
}

// one token's text. Returns its length in bytes (negative: -needed).
int steer_piece(const steer * h, int token, char * buf, int len, int special) {
    return llama_token_to_piece(h->vocab, token, buf, len, 0, special != 0);
}

int steer_eot(const steer * h) {
    return llama_vocab_eot(h->vocab);
}

int steer_is_eog(const steer * h, int token) {
    return llama_vocab_is_eog(h->vocab, token) ? 1 : 0;
}

int steer_chat(const steer * h, const char * user, char * buf, int len) {
    const char * tmpl = llama_model_chat_template(h->model, nullptr);
    llama_chat_message msg = { "user", user };
    return llama_chat_apply_template(tmpl, &msg, 1, true, buf, len);
}

int steer_tok_embd_rows(const steer * h, const int * tokens, int n_tokens, float * out) {
    if (!h || !h->model || !tokens || n_tokens <= 0 || !out) return -1;
    const uint32_t got = llama_model_get_tok_embd_rows(h->model, tokens, (uint32_t) n_tokens, out);
    return got > 0 ? (int) got : -1;
}

int steer_decode(steer * h, const int * tokens, int n, int all) {
    const int n_new = n - h->n_past;
    if (n_new <= 0) {
        return -1;
    }
    llama_batch batch = llama_batch_init(n_new, 0, 1);
    for (int i = 0; i < n_new; i++) {
        batch.token[i]     = tokens[h->n_past + i];
        batch.pos[i]       = h->n_past + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (all != 0 || i == n_new - 1) ? 1 : 0;
    }
    batch.n_tokens = n_new;

    steer_reset_decode_buffers(h, n_new);
    const int ret = llama_decode(h->ctx, batch);
    llama_batch_free(batch);
    if (ret != 0) {
        return ret;
    }

    if (h->capture_carto && (h->carto_mask.empty() || h->carto_mask[0]) && h->carto_tokens[0] < n_new) {
        h->carto_states[0].resize((size_t) n_new * (size_t) h->n_embd);
        if (llama_model_get_tok_embd_rows(h->model, tokens + h->n_past, (uint32_t) n_new, h->carto_states[0].data()) > 0) {
            h->carto_tokens[0] = n_new;
        }
    }

    h->n_out = all == 1 ? n_new : 1;
    h->logits.resize((size_t) h->n_out * (size_t) h->n_vocab);
    for (int i = 0; i < h->n_out; i++) {
        const float * l = llama_get_logits_ith(h->ctx, all == 1 ? i : n_new - 1);
        memcpy(h->logits.data() + (size_t) i * (size_t) h->n_vocab, l, (size_t) h->n_vocab * sizeof(float));
    }
    h->n_past = n;
    return 0;
}

// Decode `n_tokens` float32 input embeddings `[n_tokens, n_embd]` starting at sequence position `pos_start`
// (default: `pos_start < 0` uses current `h->n_past`). Used for exact GPU directional JVP horizons & speaker attribution.
int steer_decode_embd(steer * h, const float * embd, int n_tokens, int pos_start, int all) {
    if (!h || !embd || n_tokens <= 0) {
        return -1;
    }
    const int p0 = pos_start >= 0 ? pos_start : h->n_past;
    const int n_embd_inp = std::max((int) llama_model_n_embd_inp(h->model), h->n_embd);

    llama_batch batch = llama_batch_init(n_tokens, n_embd_inp, 1);
    memset(batch.embd, 0, (size_t) n_tokens * (size_t) n_embd_inp * sizeof(float));
    for (int i = 0; i < n_tokens; ++i) {
        memcpy(batch.embd + (size_t) i * (size_t) n_embd_inp,
               embd + (size_t) i * (size_t) h->n_embd,
               (size_t) h->n_embd * sizeof(float));
        batch.pos[i]       = p0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (all != 0 || i == n_tokens - 1) ? 1 : 0;
    }
    batch.n_tokens = n_tokens;

    steer_reset_decode_buffers(h, n_tokens);
    const int ret = llama_decode(h->ctx, batch);
    llama_batch_free(batch);
    if (ret != 0) {
        return ret;
    }

    if (h->capture_carto && (h->carto_mask.empty() || h->carto_mask[0]) && h->carto_tokens[0] < n_tokens) {
        h->carto_states[0].resize((size_t) n_tokens * (size_t) h->n_embd);
        memcpy(h->carto_states[0].data(), embd, (size_t) n_tokens * (size_t) h->n_embd * sizeof(float));
        h->carto_tokens[0] = n_tokens;
    }

    h->n_out = all == 1 ? n_tokens : 1;
    h->logits.resize((size_t) h->n_out * (size_t) h->n_vocab);
    for (int i = 0; i < h->n_out; ++i) {
        const float * l = llama_get_logits_ith(h->ctx, all == 1 ? i : n_tokens - 1);
        memcpy(h->logits.data() + (size_t) i * (size_t) h->n_vocab, l, (size_t) h->n_vocab * sizeof(float));
    }
    h->n_past = p0 + n_tokens;
    return 0;
}

const float * steer_logits(const steer * h, int * n_out) {
    *n_out = h->n_out;
    return h->logits.data();
}

int steer_mark(steer * h) {
    const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    while (!h->marks.empty() && h->marks.back().first >= h->n_past) {
        h->marks.pop_back();
    }
    std::vector<uint8_t> data(llama_state_seq_get_size_ext(h->ctx, 0, flags));
    if (llama_state_seq_get_data_ext(h->ctx, data.data(), data.size(), 0, flags) != data.size()) {
        return -1;
    }
    const int size = (int) data.size();
    h->marks.emplace_back(h->n_past, std::move(data));
    if (h->marks.size() > MARKS_MAX) {
        std::vector<std::pair<int, std::vector<uint8_t>>> kept;
        const size_t old = h->marks.size() - MARKS_DENSE;
        for (size_t i = 0; i < h->marks.size(); i++) {
            if (i >= old || i % 2 == 0) {
                kept.emplace_back(std::move(h->marks[i]));
            }
        }
        h->marks = std::move(kept);
    }
    return size;
}

int steer_rewind(steer * h, int keep) {
    if (keep < 0) {
        return -1;
    }
    if (keep >= h->n_past) {
        return h->n_past;
    }
    llama_memory_t mem = llama_get_memory(h->ctx);
    while (!h->marks.empty() && h->marks.back().first > keep) {
        h->marks.pop_back();
    }
    if (keep > 0 && llama_memory_seq_rm(mem, 0, keep, -1)) {
        h->n_past = keep;
        return keep;
    }
    if (keep > 0 && !h->marks.empty()) {
        const auto & m = h->marks.back();
        if (llama_state_seq_set_data_ext(h->ctx, m.second.data(), m.second.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == m.second.size() &&
            llama_memory_seq_rm(mem, 0, m.first, -1)) {
            h->n_past = m.first;
            return m.first;
        }
    }
    llama_memory_clear(mem, true);
    h->marks.clear();
    h->n_past = 0;
    return 0;
}

int steer_tunnel(steer * h, int il, const float * dir, float target, float cap, float tol) {
    return llama_set_adapter_tunnel(h->ctx, il, dir, h->n_embd, target, cap, tol);
}

void steer_tunnel_clear(steer * h) {
    llama_clear_adapter_tunnel(h->ctx);
}

int steer_ot(steer * h, int il, int k, const float * U, const float * shape_c, const float * M_col,
             float target, float cap, float tol) {
    return llama_set_adapter_ot(h->ctx, il, k, U, h->n_embd, shape_c, M_col, target, cap, tol);
}

void steer_ot_clear(steer * h) {
    llama_clear_adapter_ot(h->ctx);
}

int steer_cvec(steer * h, const float * data, int len, int il_start, int il_end) {
    return llama_set_adapter_cvec(h->ctx, data, (size_t) std::max(len, 0), h->n_embd, il_start, il_end);
}

void steer_cvec_clear(steer * h) {
    llama_set_adapter_cvec(h->ctx, nullptr, 0, h->n_embd, -1, -1);
}

int steer_subspace(steer * h, int il, int r, const float * mu, const float * W, const float * A,
                   float keep_res, float scale, int preserve_norm, int skip_bos) {
    return llama_set_adapter_subspace(h->ctx, il, r, h->n_embd, mu, W, A, keep_res, scale, preserve_norm, skip_bos);
}

void steer_subspace_clear(steer * h) {
    llama_clear_adapter_subspace(h->ctx);
}

int steer_cayley(steer * h, int il, int n_planes, const float * planes, const float * strengths, int skip_bos) {
    return llama_set_adapter_cayley(h->ctx, il, n_planes, planes, strengths, h->n_embd, skip_bos);
}

void steer_cayley_clear(steer * h) {
    llama_clear_adapter_cayley(h->ctx);
}

int steer_transplant(steer * h, int il, const float * U2, const float * donor_coords, float max_cap_frac, int skip_bos) {
    return llama_set_adapter_transplant(h->ctx, il, U2, donor_coords, h->n_embd, max_cap_frac, skip_bos);
}

void steer_transplant_clear(steer * h) {
    llama_clear_adapter_transplant(h->ctx);
}

void steer_watch(steer * h, int il) {
    h->watch = il;
}

const float * steer_readings(const steer * h, int * n_tokens) {
    *n_tokens = (int) h->readings.size();
    return h->readings.empty() ? nullptr : h->readings.data();
}

void steer_watch_subspace(steer * h, int il) {
    h->watch_sub = il;
}

const float * steer_subspace_readings(const steer * h, int * r_out, int * n_tokens) {
    if (h->sub_readings.empty() || h->sub_r <= 0) {
        if (r_out)    *r_out    = 0;
        if (n_tokens) *n_tokens = 0;
        return nullptr;
    }
    if (r_out)    *r_out    = h->sub_r;
    if (n_tokens) *n_tokens = (int) (h->sub_readings.size() / (size_t) h->sub_r);
    return h->sub_readings.data();
}

void steer_capture(steer * h, int on) {
    h->capture = on != 0;
    if (!h->capture) {
        h->capture_mask.clear();
    }
}

void steer_capture_layers(steer * h, const int * layers, int n_layers) {
    if (!layers || n_layers <= 0) {
        h->capture = false;
        h->capture_mask.clear();
        return;
    }
    h->capture = true;
    h->capture_mask.assign((size_t) h->n_layer, 0);
    for (int i = 0; i < n_layers; ++i) {
        if (layers[i] >= 0 && layers[i] < h->n_layer) {
            h->capture_mask[(size_t) layers[i]] = 1;
        }
    }
}

const float * steer_state(const steer * h, int il, int * n_tokens) {
    if (il < 0 || il >= h->n_layer || h->state_tokens[il] == 0) {
        *n_tokens = 0;
        return nullptr;
    }
    *n_tokens = h->state_tokens[il];
    return h->states[il].data();
}

// Enable Cartography state capture (`states == NULL && n_states < 0`: capture ALL `n_layer + 1` states `0..n_layer`;
// `n_states == 0`: turn off; `states != NULL && n_states > 0`: capture only specified state indices in `0..n_layer`).
void steer_capture_carto(steer * h, const int * states, int n_states) {
    if (!h) return;
    if (n_states == 0) {
        h->capture_carto = false;
        h->carto_mask.clear();
        return;
    }
    h->capture_carto = true;
    if (!states && n_states < 0) {
        h->carto_mask.clear();
        return;
    }
    h->carto_mask.assign((size_t) (h->n_layer + 1), 0);
    if (states) {
        for (int i = 0; i < n_states; ++i) {
            if (states[i] >= 0 && states[i] <= h->n_layer) {
                h->carto_mask[(size_t) states[i]] = 1;
            }
        }
    }
}

const float * steer_carto_state(const steer * h, int st_idx, int * n_tokens) {
    if (!h || st_idx < 0 || st_idx > h->n_layer || h->carto_tokens[(size_t) st_idx] == 0) {
        if (n_tokens) *n_tokens = 0;
        return nullptr;
    }
    if (n_tokens) *n_tokens = h->carto_tokens[(size_t) st_idx];
    return h->carto_states[(size_t) st_idx].data();
}

// Enable dense FFN activation capture (`layers == NULL && n_layers < 0`: all layers; `n_layers == 0`: off).
void steer_capture_ffn(steer * h, const int * layers, int n_layers) {
    if (!h) return;
    if (n_layers == 0) {
        h->capture_ffn = false;
        h->ffn_mask.clear();
        return;
    }
    h->capture_ffn = true;
    if (!layers && n_layers < 0) {
        h->ffn_mask.clear();
        return;
    }
    h->ffn_mask.assign((size_t) h->n_layer, 0);
    if (layers) {
        for (int i = 0; i < n_layers; ++i) {
            if (layers[i] >= 0 && layers[i] < h->n_layer) {
                h->ffn_mask[(size_t) layers[i]] = 1;
            }
        }
    }
}

const float * steer_ffn_state(const steer * h, int il, int * n_tokens, int * n_ff_out) {
    if (!h || il < 0 || il >= h->n_layer || h->ffn_tokens[(size_t) il] == 0 || h->ffn_dims[(size_t) il] <= 0) {
        if (n_tokens) *n_tokens = 0;
        if (n_ff_out) *n_ff_out = 0;
        return nullptr;
    }
    if (n_tokens) *n_tokens = h->ffn_tokens[(size_t) il];
    if (n_ff_out) *n_ff_out = h->ffn_dims[(size_t) il];
    return h->ffn_states[(size_t) il].data();
}

int steer_ffn_subspace_proj(const steer * h, int il, const float * U_sub, int k_sub, float * out_proj, float * out_col_norms) {
    if (!h || !h->model) return -1;
    return llama_model_ffn_subspace_proj(h->model, il, U_sub, k_sub, out_proj, out_col_norms);
}

int steer_neuron_vocab_logits(const steer * h, int il, const int * neuron_idxs, int n_neurons, float * out_logits) {
    if (!h || !h->model) return -1;
    return llama_model_neuron_vocab_logits(h->model, il, neuron_idxs, n_neurons, out_logits);
}

//
// Native pickle-free `.npz` & `.carto.npz` C API
//

const char * steer_npz_last_error(void) {
    return g_steer_npz_err.c_str();
}

steer_npz * steer_npz_load(const char * path) {
    if (!path) {
        g_steer_npz_err = "null .npz path";
        return nullptr;
    }
    g_steer_npz_err.clear();
    auto bnd = llama_npz_bundle::load_from_file(path, &g_steer_npz_err);
    if (!bnd) {
        return nullptr;
    }
    auto * handle = new steer_npz();
    handle->summary_cache = bnd->summary_json();
    handle->bundle        = std::move(bnd);
    return handle;
}

void steer_npz_free(steer_npz * b) {
    delete b;
}

const char * steer_npz_summary(const steer_npz * b) {
    return b ? b->summary_cache.c_str() : "";
}

int steer_npz_apply(
        steer * h,
        const steer_npz * b,
        const char * model_name,
        const char * mode,
        int layer,
        float strength,
        float band,
        int preserve_norm,
        int skip_bos,
        const char * steer_spec,
        const char * pin_spec) {
    if (!h || !b || !b->bundle) {
        g_steer_npz_err = "null steer or steer_npz handle";
        return -1;
    }
    llama_npz_apply_params ap;
    ap.model_name    = model_name ? model_name : "";
    ap.mode          = (mode && mode[0]) ? mode : "auto";
    ap.layer         = layer;
    ap.strength      = strength;
    ap.band          = band;
    ap.preserve_norm = preserve_norm != 0;
    ap.skip_bos      = skip_bos != 0;
    if (steer_spec && steer_spec[0]) {
        if (!llama_npz_parse_steer_spec(steer_spec, ap.steer, &g_steer_npz_err)) {
            return -1;
        }
    }
    if (pin_spec && pin_spec[0]) {
        std::stringstream ss(pin_spec);
        std::string item;
        while (std::getline(ss, item, ',')) {
            size_t a = 0;
            while (a < item.size() && item[a] == ' ') a++;
            size_t e = item.size();
            while (e > a && item[e - 1] == ' ') e--;
            if (e > a) ap.pins.push_back(item.substr(a, e - a));
        }
    }
    g_steer_npz_err.clear();
    return b->bundle->apply_to_context(h->ctx, ap, &g_steer_npz_err) ? 0 : -1;
}

void steer_npz_clear(steer * h) {
    if (!h) return;
    steer_cvec_clear(h);
    steer_tunnel_clear(h);
    steer_ot_clear(h);
    steer_subspace_clear(h);
    steer_cayley_clear(h);
    steer_transplant_clear(h);
}

int steer_npz_capture_enable(steer * h, const steer_npz * b, int default_layer) {
    if (!h || !b || !b->bundle) return -1;
    auto req = b->bundle->required_read_layers(h->n_layer, default_layer);
    if (req.empty()) return 0;
    steer_capture_layers(h, req.data(), (int) req.size());
    return (int) req.size();
}

const char * steer_npz_read_json(
        steer * h,
        const steer_npz * b,
        const char * model_name,
        int default_layer,
        int token_idx) {
    if (!h || !b || !b->bundle) return "{}";
    std::map<int32_t, std::vector<float>> lmap;
    for (int il = 0; il < h->n_layer; ++il) {
        const int nt = h->state_tokens[il];
        if (nt <= 0) continue;
        const int ti = token_idx < 0 ? (nt + token_idx) : token_idx;
        if (ti < 0 || ti >= nt) continue;
        const float * row = h->states[il].data() + (size_t) ti * h->n_embd;
        lmap[il] = std::vector<float>(row, row + h->n_embd);
    }
    h->last_read_json = b->bundle->read_json(lmap, model_name ? model_name : "", default_layer);
    return h->last_read_json.c_str();
}

int steer_npz_encode(
        const steer_npz * b,
        const char * model_name,
        const float * h_in,
        int n_rows,
        int n_embd,
        float * out_s,
        int max_floats) {
    if (!b || !b->bundle || !h_in || n_rows <= 0) return -1;
    std::vector<float> tmp;
    g_steer_npz_err.clear();
    int32_t K = b->bundle->encode_shared(model_name ? model_name : "", h_in, n_rows, n_embd, tmp, &g_steer_npz_err);
    if (K <= 0) return -1;
    if (out_s && max_floats >= (int) tmp.size()) {
        std::memcpy(out_s, tmp.data(), tmp.size() * sizeof(float));
    }
    return K;
}

int steer_npz_translate(
        const steer_npz * b,
        const char * src_model,
        const char * dst_model,
        const float * h_src,
        int n_rows,
        int src_embd,
        int as_delta,
        float * out_h_dst,
        int max_floats) {
    if (!b || !b->bundle || !src_model || !dst_model || !h_src || n_rows <= 0) return -1;
    std::vector<float> tmp;
    g_steer_npz_err.clear();
    int32_t D_dst = b->bundle->translate_state(src_model, dst_model, h_src, n_rows, src_embd, as_delta != 0, tmp, &g_steer_npz_err);
    if (D_dst <= 0) return -1;
    if (out_h_dst && max_floats >= (int) tmp.size()) {
        std::memcpy(out_h_dst, tmp.data(), tmp.size() * sizeof(float));
    }
    return D_dst;
}

}
