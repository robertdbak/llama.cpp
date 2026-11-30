#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il, bool has_pos0) const {
    cur = apply_subspace(ctx, cur, il, has_pos0);
    cur = apply_cayley(ctx, cur, il, has_pos0);
    cur = apply_transplant(ctx, cur, il, has_pos0);

    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    cur = apply_tunnel(ctx, cur, il);
    return apply_ot(ctx, cur, il);
}

// clamp(x, -t, t) with t a [1] tensor: relu(x + t) - relu(x - t) - t
static ggml_tensor * clamp_sym(ggml_context * ctx, ggml_tensor * x, ggml_tensor * t) {
    ggml_tensor * hi = ggml_relu(ctx, ggml_add(ctx, x, t));
    ggml_tensor * lo = ggml_relu(ctx, ggml_sub(ctx, x, t));
    return ggml_sub(ctx, ggml_sub(ctx, hi, lo), t);
}

ggml_tensor * llama_adapter_cvec::apply_tunnel(ggml_context * ctx, ggml_tensor * cur, int il) const {
    if (il < 0 || (size_t) il >= tunnel_on.size() || !tunnel_on[il]) {
        return cur;
    }

    ggml_tensor * dir    = tunnel_dir[il];                          // [n_embd]
    ggml_tensor * target = ggml_view_1d(ctx, tunnel_par[il], 1, 0 * sizeof(float));
    ggml_tensor * cap    = ggml_view_1d(ctx, tunnel_par[il], 1, 1 * sizeof(float));
    ggml_tensor * tol    = ggml_view_1d(ctx, tunnel_par[il], 1, 2 * sizeof(float));

    // each token's reading along the direction, and how far it is from the target: [1, n_tokens]
    ggml_tensor * r   = ggml_sum_rows(ctx, ggml_mul(ctx, cur, dir));
    ggml_format_name(r, "tunnel_r-%d", il); // the reading before the tunnel acts: observable through cb_eval
    ggml_tensor * gap = ggml_neg(ctx, ggml_sub(ctx, r, target));

    // the band: a reading within tol of the target is left alone, one outside goes to the band's nearer edge
    gap = ggml_sub(ctx, gap, clamp_sym(ctx, gap, tol));
    // the cap: no token moves further than this
    gap = clamp_sym(ctx, gap, cap);

    ggml_tensor * moved = ggml_add(ctx, cur, ggml_mul(ctx, ggml_repeat(ctx, dir, cur), gap));

    // keep each token's norm
    ggml_tensor * n0 = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, cur)),   1e-16f, 1e30f));
    ggml_tensor * n1 = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, moved)), 1e-16f, 1e30f));

    return ggml_mul(ctx, moved, ggml_div(ctx, n0, n1));
}

bool llama_adapter_cvec::init_tunnel(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tunnel_dir.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_context * ctx = ctx_for_buft(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for the tunnel\n", __func__);
            return false;
        }
        tunnel_dir.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd));
        tunnel_par.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3));
    }
    tunnel_on.assign(hparams.n_layer(), false);

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for the tunnel\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::set_tunnel(
        const llama_model & model,
        int32_t il,
        const float * dir,
        int32_t n_embd,
        float target,
        float cap,
        float tol,
        bool & changed) {
    const auto & hparams = model.hparams;
    changed = false;

    if (il < 0 || il >= (int32_t) hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: layer %d is out of range\n", __func__, il);
        return false;
    }

    if (dir == nullptr) {
        if ((size_t) il < tunnel_on.size() && tunnel_on[il]) {
            tunnel_on[il] = false;
            changed = true;
        }
        return true;
    }

    if (n_embd != (int32_t) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: the tunnel's n_embd does not match the model\n", __func__);
        return false;
    }

    if (tunnel_dir.empty() && !init_tunnel(model)) {
        return false;
    }

    const float par[3] = { target, cap < 0.0f ? 0.0f : cap, tol < 0.0f ? 0.0f : tol };
    ggml_backend_tensor_set(tunnel_dir[il], dir, 0, n_embd * sizeof(float));
    ggml_backend_tensor_set(tunnel_par[il], par, 0, sizeof(par));

    if (!tunnel_on[il]) {
        tunnel_on[il] = true;
        changed = true;
    }

    return true;
}

bool llama_adapter_cvec::clear_tunnel() {
    bool any = false;
    for (size_t il = 0; il < tunnel_on.size(); il++) {
        any = any || tunnel_on[il];
        tunnel_on[il] = false;
    }
    return any;
}

ggml_tensor * llama_adapter_cvec::apply_ot(ggml_context * ctx, ggml_tensor * cur, int il) const {
    if (il < 0 || (size_t) il >= ot_k.size() || ot_k[il] <= 0) {
        return cur;
    }

    const int32_t k      = ot_k[il];
    const int64_t n_embd = cur->ne[0];
    ggml_tensor * rows   = cur;

    // 1. Optional (k-1)-dim orthogonal prosody covariance alignment in U[1..k-1]
    if (k > 1) {
        const int32_t k_perp = k - 1;
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        ggml_tensor * U_perp = ggml_view_2d(ctx, ot_U[il], n_embd, k_perp, row_bytes, row_bytes);
        ggml_tensor * m_perp = ggml_view_1d(ctx, ot_center[il], k_perp, 0);
        ggml_tensor * M_mat  = ggml_view_2d(ctx, ot_M[il], k_perp, k_perp, (size_t) k_perp * sizeof(float), 0);

        ggml_tensor * z_perp   = ggml_mul_mat(ctx, U_perp, rows);         // [k_perp, n_tokens]
        ggml_tensor * c_perp   = ggml_sub(ctx, z_perp, m_perp);           // [k_perp, n_tokens]
        ggml_tensor * dz_perp  = ggml_mul_mat(ctx, M_mat, c_perp);        // [k_perp, n_tokens]
        ggml_tensor * U_perp_T = ggml_cont(ctx, ggml_transpose(ctx, U_perp)); // [k_perp, n_embd]
        ggml_tensor * delta    = ggml_mul_mat(ctx, U_perp_T, dz_perp);    // [n_embd, n_tokens]
        ggml_tensor * moved    = ggml_add(ctx, rows, delta);

        ggml_tensor * n0 = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, rows)),  1e-16f, 1e30f));
        ggml_tensor * n1 = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, moved)), 1e-16f, 1e30f));
        rows = ggml_mul(ctx, moved, ggml_div(ctx, n0, n1));
    }

    // 2. Exact planar rotation (rotate_level) along U[0], keeping ||rows||
    ggml_tensor * u0     = ggml_view_1d(ctx, ot_U[il], n_embd, 0);
    ggml_tensor * target = ggml_view_1d(ctx, ot_par[il], 1, 0 * sizeof(float));
    ggml_tensor * cap    = ggml_view_1d(ctx, ot_par[il], 1, 1 * sizeof(float));
    ggml_tensor * tol    = ggml_view_1d(ctx, ot_par[il], 1, 2 * sizeof(float));

    ggml_tensor * r_par = ggml_sum_rows(ctx, ggml_mul(ctx, rows, u0));    // [1, n_tokens]
    ggml_format_name(r_par, "tunnel_r-%d", il);

    ggml_tensor * gap = ggml_neg(ctx, ggml_sub(ctx, r_par, target));
    gap = ggml_sub(ctx, gap, clamp_sym(ctx, gap, tol));
    gap = clamp_sym(ctx, gap, cap);

    ggml_tensor * norm2 = ggml_sum_rows(ctx, ggml_sqr(ctx, rows));        // [1, n_tokens]
    ggml_tensor * norm  = ggml_sqrt(ctx, ggml_clamp(ctx, norm2, 1e-16f, 1e30f));
    ggml_tensor * lim   = ggml_scale(ctx, norm, 0.99f);
    ggml_tensor * t_par = clamp_sym(ctx, ggml_add(ctx, r_par, gap), lim);

    ggml_tensor * u0_b      = ggml_repeat(ctx, u0, rows);
    ggml_tensor * r_perp    = ggml_sub(ctx, rows, ggml_mul(ctx, u0_b, r_par));
    ggml_tensor * perp_norm = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, r_perp)), 1e-14f, 1e30f));
    ggml_tensor * t_perp    = ggml_sqrt(ctx, ggml_relu(ctx, ggml_sub(ctx, norm2, ggml_sqr(ctx, t_par))));
    ggml_tensor * scale     = ggml_div(ctx, t_perp, perp_norm);

    return ggml_add(ctx, ggml_mul(ctx, r_perp, scale), ggml_mul(ctx, u0_b, t_par));
}

bool llama_adapter_cvec::init_ot(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(ot_U.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ 4 * hparams.n_layer() * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);
            return ctx;
        }
        return it->second;
    };

    const int32_t m_dim = OT_MAX_K - 1;
    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_context * ctx = ctx_for_buft(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for OT\n", __func__);
            return false;
        }
        ot_U.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd, OT_MAX_K));
        ot_center.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m_dim));
        ot_M.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m_dim * m_dim));
        ot_par.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3));
    }
    ot_k.assign(hparams.n_layer(), 0);

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for OT\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::set_ot(
        const llama_model & model,
        int32_t il,
        int32_t k,
        const float * U,
        int32_t n_embd,
        const float * shape_c,
        const float * M_col,
        float target,
        float cap,
        float tol,
        bool & changed) {
    const auto & hparams = model.hparams;
    changed = false;

    if (il < 0 || il >= (int32_t) hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: layer %d is out of range\n", __func__, il);
        return false;
    }

    if (U == nullptr || k <= 0) {
        if ((size_t) il < ot_k.size() && ot_k[il] != 0) {
            ot_k[il] = 0;
            changed = true;
        }
        return true;
    }

    if (k > OT_MAX_K || n_embd != (int32_t) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: invalid k (%d) or n_embd (%d)\n", __func__, k, n_embd);
        return false;
    }

    if (ot_U.empty() && !init_ot(model)) {
        return false;
    }

    ggml_backend_tensor_set(ot_U[il], U, 0, (size_t) k * n_embd * sizeof(float));
    if (k > 1) {
        const int32_t k_perp = k - 1;
        ggml_backend_tensor_set(ot_center[il], shape_c, 0, (size_t) k_perp * sizeof(float));
        ggml_backend_tensor_set(ot_M[il], M_col, 0, (size_t) k_perp * k_perp * sizeof(float));
    }
    const float par[3] = { target, cap < 0.0f ? 0.0f : cap, tol < 0.0f ? 0.0f : tol };
    ggml_backend_tensor_set(ot_par[il], par, 0, sizeof(par));

    if (ot_k[il] != k) {
        ot_k[il] = k;
        changed = true;
    }

    return true;
}

bool llama_adapter_cvec::clear_ot() {
    bool any = false;
    for (size_t il = 0; il < ot_k.size(); il++) {
        any = any || (ot_k[il] != 0);
        ot_k[il] = 0;
    }
    return any;
}

ggml_tensor * llama_adapter_cvec::apply_subspace(ggml_context * ctx, ggml_tensor * cur, int il, bool has_pos0) const {
    if (il < 0 || (size_t) il >= sub_r.size() || sub_r[il] <= 0) {
        return cur;
    }

    const int32_t r             = sub_r[il];
    const uint8_t flags         = sub_flags[il];
    const bool    preserve_norm = (flags & 1u) != 0;
    const bool    skip_bos      = (flags & 2u) != 0;
    const bool    pure_residual = (flags & 4u) != 0;
    const int64_t n_embd        = cur->ne[0];

    ggml_tensor * mu     = sub_mu[il];
    ggml_tensor * W_view = ggml_view_2d(ctx, sub_W[il], n_embd, r, (size_t) n_embd * sizeof(float), 0);
    ggml_tensor * hc     = ggml_sub(ctx, cur, mu);                       // [n_embd, n_tokens]
    ggml_tensor * z      = ggml_mul_mat(ctx, W_view, hc);                // [r, n_tokens]
    ggml_format_name(z, "subspace_z-%d", il);

    ggml_tensor * A_view  = ggml_view_2d(ctx, sub_A[il], r, n_embd, (size_t) r * sizeof(float), 0);
    ggml_tensor * az      = ggml_mul_mat(ctx, A_view, z);                // [n_embd, n_tokens]
    ggml_tensor * scale_t = ggml_view_1d(ctx, sub_par[il], 1, 2 * sizeof(float));

    if (skip_bos && has_pos0 && cur->ne[1] <= 1) {
        return ggml_add(ctx, cur, ggml_scale(ctx, az, 0.0f));
    }

    ggml_tensor * moved = nullptr;
    if (pure_residual) {
        moved = ggml_add(ctx, cur, ggml_mul(ctx, az, ggml_repeat(ctx, scale_t, az)));
    } else {
        ggml_tensor * keep_t = ggml_view_1d(ctx, sub_par[il], 1, 0 * sizeof(float));
        ggml_tensor * omk_t  = ggml_view_1d(ctx, sub_par[il], 1, 1 * sizeof(float));
        ggml_tensor * base   = ggml_add(ctx,
                ggml_mul(ctx, cur, ggml_repeat(ctx, keep_t, cur)),
                ggml_mul(ctx, ggml_repeat(ctx, mu, cur), ggml_repeat(ctx, omk_t, cur)));
        moved = ggml_add(ctx, base, ggml_mul(ctx, az, ggml_repeat(ctx, scale_t, az)));
    }

    if (preserve_norm) {
        ggml_tensor * n0 = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, cur)),   1e-16f, 1e30f));
        ggml_tensor * n1 = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, moved)), 1e-16f, 1e30f));
        moved = ggml_mul(ctx, moved, ggml_div(ctx, n0, n1));
    }

    if (skip_bos && has_pos0 && cur->ne[1] > 1) {
        ggml_tensor * head0 = ggml_view_2d(ctx, cur,   n_embd, 1,            cur->nb[1],   0);
        ggml_tensor * tail  = ggml_view_2d(ctx, moved, n_embd, cur->ne[1]-1, moved->nb[1], moved->nb[1]);
        moved = ggml_concat(ctx, head0, tail, 1);
    }

    return moved;
}

bool llama_adapter_cvec::init_subspace(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(sub_W.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ 4 * hparams.n_layer() * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);
            return ctx;
        }
        return it->second;
    };

    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_context * ctx = ctx_for_buft(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for subspace\n", __func__);
            return false;
        }
        sub_mu.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd));
        sub_W.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd, SUBSPACE_MAX_R));
        sub_A.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) SUBSPACE_MAX_R * hparams.n_embd));
        sub_par.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3));
    }
    sub_r.assign(hparams.n_layer(), 0);
    sub_flags.assign(hparams.n_layer(), 0);

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for subspace\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::set_subspace(
        const llama_model & model,
        int32_t il,
        int32_t r,
        int32_t n_embd,
        const float * mu,
        const float * W,
        const float * A,
        float keep_res,
        float scale,
        bool preserve_norm,
        bool skip_bos,
        bool & changed) {
    const auto & hparams = model.hparams;
    changed = false;

    if (il < 0 || il >= (int32_t) hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: layer %d is out of range\n", __func__, il);
        return false;
    }

    if (W == nullptr || A == nullptr || r <= 0) {
        if ((size_t) il < sub_r.size() && sub_r[il] != 0) {
            sub_r[il] = 0;
            changed = true;
        }
        return true;
    }

    if (r > SUBSPACE_MAX_R || n_embd != (int32_t) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: invalid r (%d, max %d) or n_embd (%d != %u)\n",
                __func__, r, SUBSPACE_MAX_R, n_embd, hparams.n_embd);
        return false;
    }

    if (sub_W.empty() && !init_subspace(model)) {
        return false;
    }

    if (mu != nullptr) {
        ggml_backend_tensor_set(sub_mu[il], mu, 0, (size_t) n_embd * sizeof(float));
    } else {
        std::vector<float> zeros(n_embd, 0.0f);
        ggml_backend_tensor_set(sub_mu[il], zeros.data(), 0, (size_t) n_embd * sizeof(float));
    }
    ggml_backend_tensor_set(sub_W[il], W, 0, (size_t) r * n_embd * sizeof(float));
    ggml_backend_tensor_set(sub_A[il], A, 0, (size_t) n_embd * r * sizeof(float));

    const float par[3] = { keep_res, 1.0f - keep_res, scale };
    ggml_backend_tensor_set(sub_par[il], par, 0, sizeof(par));

    const bool pure_res = std::fabs(keep_res - 1.0f) < 1e-6f;
    const uint8_t flg = (preserve_norm ? 1u : 0u) | (skip_bos ? 2u : 0u) | (pure_res ? 4u : 0u);
    if (sub_r[il] != r || sub_flags[il] != flg) {
        sub_r[il]     = r;
        sub_flags[il] = flg;
        changed       = true;
    }

    return true;
}

bool llama_adapter_cvec::clear_subspace() {
    bool any = false;
    for (size_t il = 0; il < sub_r.size(); il++) {
        any = any || (sub_r[il] != 0);
        sub_r[il] = 0;
    }
    return any;
}

static inline ggml_tensor * mul_mat_f32_exact(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_prec_set_src(out, GGML_PREC_F32, 0);
    ggml_prec_set_src(out, GGML_PREC_F32, 1);
    return out;
}

ggml_tensor * llama_adapter_cvec::apply_cayley(ggml_context * ctx, ggml_tensor * cur, int il, bool has_pos0) const {
    if (il < 0 || (size_t) il >= cayley_r.size() || cayley_r[il] <= 0) {
        return cur;
    }

    const int32_t r        = cayley_r[il];
    const bool    skip_bos = (cayley_flags[il] & 1u) != 0;
    const int64_t n_embd   = cur->ne[0];

    if (skip_bos && has_pos0 && cur->ne[1] <= 1) {
        return cur;
    }

    ggml_tensor * Q_view = ggml_view_2d(ctx, cayley_Q[il], n_embd, r, (size_t) n_embd * sizeof(float), 0);
    ggml_tensor * A_view = ggml_view_2d(ctx, cayley_A[il], r, n_embd, (size_t) r * sizeof(float), 0);

    ggml_tensor * z      = mul_mat_f32_exact(ctx, Q_view, cur); // [r, n_tokens]
    ggml_tensor * az     = mul_mat_f32_exact(ctx, A_view, z);   // [n_embd, n_tokens]
    ggml_tensor * moved  = ggml_add(ctx, cur, az);
    ggml_tensor * R_orig = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, cur)),   1e-16f, 1e30f));
    ggml_tensor * R_mov  = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, moved)), 1e-16f, 1e30f));
    moved = ggml_mul(ctx, moved, ggml_repeat(ctx, ggml_div(ctx, R_orig, R_mov), moved));

    if (skip_bos && has_pos0 && cur->ne[1] > 1) {
        ggml_tensor * head0 = ggml_view_2d(ctx, cur,   n_embd, 1,            cur->nb[1],   0);
        ggml_tensor * tail  = ggml_view_2d(ctx, moved, n_embd, cur->ne[1]-1, moved->nb[1], moved->nb[1]);
        moved = ggml_concat(ctx, head0, tail, 1);
    }

    return moved;
}

bool llama_adapter_cvec::init_cayley(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(cayley_Q.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2 * hparams.n_layer() * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);
            return ctx;
        }
        return it->second;
    };

    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_context * ctx = ctx_for_buft(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for cayley\n", __func__);
            return false;
        }
        cayley_Q.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd, CAYLEY_MAX_R));
        cayley_A.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) CAYLEY_MAX_R * hparams.n_embd));
    }
    cayley_r.assign(hparams.n_layer(), 0);
    cayley_flags.assign(hparams.n_layer(), 0);

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for cayley\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::set_cayley(
        const llama_model & model,
        int32_t il,
        int32_t n_planes,
        const float * planes,
        const float * strengths,
        int32_t n_embd,
        bool skip_bos,
        bool & changed) {
    const auto & hparams = model.hparams;
    changed = false;

    if (il < 0 || il >= (int32_t) hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: layer %d is out of range\n", __func__, il);
        return false;
    }

    if (planes == nullptr || strengths == nullptr || n_planes <= 0) {
        if ((size_t) il < cayley_r.size() && cayley_r[il] != 0) {
            cayley_r[il] = 0;
            changed = true;
        }
        return true;
    }

    if (n_embd != (int32_t) hparams.n_embd || n_planes > (CAYLEY_MAX_R / 2)) {
        LLAMA_LOG_ERROR("%s: invalid n_planes (%d, max %d) or n_embd (%d != %u)\n",
                __func__, n_planes, CAYLEY_MAX_R / 2, n_embd, hparams.n_embd);
        return false;
    }

    auto dot_d = [](const std::vector<double> & a, const std::vector<double> & b) -> double {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };
    auto norm_d = [&](const std::vector<double> & a) -> double {
        return std::sqrt(std::max(dot_d(a, a), 0.0));
    };

    struct plane_spec {
        std::vector<double> u0;
        std::vector<double> u1;
        double t = 0.0;
    };
    std::vector<plane_spec> active;
    std::vector<std::vector<double>> Q;

    auto add_basis_vec = [&](std::vector<double> v) {
        if ((int32_t) Q.size() >= CAYLEY_MAX_R) return;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto & q : Q) {
                const double c = dot_d(v, q);
                for (int32_t d = 0; d < n_embd; ++d) v[(size_t) d] -= c * q[(size_t) d];
            }
        }
        const double nrm = norm_d(v);
        if (nrm > 1e-8) {
            for (double & x : v) x /= nrm;
            Q.push_back(std::move(v));
        }
    };

    for (int32_t p = 0; p < n_planes; ++p) {
        const double tp = (double) strengths[p];
        if (std::fabs(tp) <= 1e-8) continue;
        const float * p0 = planes + (size_t) (2 * p + 0) * (size_t) n_embd;
        const float * p1 = planes + (size_t) (2 * p + 1) * (size_t) n_embd;
        std::vector<double> u0((size_t) n_embd), u1((size_t) n_embd);
        for (int32_t d = 0; d < n_embd; ++d) {
            u0[(size_t) d] = (double) p0[d];
            u1[(size_t) d] = (double) p1[d];
        }
        const double n0 = norm_d(u0);
        if (n0 <= 1e-8) continue;
        for (double & x : u0) x /= n0;
        const double c01 = dot_d(u1, u0);
        for (int32_t d = 0; d < n_embd; ++d) u1[(size_t) d] -= c01 * u0[(size_t) d];
        const double n1 = norm_d(u1);
        if (n1 <= 1e-8) continue;
        for (double & x : u1) x /= n1;

        add_basis_vec(u0);
        add_basis_vec(u1);
        active.push_back({ std::move(u0), std::move(u1), tp });
    }

    const int32_t r = (int32_t) Q.size();
    if (active.empty() || r < 2) {
        if ((size_t) il < cayley_r.size() && cayley_r[il] != 0) {
            cayley_r[il] = 0;
            changed = true;
        }
        return true;
    }

    if (cayley_Q.empty() && !init_cayley(model)) {
        return false;
    }

    // Compose exact SO(2) rotors onto span(Q) -> M in SO(r)
    std::vector<double> M((size_t) r * (size_t) r, 0.0);
    for (int32_t i = 0; i < r; ++i) M[(size_t) i * (size_t) r + (size_t) i] = 1.0;

    for (const auto & pl : active) {
        std::vector<double> c0((size_t) r), c1((size_t) r);
        for (int32_t i = 0; i < r; ++i) {
            c0[(size_t) i] = dot_d(Q[(size_t) i], pl.u0);
            c1[(size_t) i] = dot_d(Q[(size_t) i], pl.u1);
        }
        const double denom = 1.0 + pl.t * pl.t;
        const double c_m1  = (-2.0 * pl.t * pl.t) / denom;
        const double d_rot = (2.0 * pl.t) / denom;

        std::vector<double> F((size_t) r * (size_t) r, 0.0);
        for (int32_t i = 0; i < r; ++i) {
            for (int32_t j = 0; j < r; ++j) {
                const double mij = (i == j ? 1.0 : 0.0)
                    + c0[(size_t) i] * (c_m1 * c0[(size_t) j] - d_rot * c1[(size_t) j])
                    + c1[(size_t) i] * (d_rot * c0[(size_t) j] + c_m1 * c1[(size_t) j]);
                F[(size_t) i * (size_t) r + (size_t) j] = mij;
            }
        }
        std::vector<double> M_next((size_t) r * (size_t) r, 0.0);
        for (int32_t i = 0; i < r; ++i) {
            for (int32_t k = 0; k < r; ++k) {
                const double fik = F[(size_t) i * (size_t) r + (size_t) k];
                for (int32_t j = 0; j < r; ++j) {
                    M_next[(size_t) i * (size_t) r + (size_t) j] += fik * M[(size_t) k * (size_t) r + (size_t) j];
                }
            }
        }
        M = std::move(M_next);
    }

    for (int32_t i = 0; i < r; ++i) M[(size_t) i * (size_t) r + (size_t) i] -= 1.0; // DeltaM = M - I_r

    std::vector<float> Q_f((size_t) r * (size_t) n_embd);
    std::vector<float> A_f((size_t) n_embd * (size_t) r, 0.0f);
    for (int32_t i = 0; i < r; ++i) {
        for (int32_t d = 0; d < n_embd; ++d) {
            Q_f[(size_t) i * (size_t) n_embd + (size_t) d] = (float) Q[(size_t) i][(size_t) d];
        }
    }
    for (int32_t d = 0; d < n_embd; ++d) {
        for (int32_t j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int32_t k = 0; k < r; ++k) {
                acc += Q[(size_t) k][(size_t) d] * M[(size_t) k * (size_t) r + (size_t) j];
            }
            A_f[(size_t) d * (size_t) r + (size_t) j] = (float) acc;
        }
    }

    ggml_backend_tensor_set(cayley_Q[il], Q_f.data(), 0, Q_f.size() * sizeof(float));
    ggml_backend_tensor_set(cayley_A[il], A_f.data(), 0, A_f.size() * sizeof(float));

    const uint8_t flg = skip_bos ? 1u : 0u;
    if (cayley_r[il] != r || cayley_flags[il] != flg) {
        cayley_r[il]     = r;
        cayley_flags[il] = flg;
        changed          = true;
    }

    return true;
}

bool llama_adapter_cvec::clear_cayley() {
    bool any = false;
    for (size_t il = 0; il < cayley_r.size(); il++) {
        any = any || (cayley_r[il] != 0);
        cayley_r[il] = 0;
    }
    return any;
}

ggml_tensor * llama_adapter_cvec::apply_transplant(ggml_context * ctx, ggml_tensor * cur, int il, bool has_pos0) const {
    if (il < 0 || (size_t) il >= trans_flags.size() || (trans_flags[il] & 1u) == 0) {
        return cur;
    }

    const bool    skip_bos = (trans_flags[il] & 2u) != 0;
    const int64_t n_embd   = cur->ne[0];

    if (skip_bos && has_pos0 && cur->ne[1] <= 1) {
        return cur;
    }

    ggml_tensor * norm2         = ggml_sum_rows(ctx, ggml_sqr(ctx, cur)); // [1, n_tokens]
    ggml_tensor * R_orig        = ggml_sqrt(ctx, ggml_clamp(ctx, norm2, 1e-16f, 1e30f));
    ggml_tensor * c_cur         = mul_mat_f32_exact(ctx, trans_U[il], cur); // [2, n_tokens]
    ggml_tensor * c_target      = ggml_add(ctx, c_cur, ggml_repeat(ctx, trans_donor[il], c_cur));
    ggml_tensor * c_target_norm = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, c_target)), 1e-12f, 1e30f));
    ggml_tensor * max_cap       = ggml_mul(ctx, R_orig, ggml_repeat(ctx, trans_par[il], R_orig));
    ggml_tensor * scale_cap     = ggml_clamp(ctx, ggml_div(ctx, max_cap, c_target_norm), 0.0f, 1.0f);
    ggml_tensor * c_safe        = ggml_mul(ctx, c_target, ggml_repeat(ctx, scale_cap, c_target));

    ggml_tensor * proj_cur      = mul_mat_f32_exact(ctx, trans_UT[il], c_cur); // [n_embd, n_tokens]
    ggml_tensor * h_orth        = ggml_sub(ctx, cur, proj_cur);
    ggml_tensor * h_orth_norm   = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, h_orth)), 1e-12f, 1e30f));
    ggml_tensor * c_safe_sq     = ggml_sum_rows(ctx, ggml_sqr(ctx, c_safe));
    ggml_tensor * rem_norm      = ggml_sqrt(ctx, ggml_relu(ctx, ggml_sub(ctx, norm2, c_safe_sq)));
    ggml_tensor * orth_scale    = ggml_div(ctx, rem_norm, h_orth_norm);

    ggml_tensor * proj_safe     = mul_mat_f32_exact(ctx, trans_UT[il], c_safe);
    ggml_tensor * moved         = ggml_add(ctx, ggml_mul(ctx, h_orth, ggml_repeat(ctx, orth_scale, h_orth)), proj_safe);
    ggml_tensor * R_mov         = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, moved)), 1e-16f, 1e30f));
    moved = ggml_mul(ctx, moved, ggml_repeat(ctx, ggml_div(ctx, R_orig, R_mov), moved));

    if (skip_bos && has_pos0 && cur->ne[1] > 1) {
        ggml_tensor * head0 = ggml_view_2d(ctx, cur,   n_embd, 1,            cur->nb[1],   0);
        ggml_tensor * tail  = ggml_view_2d(ctx, moved, n_embd, cur->ne[1]-1, moved->nb[1], moved->nb[1]);
        moved = ggml_concat(ctx, head0, tail, 1);
    }

    return moved;
}

bool llama_adapter_cvec::init_transplant(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(trans_U.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ 4 * hparams.n_layer() * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);
            return ctx;
        }
        return it->second;
    };

    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_context * ctx = ctx_for_buft(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for transplant\n", __func__);
            return false;
        }
        trans_U.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd, 2));
        trans_UT.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, hparams.n_embd));
        trans_donor.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2));
        trans_par.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
    }
    trans_flags.assign(hparams.n_layer(), 0);

    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for transplant\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::set_transplant(
        const llama_model & model,
        int32_t il,
        const float * U2,
        const float * donor_coords,
        int32_t n_embd,
        float max_cap_frac,
        bool skip_bos,
        bool & changed) {
    const auto & hparams = model.hparams;
    changed = false;

    if (il < 0 || il >= (int32_t) hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: layer %d is out of range\n", __func__, il);
        return false;
    }

    if (U2 == nullptr || donor_coords == nullptr) {
        if ((size_t) il < trans_flags.size() && trans_flags[il] != 0) {
            trans_flags[il] = 0;
            changed = true;
        }
        return true;
    }

    if (n_embd != (int32_t) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: transplant n_embd (%d) != model (%u)\n", __func__, n_embd, hparams.n_embd);
        return false;
    }

    std::vector<double> u0((size_t) n_embd), u1((size_t) n_embd);
    double n0 = 0.0;
    for (int32_t d = 0; d < n_embd; ++d) {
        u0[(size_t) d] = (double) U2[d];
        u1[(size_t) d] = (double) U2[n_embd + d];
        n0 += u0[(size_t) d] * u0[(size_t) d];
    }
    n0 = std::sqrt(std::max(n0, 0.0));
    if (n0 <= 1e-8) {
        return false;
    }
    for (double & x : u0) x /= n0;
    double c01 = 0.0;
    for (int32_t d = 0; d < n_embd; ++d) c01 += u1[(size_t) d] * u0[(size_t) d];
    double n1 = 0.0;
    for (int32_t d = 0; d < n_embd; ++d) {
        u1[(size_t) d] -= c01 * u0[(size_t) d];
        n1 += u1[(size_t) d] * u1[(size_t) d];
    }
    n1 = std::sqrt(std::max(n1, 0.0));
    if (n1 <= 1e-8) {
        return false;
    }
    for (double & x : u1) x /= n1;

    if (trans_U.empty() && !init_transplant(model)) {
        return false;
    }

    std::vector<float> U_f((size_t) 2 * (size_t) n_embd);
    std::vector<float> UT_f((size_t) n_embd * 2);
    for (int32_t d = 0; d < n_embd; ++d) {
        U_f[(size_t) d]                 = (float) u0[(size_t) d];
        U_f[(size_t) n_embd + d]        = (float) u1[(size_t) d];
        UT_f[(size_t) d * 2 + 0]        = (float) u0[(size_t) d];
        UT_f[(size_t) d * 2 + 1]        = (float) u1[(size_t) d];
    }
    const float cap_f = std::clamp(max_cap_frac, 0.05f, 0.999f);
    ggml_backend_tensor_set(trans_U[il],     U_f.data(),   0, U_f.size() * sizeof(float));
    ggml_backend_tensor_set(trans_UT[il],    UT_f.data(),  0, UT_f.size() * sizeof(float));
    ggml_backend_tensor_set(trans_donor[il], donor_coords, 0, 2 * sizeof(float));
    ggml_backend_tensor_set(trans_par[il],   &cap_f,       0, sizeof(float));

    const uint8_t flg = 1u | (skip_bos ? 2u : 0u);
    if (trans_flags[il] != flg) {
        trans_flags[il] = flg;
        changed         = true;
    }

    return true;
}

bool llama_adapter_cvec::clear_transplant() {
    bool any = false;
    for (size_t il = 0; il < trans_flags.size(); il++) {
        any = any || (trans_flags[il] != 0);
        trans_flags[il] = 0;
    }
    return any;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
