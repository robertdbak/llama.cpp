#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;

    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il, bool has_pos0 = false) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

    bool set_tunnel(
            const llama_model & model,
            int32_t il,
            const float * dir,
            int32_t n_embd,
            float target,
            float cap,
            float tol,
            bool & changed);

    bool clear_tunnel();

    bool set_ot(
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
            bool & changed);

    bool clear_ot();

    bool set_subspace(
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
            bool & changed);

    bool clear_subspace();

    bool set_cayley(
            const llama_model & model,
            int32_t il,
            int32_t n_planes,
            const float * planes,
            const float * strengths,
            int32_t n_embd,
            bool skip_bos,
            bool & changed);

    bool clear_cayley();

    bool set_transplant(
            const llama_model & model,
            int32_t il,
            const float * U2,
            const float * donor_coords,
            int32_t n_embd,
            float max_cap_frac,
            bool skip_bos,
            bool & changed);

    bool clear_transplant();

private:
    static constexpr int32_t OT_MAX_K       = 32;
    static constexpr int32_t SUBSPACE_MAX_R = 64;
    static constexpr int32_t CAYLEY_MAX_R   = 32;

    bool init(const llama_model & model);
    bool init_tunnel(const llama_model & model);
    bool init_ot(const llama_model & model);
    bool init_subspace(const llama_model & model);
    bool init_cayley(const llama_model & model);
    bool init_transplant(const llama_model & model);

    ggml_tensor * apply_tunnel(ggml_context * ctx, ggml_tensor * cur, int il) const;
    ggml_tensor * apply_ot(ggml_context * ctx, ggml_tensor * cur, int il) const;
    ggml_tensor * apply_subspace(ggml_context * ctx, ggml_tensor * cur, int il, bool has_pos0) const;
    ggml_tensor * apply_cayley(ggml_context * ctx, ggml_tensor * cur, int il, bool has_pos0) const;
    ggml_tensor * apply_transplant(ggml_context * ctx, ggml_tensor * cur, int il, bool has_pos0) const;

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer

    std::vector<ggml_tensor *> tunnel_dir; // per layer: unit direction [n_embd]
    std::vector<ggml_tensor *> tunnel_par; // per layer: [target, cap, tol]
    std::vector<bool>          tunnel_on;  // per layer

    std::vector<ggml_tensor *> ot_U;      // per layer: [n_embd, OT_MAX_K]
    std::vector<ggml_tensor *> ot_center; // per layer: [OT_MAX_K - 1]
    std::vector<ggml_tensor *> ot_M;      // per layer: [(OT_MAX_K - 1)^2]
    std::vector<ggml_tensor *> ot_par;    // per layer: [target, cap, tol]
    std::vector<int32_t>       ot_k;      // per layer: 0 = off, 1 = rotate only, >1 = cov shape + rotate

    std::vector<ggml_tensor *> sub_mu;    // per layer: [n_embd]
    std::vector<ggml_tensor *> sub_W;     // per layer: [n_embd, SUBSPACE_MAX_R]
    std::vector<ggml_tensor *> sub_A;     // per layer: [SUBSPACE_MAX_R * n_embd]
    std::vector<ggml_tensor *> sub_par;   // per layer: [keep_res, 1 - keep_res, scale]
    std::vector<int32_t>       sub_r;     // per layer: 0 = off, 1..SUBSPACE_MAX_R = active rank
    std::vector<uint8_t>       sub_flags; // per layer: bit0=preserve_norm, bit1=skip_bos, bit2=pure_residual

    std::vector<ggml_tensor *> cayley_Q;     // per layer: [n_embd, CAYLEY_MAX_R]
    std::vector<ggml_tensor *> cayley_A;     // per layer: [CAYLEY_MAX_R * n_embd] = Q @ (M - I_r)
    std::vector<int32_t>       cayley_r;     // per layer: 0 = off, 2..CAYLEY_MAX_R = active rank
    std::vector<uint8_t>       cayley_flags; // per layer: bit0=skip_bos

    std::vector<ggml_tensor *> trans_U;     // per layer: [n_embd, 2]
    std::vector<ggml_tensor *> trans_UT;    // per layer: [2, n_embd]
    std::vector<ggml_tensor *> trans_donor; // per layer: [2]
    std::vector<ggml_tensor *> trans_par;   // per layer: [max_cap_frac]
    std::vector<uint8_t>       trans_flags; // per layer: 0 = off, bit0 = active, bit1 = skip_bos
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;
