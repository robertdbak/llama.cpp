#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

enum class llama_npz_kind {
    UNKNOWN = 0,
    EQ1_GLASSES,
    PONTRYAGIN_ATLAS,
    OBSERVER_BUNDLE,
    DIRECTION_BANK,
    STANCE_BANK,
    DIAL_BANK,
    STATE_BUS,
    MULTIOBSERVER_CALCULUS,
    CARTO_SPACE,
    CARTO_LENS,
    RAW_VECTORS,
};

struct llama_npz_apply_params {
    std::string model_name;                       // observer / port / carto model alias (empty = auto-match by name/desc or n_embd)
    std::string mode = "auto";                    // "auto" | "cayley" | "transplant" | "scrub" | "denoise" | "ot" | "tunnel" | "cvec"
    int32_t     layer = -1;                       // target layer (-1 = auto from SpaceCard / ~60% depth; -2 = all layers for lens scrub)
    float       strength = 1.0f;                  // global multiplier, Cayley tangent t, or denoise alpha
    float       band = 0.0f;                      // deadband fraction for tunnel / ot
    float       max_cap_frac = 0.95f;             // sphere cap fraction for geodesic 2D subspace transplant
    bool        skip_bos = true;                  // leave sequence position 0 untouched in subspace / cayley / transplant ops
    bool        preserve_norm = false;            // preserve ||h||_2 in subspace ops
    bool        allow_unsafe_linear = false;      // override SpaceCard forbidden_actions guardrail for linear_add / cvec
    std::vector<float> packet_2d;                 // optional 2D donor packet [cx, cy] for geodesic transplant
    std::vector<std::pair<std::string, float>> steer; // named dials / stances / directions / gauges / bus coords
    std::vector<std::string> pins;                // invariant dial / stance / direction names
};

struct llama_npz_bundle {
    struct impl;
    std::unique_ptr<impl> pimpl;

    llama_npz_bundle();
    ~llama_npz_bundle();
    llama_npz_bundle(llama_npz_bundle &&) noexcept;
    llama_npz_bundle & operator=(llama_npz_bundle &&) noexcept;

    static std::unique_ptr<llama_npz_bundle> load_from_file(const std::string & path, std::string * err = nullptr);
    static std::unique_ptr<llama_npz_bundle> load_from_memory(const uint8_t * data, size_t size, std::string * err = nullptr);

    llama_npz_kind kind() const;
    std::string    kind_name() const;
    std::string    summary_json() const;

    // Layers required by `read_json` (0-based llama.cpp block indices).
    std::vector<int32_t> required_read_layers(int32_t model_n_layer = 0, int32_t default_layer = -1) const;

    // Apply calibrated Cayley / transplant / subspace / OT / tunnel / control-vector operators to `ctx`.
    bool apply_to_context(
            llama_context * ctx,
            const llama_npz_apply_params & params,
            std::string * err = nullptr) const;

    // Extract an additive per-layer buffer (size = n_layer_used * n_embd, starting from layer 1 at [0])
    // compatible with `common_control_vector_load` (`path.npz` or `path.npz#axis_name`).
    bool extract_cvec_data(
            int32_t n_layer,
            const std::string & selector,
            float strength,
            int32_t & out_n_embd,
            std::vector<float> & out_data,
            std::string * err = nullptr) const;

    // Read telemetry JSON from per-layer hidden-state vectors `{layer_idx: float[n_embd]}` (last or pooled token).
    std::string read_json(
            const std::map<int32_t, std::vector<float>> & layer_states,
            const std::string & model_selector = "",
            int32_t default_layer = -1) const;

    // Encode `[n_rows, n_embd]` hidden states into shared K-dim coordinates
    // (`CARTO_SPACE` 2D Stiefel chart, `PONTRYAGIN_ATLAS` symplectic hub, `Eq1ExternalGlassesBank`, or `StateBus`).
    int32_t encode_shared(
            const std::string & model_selector,
            const float * h,
            int32_t n_rows,
            int32_t n_embd,
            std::vector<float> & out_s,
            std::string * err = nullptr) const;

    // Translate hidden states `[n_rows, src_embd]` from `src_model` into `dst_model` `[n_rows, dst_embd]`.
    int32_t translate_state(
            const std::string & src_model,
            const std::string & dst_model,
            const float * h_src,
            int32_t n_rows,
            int32_t src_embd,
            bool as_delta,
            std::vector<float> & out_h_dst,
            std::string * err = nullptr) const;
};

// Helper: return true if `spec` points to a `.npz` file (optionally followed by `#selector`).
bool llama_npz_is_npz_spec(const std::string & spec, std::string * out_path = nullptr, std::string * out_selector = nullptr);

// Parse `"name1:val1,name2:val2"` into `(name, float)` pairs.
bool llama_npz_parse_steer_spec(const std::string & spec, std::vector<std::pair<std::string, float>> & out, std::string * err = nullptr);
