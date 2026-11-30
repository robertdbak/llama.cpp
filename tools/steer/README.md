# `steer-geom` — Native Pickle-Free `.npz` & `.carto.npz` Geometric Steering for `llama.cpp`

`steer-geom` extends `llama.cpp` (`libllama`, `llama-common`, `llama-cli`, `llama-server`, `llama-perplexity`, `llama-completion`, `llama-bench`, and `libsteer.so`) with native C++17 / CUDA support for `llm-cartography`, `observer-llm`, `statedrive`, and `multiobserver`:

1. **`CartoSpace` (`*.carto.npz`, `carto.space.v1`) & `CartoLens` (`*_live_lens.npz`)**:
   - **Exact rational `SO(2)` / multi-plane `SO(r)` Stiefel Cayley steering (`--npz-mode cayley`)**: rotates inside calibrated 2D Stiefel subspaces (`0.0%` residual norm drift, skipping `<bos>`) while enforcing `SpaceCard` `forbidden_actions` guardrails against off-manifold `linear_add` hollow-shell blowup.
   - **Geodesic `SO(3) \subset SO(D)` 2D subspace transplant (`--npz-mode transplant --npz-packet CX,CY`)**: transplants donor 2D coordinates across architectures while preserving exact per-token hypersphere norm.
   - **All-layer `L0 .. L_max` Cartography capture, GPU embedding-injection JVP (`steer_decode_embd`), and Geva FFN neuron vocabulary readout (`steer_ffn_*` / `steer_neuron_vocab_logits`)**: powers full `LLMCartography` GGUF alignment scanning, Pontryagin co-state horizons, bimodal speaker attribution, epistemic gating, and live neuron attribution.
2. **`PontryaginTransverseAtlas` (`*_atlas.npz`) & `Eq1ExternalGlassesBank` (`*_glasses.npz`)**:
   - Live residual drift scrubbing (`--npz-mode scrub`), solo denoising (`--npz-mode denoise`), and nonlinear symplectic implicit-midpoint ODE `encode_shared` / `translate_state`.
3. **`MultiObserverBundle`, `DirectionBank`, `StanceBank`, `DialBank`, `StateBus` & `MultiObserverCalculus`**:
   - Multi-layer dial & manifold chart steering (`--npz-steer`, `--npz-pin`) via `ot`, `tunnel`, or `cvec`, plus live `steer_npz_read_json` telemetry.
