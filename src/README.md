### Module Contracts at a Glance

* **`src/common/lut.py`**
   * **`MockStepLatencyLUT`:** Idealized step function ($L(w) = \text{base\_overhead} + \lceil w / T \rceil \cdot \text{tile\_cost}$) defaulting to `tile_step=16` so Track B can develop and test trophic dynamics before real profiling finishes.
   * **`JSONLatencyLUT` & `PairLatencyTable`:** Stores measured pairwise latencies (`(layer_id, out_ch, next_in_ch) -> ms`) in either coupled 1D or decoupled 2D grids with `ceil`, `nearest`, or `linear`/bilinear lookup modes, plus `estimate_network_latency(...)` for instantaneous Phase 1 fitness scoring.
   * **`compute_tile_costs(...)`:** Implements the shared tile-based metabolic cost ($m_i$) from Section 10 / Figure 14—ranks alive channels by descending abundance, packs them into tiles of size `tile_step`, charges each tile's marginal latency split across its occupants (normalized over active tiles by default), and returns `0.0` for dead channels.
   * **`save_lut` / `load_lut`:** Human-readable JSON round-trip with hardware/runtime metadata (`device_name`, `runtime`, `precision`, `tile_step`, `unit="ms"`).


* **`src/common/depgraph.py`**
   * **`C2f_v2` & `replace_c2f_with_c2f_v2(...)`:** Splits YOLOv8's `C2f` projection (`cv1` + `chunk(2, 1)`) into two independent projections (`cv0` and `cv1`) with exact weight/BatchNorm transfer, avoiding the split-tracing issue in `torch-pruning`.
   * **`build_depgraph(...)` & `DepGraphGroupMap`:** Wraps `torch_pruning.DependencyGraph().build_dependency(...)` with AutoGrad temporarily enabled, automatically ignores the `Detect` head's final `cv2`/`cv3` projections and `DFL` layer (plus any non-depthwise grouped convolutions), tags each group with its YOLO partition (`backbone`, `neck`, or `head`), and records coupled `member_names` alongside downstream `next_layer_names`.
   * **`save_group_map` / `load_group_map`:** Serializes the deterministic `group_id` map to JSON so both tracks share identical IDs.


* **`src/common/pruning.py`**
  * **`PruningMask`:** Strict convention across the entire repo—`True = ALIVE (keep)`, `False = DEAD (prune)`. Includes `validate(group_map, min_channels=1)`, `is_degenerate(...)` (for fast-discarding empty or unpruned genomes during evolution), `to_prune_indices`, `to_keep_indices`, `channel_sparsity`, and `to_json` / `from_json`. 
  * **`ChannelMaskHookManager`:** Context-managed, non-in-place forward hooks (`out * mask`) for Phase 1 soft masking without reshaping matrices or breaking autograd.
  * **`apply_physical_pruning(...)`:** Clones the dense model, ensures `C2f_v2` patching, runs `dg.get_pruning_group(...)`, `dg.check_pruning_group(...)`, and `tp_group.prune()` sequentially per group, and runs a dummy forward pass (`verify_forward=True`) to catch shape mismatches immediately.
  * **`compute_model_stats` & `save_pruned_checkpoint` / `load_pruned_checkpoint`:** Saves full pruned model objects (not `state_dict`) and loads with `weights_only=False` for PyTorch 2.6+ compatibility.



### Quick Notes Before You Run It

* **Minor import note:** `classify_module_partition` and `infer_yolo_partition_boundaries` are defined in `src/common/depgraph.py` and are **not** re-exported in `src/common/__init__.py`. Import them directly from `src.common.depgraph` (or add those two names to `__init__.py` if you prefer top-level imports).
* **Unit test status:** During generation, the automated test script stopped at that `classify_module_partition` import from `src.common` before reaching the remaining assertions, and `torch-pruning` / `ultralytics` are not installed in this sandbox environment. Run a quick verification script in your Colab/local environment after installing dependencies (especially `build_depgraph` and `apply_physical_pruning` on `yolov8n.pt` / `yolov8s.pt`).
* **Soft-masking nuance:** `ChannelMaskHookManager` currently attaches hooks to `Conv2d`/`Linear` outputs directly, which zeros the conv output *before* `BatchNorm2d` bias adds back in. For exact zeroed activations during Phase 1 fine-tuning, Track B should either also mask the paired `BatchNorm2d` output (when present) or compute activations/gradients from the post-activation/hooked outputs consistently.
