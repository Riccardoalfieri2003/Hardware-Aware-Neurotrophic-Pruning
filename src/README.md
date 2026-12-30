### Module Contracts at a Glance

* **`src/common/lut.py`**
   * **`MockStepLatencyLUT`:** Idealized step function ($L(w) = \text{base\_overhead} + \lceil w / T \rceil \cdot \text{tile\_cost}$) defaulting to `tile_step=16` for synthetic testing.
   * **`PerConvLatencyLUT` & `ConvLatencyTable` (schema `2.0`):** Per-convolution latency LUT (`(conv_name, in_ch, out_ch) -> ms`) with `aligned_aware` lookup so misaligned CPU widths preserve their real latency penalty. Uses `group_map.conv_widths(...)` for double-count-free `estimate_network_latency(...)` and `bind_group_map(...)` for group-level queries.
   * **`compute_tile_costs(...)`:** Shared tile-based metabolic cost ($m_i$) evaluated at each tile's actual width `end` (no artificial step bias on linear curves), returning `0.0` for dead channels.
   * **`save_lut` / `load_lut`:** Human-readable JSON round-trip supporting `MockStepLatencyLUT`, `PerConvLatencyLUT`, and legacy `JSONLatencyLUT`.

* **`src/hardware/`** *(Person A)*: `runtime.py` (ONNX Runtime, OpenVINO, TensorRT FP16 backends + `ConvSpec`), `steps.py` (randomized multi-round step sweep & detector), `lut_profiler.py` (`profile_per_conv_lut` with op deduplication + `validate_lut_against_network`).

* **`src/baselines/`** *(Person A)*: Engineering baselines returning validated `PruningMask`s with configurable `align_to` (`1` unrounded or `8` aligned): `dense_baseline_mask`, `uniform_taylor_mask`, `network_slimming_mask` (+ `bn_l1_regularization_loss`), and `fpgm_mask`.


* **`src/common/depgraph.py`**: `prepare_model` (dense model with `C2f` -> `C2f_v2`), `build_depgraph` / `DepGraphGroupMap` (groups tagged `backbone` / `neck` / `head`, JSON save/load). `conv_widths(alive_counts)` gives `(in_ch, out_ch)` of every convolution once pruned, for the per-convolution LUT. The final `Detect` convs and DFL are never pruned.

* **`src/common/pruning.py`**: `PruningMask` (`True` = keep), `ChannelMaskHookManager` (soft masks that stay synchronized across `deepcopy` and cast device/dtype locally without mutating the shared dict), `apply_physical_pruning`, model stats, checkpoint I/O.

* **`src/common/data.py`**: Deterministic PASCAL VOC 3-way split helpers (`prepare_voc_splits`, `stratified_train_control_split`, `verify_disjoint_splits`, `write_voc_yamls`) invoked via `scripts/prepare_voc_splits.py`.

* **`src/common/trainer.py`**: `trainer_for(model)` fine-tunes a pruned model without Ultralytics rebuilding the dense one.

See `ARCHITECTURE.md` section 4 for the contracts.

### Running the tests
```bash
pip install -r requirements.txt
pytest tests/                        # yolov8n + yolov8s, CPU
pytest tests/ --device cuda          # on GPU
pytest tests/ --run-slow --imgsz 640 # also val / ONNX export / 1-epoch training on coco8
```
Other options: `--models yolov8n`, `--imgsz 320`. Weights and coco8 are downloaded on first use.
