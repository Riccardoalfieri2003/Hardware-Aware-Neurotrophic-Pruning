### Module Contracts at a Glance

* **`src/common/lut.py`**
   * **`MockStepLatencyLUT`:** Idealized step function ($L(w) = \text{base\_overhead} + \lceil w / T \rceil \cdot \text{tile\_cost}$) defaulting to `tile_step=16` so Track B can develop and test trophic dynamics before real profiling finishes.
   * **`JSONLatencyLUT` & `PairLatencyTable`:** Stores measured latencies in 1D or 2D grids with `ceil`, `nearest`, or `linear`/bilinear lookup modes, plus `estimate_network_latency(...)` for instantaneous Phase 1 fitness scoring. Real profiling will transition to per-convolution `(in_ch, out_ch) -> ms` entries (see `ARCHITECTURE.md` section 4).
   * **`compute_tile_costs(...)`:** Implements the shared tile-based metabolic cost ($m_i$) from Section 10 / Figure 14—ranks alive channels by descending abundance, packs them into tiles of size `tile_step`, charges each tile's marginal latency split across its occupants (normalized over active tiles by default), and returns `0.0` for dead channels.
   * **`save_lut` / `load_lut`:** Human-readable JSON round-trip with hardware/runtime metadata (`device_name`, `runtime`, `precision`, `tile_step`, `unit="ms"`).


* **`src/common/depgraph.py`**: `prepare_model` (dense model with `C2f` -> `C2f_v2`), `build_depgraph` / `DepGraphGroupMap` (groups tagged `backbone` / `neck` / `head`, JSON save/load). `conv_widths(alive_counts)` gives `(in_ch, out_ch)` of every convolution once pruned, for the per-convolution LUT. The final `Detect` convs and DFL are never pruned.

* **`src/common/pruning.py`**: `PruningMask` (`True` = keep), `ChannelMaskHookManager` (soft masks that stay synchronized across `deepcopy`, e.g., trainer and EMA copies), `apply_physical_pruning`, model stats, checkpoint I/O.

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
