# ARCHITECTURE.md — Technical Specification

This document is the single source of truth for the repository layout, mathematical formulation, and Python interface contracts.

## 1. Repository Layout
```text
bio-pruning-yolo/
├── AGENTS.md                # Repo constitution & agent workflow
├── CLAUDE.md                # Pointer to AGENTS.md
├── PLAN.md                  # Phase-by-phase checklist & decision gates
├── ARCHITECTURE.md          # This file: math specs & interface contracts
├── PROGRESS.md              # Session-by-session log
├── EXPERIMENTS.md           # Results & ablation tracking tables
├── configs/                 # YAML configs (splits, evolution, fine-tuning)
├── notebooks/               # Thin Colab/VS Code launchers only
├── src/
│   ├── common/              # Shared: lut.py, depgraph.py, pruning.py, data.py
│   ├── hardware/            # Person A: profiling, export, benchmarking
│   ├── baselines/           # Person A: Dense, Taylor, Slimming, FPGM, Knapsack
│   ├── dynamics/            # Person B: Lotka-Volterra, Taylor EMA, correlations
│   └── evolution/           # Person B: NSGA-II, 3-species Co-evo, GA-on-widths
├── scripts/                 # CLI entry points
├── tests/                   # Unit tests (pytest)
└── artifacts/               # Committed JSON/CSV tables (LUTs, group_map)
```

## 2. Mathematical Formulation (Trophic Lotka-Volterra Dynamics — v2)
All updates occur per layer (or per `DepGraph` dependency group) every $S$ fine-tuning steps. Cost acts on two clocks: during development each channel only feels its local tile cost, while full-network latency enters evolutionary fitness so evolution learns per-species metabolic pressure ($\kappa$ for `backbone`, `neck`, `head`).

1. **Utility & Layer Trophic Support (Taylor EMA):**
   $$I_i \approx \left| \sum_{\text{positions}} \frac{\partial \mathcal{L}}{\partial a_i} \cdot a_i \right|$$
   $$u_i \leftarrow \beta \, u_i + (1 - \beta) \, I_i, \qquad \tilde{u}_i = \frac{u_i}{\text{mean}_{j \in \text{alive}}(u_j)}$$
   Each layer (or `DepGraph` group) $L$ also receives a fixed trophic support factor $s_L$, equal to its mean Taylor importance divided by the geometric mean across all layers. $s_L$ is measured **once on the dense network**, so channel deaths in one layer do not shift support for other layers. Effective utility is $s_L^{\gamma} \, \tilde{u}_i$ (with $\gamma = 0$ recovering isolated per-layer ecosystems).

2. **Niche Overlap (Bias-Corrected Activation Correlation):**
   Let $\rho_{ij}$ be the EMA Pearson correlation between activations of channels $i$ and $j$, initialized at zero. At update $t \ge 1$, bias correction removes startup shrinkage:
   $$\hat{\rho}_{ij} = \frac{\rho_{ij}}{1 - \beta^t}, \qquad \alpha_{ij} = \lambda \, |\hat{\rho}_{ij}|^p \quad (i \neq j), \qquad \alpha_{ii} = 1$$
   Default starting selectivity is $p = 2$ (at $p = 1$, many weak correlations can collapse useful channels).

3. **Shared Tile-Based Metabolic Cost ($m_i$):**
   - Sort alive channels by current abundance $N_i$ (descending).
   - Assign channels into tiles of size $T$ (measured in Gate 1, default working value $T = 16$).
   - Each tile's marginal latency cost is read from the LUT across the convolutions affected by the group, and split equally among the channels occupying that tile.
   - `compute_tile_costs(..., normalize_by="alive")` returns $m_i$ normalized to sum to 1 over alive channels (0 for dead channels). Inside `src/dynamics/`, $m_i$ is multiplied by $n_{\text{alive}}$ so the **mean cost over alive channels is 1**, keeping $\kappa$ scale-invariant across layer widths (64–512 channels).

4. **Growth Rate & Ricker (Exponential) Lotka-Volterra Update:**
   $$r_i = s_L^{\gamma} \, \tilde{u}_i - \kappa \, n_{\text{alive}} \, m_i$$
   $$\eta_t = \eta_0 \cdot d^{\lfloor t / S \rfloor}$$
   $$N_i \leftarrow \max\left(N_i \exp\left(\text{clip}\left[\eta_t \left(r_i - \sum_j \alpha_{ij} N_j\right)\right]\right), \, 10^{-6}\right)$$
   The exponential (Ricker) form with clamped exponent guarantees $N_i > 0$, prevents overflow, and avoids simultaneous layer-wide collapse.

5. **Apoptosis (Soft Masking):**
   If $N_i < \theta$ for $k$ consecutive updates, channel $i$ is marked dead (masked to zero; $N_i = 0$ thereafter). Physical removal via `torch-pruning` occurs at the end of development.

## 3. Genome Representation (19 Genes)
- **Per-species genes (5 genes $\times$ 3 species: `backbone`, `neck`, `head` = 15 genes):**
  - $\lambda \in [0, 2]$ (competition strength)
  - $p \in [1, 4]$ (niche selectivity; default starting point $p = 2$)
  - $\kappa \in [0, 0.5]$ (metabolic cost weight; upper bound reduced because $\kappa = 1$ nearly empties layers under mean-1 cost scaling)
  - $\theta \in [0, 0.5]$ (apoptosis threshold)
  - $k \in [1, 10]$ (consecutive steps below threshold, integer)
- **Global genes (4 genes):**
  - $\beta \in [0.8, 0.99]$ (EMA memory)
  - $\eta_0$ (initial step size)
  - $d \in (0, 1]$ (decay factor)
  - $\gamma \ge 0$ (layer trophic support exponent; $\gamma = 0$ disables cross-layer support; upper bound to be refined from real YOLO $s_L$ spread)

## 4. Shared Interface Contracts (`src/common/`)

### `src/common/lut.py`
- **Base & mock contract:**
  ```python
  class LatencyLUT:
      def get_pair_latency(self, layer_id: str, out_ch: int, next_in_ch: int | None = None) -> float: ...
      def estimate_network_latency(self, group_widths: Mapping[str, int], ...) -> float: ...
  ```
  `MockStepLatencyLUT(tile_step=16)` remains available for synthetic testing and development without hardware.
- **Per-convolution LUT (`PerConvLatencyLUT`, `ConvLatencyTable`, schema `2.0`):**
  - Indexed per individual convolution as `(conv_name, in_ch, out_ch) -> ms` (profiled and cached/deduplicated by unique conv signature `(in_ch, out_ch, k, s, H, W)`). Whole-network latency `estimate_network_latency(alive_counts, group_map)` calls `group_map.conv_widths(alive_counts)` and sums individual conv latencies, eliminating intermediate-layer double-counting and handling `Concat` inputs accurately.
  - Calling `lut.bind_group_map(group_map)` enables per-group local latency queries (`get_pair_latency(group_id, width)`) over a group's `member_names` + `next_layer_names`, so `TrophicLayer` and `compute_tile_costs` work transparently with real per-conv LUTs.
  - **Why `aligned_aware` lookup + misaligned probes:** Gate 1 measurements on CPU ONNX Runtime showed that misaligned widths (not multiples of $T=8$) are often *slower* than larger aligned widths (e.g., 57 ch > 64 ch). Storing both multiples of $T$ and misaligned (`+1`) probes with `aligned_aware` lookup (snapping misaligned queries to misaligned probes rather than `ceil`-snapping to a faster aligned width) ensures evolution and the dynamics see the real misalignment penalty.
- **`compute_tile_costs(..., normalize_by="alive")`:**
  - Evaluates each tile's marginal latency at its **actual width** `end = min(start + tile_step, k_alive)` rather than `(tile_i + 1) * tile_step`. This is identical on `MockStepLatencyLUT` while removing artificial step bias on linear curves (essential for an unbiased D3 ablation). Still rescaled by $n_{\text{alive}}$ inside `src/dynamics/`.
- `save_lut` / `load_lut`: JSON round-trip auto-detecting `MockStepLatencyLUT`, `PerConvLatencyLUT`, and legacy `JSONLatencyLUT`.

### `src/hardware/` *(Person A)*
- `runtime.py`: `ConvSpec`, fused `Conv+BN+SiLU` block builder, ONNX exporter, `extract_conv_specs`, and unified backends (`ONNXRuntimeBackend`, `OpenVINOBackend`, `TensorRTBackend`).
- `steps.py`: Multi-round randomized channel step sweep (`sweep_conv_channels`) and Gate 1 step detector (`detect_latency_steps`).
- `lut_profiler.py`: Per-convolution LUT profiler (`profile_per_conv_lut`) with operator-signature deduplication, aligned + misaligned width grids, and randomized multi-round timing, plus whole-network validation (`validate_lut_against_network`).

### `src/baselines/` *(Person A)*
- All baselines return validated `PruningMask` objects compatible with `apply_physical_pruning`, `ChannelMaskHookManager`, and the shared Phase 2 fine-tuning script, and accept `align_to` (`1` for unrounded, `8` / $T$ for aligned rounding so comparisons against our method are fair per `NOTE_phase1.md`):
  - `dense_baseline_mask` (`dense.py`)
  - `uniform_taylor_mask` (`taylor.py`, consumes the same Taylor importance as `src/dynamics/signals.py`)
  - `network_slimming_mask`, `bn_scale_scores`, `bn_l1_regularization_loss` (`slimming.py`)
  - `fpgm_mask`, `fpgm_scores` (`fpgm.py`)

### `src/common/depgraph.py`
- `prepare_model(model)`: float copy of the dense detector with `C2f` replaced by `C2f_v2`. **Always start from this**, so module names match across group map, masks and pruning.
- `build_depgraph(model, example_inputs) -> (DepGraphGroupMap, dg)`; `save_group_map` / `load_group_map` (files `artifacts/group_map_<model>_nc<classes>.json`, written by `scripts/export_group_map.py`):
```json
{
  "schema_version": "1.1",
  "dense_conv_widths": {"model.4.cv1.conv": [64, 32]},
  "groups": [
    {
      "group_id": "model.4.cv1.conv",
      "partition": "backbone",
      "num_channels": 32,
      "member_names": ["model.4.cv1.conv", "model.4.m.0.cv2.conv", "model.4.m.1.cv2.conv"],
      "next_layer_names": ["model.4.m.0.cv1.conv", "model.4.m.1.cv1.conv", "model.4.cv2.conv"],
      "inputs_per_channel": {"model.4.m.0.cv1.conv": 1, "model.4.m.1.cv1.conv": 1, "model.4.cv2.conv": 2}
    }
  ]
}
```
(abridged). `group_id` is the group's first layer in model order. The map depends on model size **and class count** (the head widths change), so build it on the dense model already adapted to the dataset.
- `group_map.conv_widths(mask.alive_counts()) -> {conv_name: (in_ch, out_ch)}`: widths of every convolution of the pruned network without building it, i.e. the keys of the per-convolution LUT. `inputs_per_channel` is needed because a group can enter the same concatenation more than once.

### `src/common/pruning.py`
- **Mask format:** `PruningMask`, `group_id -> 1D bool numpy array` of shape `(num_channels,)`; `True` = alive, `False` = dead.
- `ChannelMaskHookManager(model, group_map)`: soft masks for Phase 1. Zeroes the BatchNorm output of each member, so outputs equal those of the physically pruned network. `_MaskHook.__deepcopy__` shares the live mask dictionary across Ultralytics `get_model()` and EMA copies, casting device/dtype locally in `__call__` without mutating the shared dict so later `update_mask` / `update_all` calls stay synchronized safely across AMP/FP32 copies.
- `apply_physical_pruning(model, group_map, mask, example_inputs)`: permanent removal via `torch-pruning`.
- `save_pruned_checkpoint` / `load_pruned_checkpoint`, `compute_model_stats`.

### `src/common/data.py`
- Deterministic PASCAL VOC 2007+2012 3-way split utilities (`prepare_voc_splits`, `stratified_train_control_split`, `verify_disjoint_splits`, `write_split_lists`, `write_voc_yamls`) invoked via `scripts/prepare_voc_splits.py`.
- Writes portable relative lists under `configs/splits/`, Ultralytics `./` lists inside the VOC root, `configs/voc_search.yaml` (Phase 1: `train_search` + ~800 stratified `control`, seed `42`), and `configs/voc_final.yaml` (Phase 2: full 16,551 train + 4,952 official val).

### `src/common/trainer.py`
- `trainer_for(model)`: Ultralytics trainer class that keeps a pruned architecture. **Do not call `YOLO(...).train()` on a pruned model**: it rebuilds the dense network from YAML.
- **Workflow invariant:** All core logic lives in `src/*.py` and `scripts/*.py`; `notebooks/*.ipynb` are thin launchers only (identical workflow across local GeForce and VS Code + Colab GPU).
