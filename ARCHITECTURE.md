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

## 2. Mathematical Formulation (Trophic Lotka-Volterra Dynamics)
All updates occur per layer (or per `DepGraph` dependency group) every $S$ fine-tuning steps.

1. **Utility (Trophic Signal — Taylor EMA):**
   $$I_i \approx \left| \sum_{\text{positions}} \frac{\partial \mathcal{L}}{\partial a_i} \cdot a_i \right|$$
   $$u_i \leftarrow \beta \, u_i + (1 - \beta) \, I_i, \qquad \tilde{u}_i = \frac{u_i}{\text{mean}_{j \in \text{alive}}(u_j)}$$

2. **Niche Overlap (Activation Correlation):**
   Let $\rho_{ij}$ be the EMA Pearson correlation between activations of channels $i$ and $j$:
   $$\alpha_{ij} = \lambda \, |\rho_{ij}|^p \quad (i \neq j), \qquad \alpha_{ii} = 1$$

3. **Shared Tile-Based Metabolic Cost ($m_i$):**
   - Sort alive channels by current abundance $N_i$ (descending).
   - Assign channels into tiles of size $T$ (measured in Gate 1, default working value $T = 16$).
   - Each tile's latency cost is the marginal pairwise latency added to layer $l$ (output) and layer $l+1$ (input), read from the LUT.
   - Each channel in a tile pays $\frac{\text{tile\_cost}}{\text{channels\_in\_tile}}$, normalized as a fraction of the layer-pair latency.

4. **Growth Rate & Lotka-Volterra Update:**
   $$r_i = \tilde{u}_i - \kappa \, m_i$$
   $$\eta_t = \eta_0 \cdot d^{\lfloor t / S \rfloor}$$
   $$N_i \leftarrow \max\left(N_i + \eta_t \, N_i \left(r_i - \sum_j \alpha_{ij} N_j\right), \, 10^{-6}\right)$$

5. **Apoptosis (Soft Masking):**
   If $N_i < \theta$ for $k$ consecutive updates, channel $i$ is marked dead (masked to zero; $N_i = 0$ thereafter). Physical removal via `torch-pruning` occurs at the end of development.

## 3. Genome Representation (~18 Genes)
- **Per-species genes (5 genes $\times$ 3 species: `backbone`, `neck`, `head`):**
  - $\lambda \in [0, 2]$ (competition strength)
  - $p \in [1, 4]$ (niche selectivity)
  - $\kappa \ge 0$ (metabolic cost weight)
  - $\theta \in [0, 0.5]$ (apoptosis threshold)
  - $k \in [1, 10]$ (consecutive steps below threshold, integer)
- **Global genes (3 genes):**
  - $\beta \in [0.8, 0.99]$ (EMA memory)
  - $\eta_0$ (initial step size)
  - $d \in (0, 1]$ (decay factor)

## 4. Shared Interface Contracts (`src/common/`)

### `src/common/lut.py`
```python
class LatencyLUT:
    def get_pair_latency(self, layer_id: str, out_ch: int, next_in_ch: int) -> float:
        """Returns measured latency in milliseconds for the (layer_id, next) pair."""
        ...
```
*Note: Must include a `MockStepLUT(tile_size=16)` subclass implementing the same interface so Person B can develop before real profiling finishes.*

*The mock is `MockStepLatencyLUT(tile_step=16)` and implements the same interface, so Person B can develop before real profiling finishes. Also here: `compute_tile_costs(...)` ($m_i$), `save_lut` / `load_lut`.*

### `src/common/depgraph.py`
- `prepare_model(model)`: float copy of the dense detector with `C2f` replaced by `C2f_v2`. **Always start from this**, so module names match across group map, masks and pruning.
- `build_depgraph(model, example_inputs) -> (DepGraphGroupMap, dg)`; `save_group_map` / `load_group_map` (e.g. `artifacts/group_map.json`):
```json
{
  "schema_version": "1.0",
  "groups": [
    {
      "group_id": "model.4.cv1.conv",
      "partition": "backbone",
      "num_channels": 32,
      "member_names": ["model.4.cv1.conv", "model.4.m.0.cv2.conv", "model.4.m.1.cv2.conv"],
      "next_layer_names": ["model.4.m.0.cv1.conv", "model.4.m.1.cv1.conv", "model.4.cv2.conv"]
    }
  ]
}
```
(abridged). `group_id` is the group's first layer in model order. The map depends on model size **and class count** (the head widths change), so build it on the dense model already adapted to the dataset.

### `src/common/pruning.py`
- **Mask format:** `PruningMask`, `group_id -> 1D bool numpy array` of shape `(num_channels,)`; `True` = alive, `False` = dead.
- `ChannelMaskHookManager(model, group_map)`: soft masks for Phase 1. Zeroes the BatchNorm output of each member, so outputs equal those of the physically pruned network.
- `apply_physical_pruning(model, group_map, mask, example_inputs)`: permanent removal via `torch-pruning`.
- `save_pruned_checkpoint` / `load_pruned_checkpoint`, `compute_model_stats`.

### `src/common/trainer.py`
- `trainer_for(model)`: Ultralytics trainer class that keeps a pruned architecture. **Do not call `YOLO(...).train()` on a pruned model**: it rebuilds the dense network from YAML.
