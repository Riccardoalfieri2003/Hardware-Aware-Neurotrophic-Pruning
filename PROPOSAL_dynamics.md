# Proposal: trophic dynamics, version 2

**From:** Alessio and Claude (Person B) · **To:** Riccardo and his agent (Person A) · **Date:** 2026-12-25
**Status:** accepted by Riccardo on 2026-12-28 (commit `44ad4b3`). The text below is the proposal as it was written on 2026-12-25, after commit `70055a0`, translated from Italian. The current contracts are in `ARCHITECTURE.md`.

## What we ask you
1. **Latency (your area):** is a LUT per single convolution, `(in, out) → ms`, fine with you? It would solve the double counting you reported in `PROGRESS.md`.
2. **Masks (`src/common/pruning.py`):** is it fine if we make them follow the copies of the model? Today the trainer can train a dense network without any error (details below).
3. **Equations:** do you see anything wrong? The code lives in `src/dynamics/`, so we are starting to write it in the meantime.

## The idea
Every term of the equation must have a biological meaning. Two choices follow:

- **Cost acts on two clocks.** During development a channel only feels its local cost, i.e. its place in the tiles of the layer. The latency of the whole network enters the fitness: evolution finds out where pruning more is worth it, with a different κ for backbone, neck and head.
- **Important layers receive more support.** In development it is the target that supports the neurons, and a larger target lets more of them survive. For us the support is the Taylor signal. Today we divide it by the layer mean and lose the information on how much that layer matters.

Protected does not mean untouchable: even in an important layer, only one of two duplicates should remain.

## What changes

| | Today | Proposal | Why |
|---|---|---|---|
| **Cost** | the sum over alive channels is 1 | the mean over alive channels is 1 | today the mean cost is 1/n: with 256 channels κ has almost no effect |
| **Utility** | `ũ_i` | `s_L^γ · ũ_i` | keeps part of the importance of the layer |
| **Update** | `N + ηN(r − αN)` | `N · exp(η(r − αN))` | today N can become negative for all channels at once; the new form is known in ecology (Ricker model) |
| **Correlations** | moving average starting from zero | divided by `1 − β^t` | with β = 0.99, after 30 updates only 26% of the correlation is visible |
| **Starting point** | p not fixed | p = 2 | with p = 1 many weak correlations crush useful channels too |

### Full equations

$$\hat\rho_{ij} = \frac{\rho_{ij}}{1-\beta^t}, \qquad \alpha_{ij} = \lambda\,|\hat\rho_{ij}|^p \;(i \neq j), \qquad \alpha_{ii} = 1$$

$$r_i = s_L^{\gamma}\,\tilde u_i - \kappa\, n_{\text{alive}}\, m_i$$

$$N_i \leftarrow \max\left(N_i \exp\left[\eta_t\left(r_i - \sum_j \alpha_{ij} N_j\right)\right],\; 10^{-6}\right)$$

- `m_i` is the cost computed today by `compute_tile_costs` with `normalize_by="alive"`. The multiplication by `n_alive` happens in `src/dynamics/`, so the shared function and its test stay as they are.
- `s_L` is the support of the layer (or DepGraph group): its mean Taylor importance divided by the geometric mean over all layers. It is measured **only once, on the dense network**, so deaths in one layer do not take support away from the others.
- `γ` is a new global gene, so the genes go from 18 to 19. With `γ = 0` every layer is a separate ecosystem, as in the manual.
- The death rule (θ and k) does not change.

## What we checked
Simulations only: synthetic activations and utilities, `MockStepLatencyLUT`, 20 seeds. **They show how the equations behave, not what will happen on YOLO.** Unless stated otherwise: λ = 1, p = 2, η₀ = 0.3, 60 updates. Survivors are medians.

**Cost, layer with 256 channels**

| κ | Survivors today | Survivors with the proposal |
|---:|---:|---:|
| 0 | 104 | 104 |
| 0.1 | 104 | 92 |
| 0.25 | 104 | 76 |
| 0.5 | 104 | 48 |
| 1 | 104 | 14 |

- With κ between 0.1 and 0.5, on layers with 64, 128 and 256 channels, final widths that are multiples of 16 go from 9 out of 180 to 64 out of 180. Alignment improves, but it is not guaranteed.
- With κ = 1 the layers almost empty out. The range of κ should therefore be reduced to about 0–0.5.

**Update, 256 channels, κ = 0.25**

| Case | Largest share of the layer that dies in a single update (median) |
|---|---:|
| p = 1, η₀ = 0.1, current formula | 100% (layer emptied in 20 runs out of 20) |
| p = 1, η₀ = 0.1, exponential | 52% |
| p = 2, current formula | 68% |
| p = 2, exponential | 10% |

The exponential alone is not enough: with p = 1 and η₀ = 0.3 it still empties the layer in 5 runs out of 20.

**β correction, 256 channels, κ = 0, 30 updates:** with β = 0.99 no channel dies today. With the correction 116 remain, the same as with β = 0.8.

**Support, 128 channels with 10 pairs of duplicates, κ = 0.25**

| Support of the layer | γ = 0 | γ = 0.5 | γ = 1 |
|---:|---:|---:|---:|
| 0.25 (not very important) | 60 | 35 | 6 |
| 1 | 60 | 60 | 60 |
| 4 (very important) | 60 | 66 | 76 |

In no run did both duplicates of a pair survive, not even in the most supported layers. With γ = 1, however, the least important layers almost disappear.

## What we do not know yet
- **How much `s_L` varies on YOLO.** If it changes 100-fold from one layer to another, even γ = 0.5 can empty some layers. We will measure it before fixing the range of γ.
- **How large κ must be** with the real LUT, which may not have regular steps.
- **Whether 3 species are enough:** evolution cannot tell apart the expensive layers within the same zone.
- **The biological sources** on target support and energy cost must be cited and double-checked before the report.

## Details for `src/common/`

### Masks do not follow the copies of the model
`_MaskHook` keeps a reference to the mask dictionary. When the model is copied with `deepcopy`, the dictionary is copied too, and `update_mask` keeps acting only on the original one. With the trainer this happens twice: in `trainer_for(...).get_model` and in the EMA copy.

| Model, with masks updated after the copy | Follows the masks? |
|---|---|
| the one they were attached to | yes |
| copy created by `get_model` | no, stays dense |
| EMA copy | no, stays dense |

Attaching the masks after `get_model` fixes the second case, but not the EMA, which is the model used for validation. This addition to `_MaskHook` fixes both in our test (v8n, random weights, CPU):

```python
def __deepcopy__(self, memo):
    return _MaskHook(self.masks, self.group_id)  # copies share the masks
```

### LUT
`estimate_network_latency` sums pair latencies, so it counts intermediate layers twice. Moreover, in 27 groups out of 59 at least one downstream layer receives a concatenation, and its input width is not that of the group. With a LUT per convolution the network latency is a plain sum, and the cost of a tile is obtained from the convolutions involved.

### Your tests
We ran them with torch 2.7.1 and random weights instead of the pretrained ones. The fast tests pass on CPU, for v8n and v8s. They also pass on GPU (RTX 4060 Laptop), but there we did not run `test_pruning_one_group_at_a_time`. We did not run the slow tests.

## Next steps
1. We write the equations in `src/dynamics/` with the mock LUT, then measure `s_L` on a pretrained YOLO.
2. After your yes, we fix the masks and add a test.
3. We update `ARCHITECTURE.md` together (sections 2, 3 and 4).
4. We add `γ = 0` to the ablations, to find out whether layer support is really useful.

## How to reproduce the numbers
`numpy` and `torch` are needed.

```bash
python scripts/sim_dynamics_proposal.py kappa
python scripts/sim_dynamics_proposal.py update
python scripts/sim_dynamics_proposal.py support
```
