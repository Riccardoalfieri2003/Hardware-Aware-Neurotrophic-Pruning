# EXPERIMENTS.md — Results & Ablations

*Record only reproducible runs. Never log Phase 1 control-split mAP in the final validation columns.*

## Experimental Configuration
- **Main Model:** `YOLOv8s` (Prototype / debugging: `YOLOv8n`; Phase 0 starts with dense `YOLOv8s` fine-tuned on VOC until converged)
- **Dataset:** `PASCAL VOC 2007+2012 (VOC.yaml, 20 classes: 16,551 train -> 15,751 train_search + 800 stratified control [seed=42], 4,952 official val)`
- **Transfer Stretch Goal (Phase 6, optional):** `VisDrone (VisDrone.yaml, 10 classes) — frozen-genome transfer from 2–3 VOC-evolved Pareto genomes (zero re-evolution, reusing hardware LUT)`
- **Target Latency Device & Runtime:** `CPU — ONNX Runtime (4 threads, single designated idle PC; default T = 8, with T ablation planned)`
- **Shared Search Budget (Phase 1):** `<TBD: e.g., 500 evaluations>`
- **Shared Final Fine-Tuning (Phase 2):** `<TBD: epochs, optimizer, LR>`

---

## 0. Preliminary measurements on the dense network
YOLOv8n COCO weights, coco128 (images the network was trained on), 640 px, mock LUT, gamma = 0.5, kappa = 0.25. No fine-tuning and no mAP: **this is not Test D0**.

- **Redundancy:** the most similar other channel has median |rho| = 0.37; almost no channel has a near-duplicate (|rho| > 0.8).
- **Support:** s_L ranges from 0.14 to 10.4. It predicts the loss increase when a layer loses its 25% least useful channels (rank correlation 0.55 on 32 images); layer width does not (-0.07).
- **Own rule:** with lambda = 1, choices made on separate image halves agree more with each other than with the utility ranking in 49 of 54 layers.
- **Quality:** one layer pruned at a time, channels chosen on 64 images, loss measured on others. "Lost for good" is the share of importance in dead channels that survivors cannot rebuild linearly.

| lambda, p | Images | Loss increase, median: dynamics / ranking / random | Lower loss than ranking | Lost for good: dynamics / ranking | Less lost than ranking |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.25, 2 | 16 | 0.043 / 0.025 / 0.101 | 12 of 40 layers | 0.040 / 0.049 | 30 of 40 layers |
| 0.5, 2 | 16 | 0.087 / 0.070 / 0.262 | 20 of 47 | 0.080 / 0.084 | 37 of 47 |
| 1, 2 | 32 | 0.232 / 0.181 / 0.427 | 13 of 55 | 0.181 / 0.177 | 32 of 55 |
| 4, 4 | 16 | 0.054 / 0.031 / 0.096 | 14 of 46 | 0.039 / 0.035 | 29 of 46 |

Reproduce with `scripts/measure_signals.py`, `scripts/compare_with_ranking.py` and `scripts/layer_damage.py`.

### Alignment and whole-network latency (Gate 1)
YOLOv8n, 20 classes, 640 px, batch 1, random weights, ONNX Runtime on CPU (i7-13620H, 4 threads). Median over 14 rounds of the latency divided by that of the dense network in the same round. The computer was also running another program. A second run agreed within 0.04.

| Channels kept in every group | Params (M) | Latency vs dense |
| :--- | :---: | :---: |
| all | 3.01 | 1.00 |
| all but 1 | 2.95 | 1.30 |
| all but 4 | 2.77 | 1.08 |
| all but 8 | 2.54 | 0.83 |
| 3/4, rounded up to a multiple of 8 | 1.70 | 0.74 |
| same, +1 | 1.75 | 0.97 |
| same, -1 | 1.66 | 0.89 |

Reproduce with `scripts/measure_alignment.py` (needs `src/hardware/` from branch `Riccardo`).

### Smoke per-convolution LUT validation (Phase 2 pipeline check)
YOLOv8n (`nc=20`, `160 px`, coarse smoke grid `max_aligned_points=2`, 1 round, CPU ONNX Runtime, `T=8`, misaligned probes enabled), via `python scripts/profile_lut.py --model yolov8n --classes 20 --smoke` (72 convs deduplicated to 530 unique configs, 22 s). Full production LUT (`640 px`, 3+ rounds) will run on the single designated idle PC.

- **Correlation vs. real physically-pruned networks (6 cases):** Pearson $r = 0.920$, Spearman $\rho = 0.943$, MAPE $= 22.5\%$.
- **Misalignment captured:** `uniform_75_aligned` (LUT 4.54 ms / Real 3.41 ms) vs. `uniform_75_plus1` (LUT 5.41 ms / Real 4.11 ms); `uniform_50_aligned` (LUT 1.99 ms / Real 1.73 ms) vs. `uniform_50_minus1` (LUT 2.13 ms / Real 2.76 ms).

---

## 1. Gate 2 — Test D0 (Single-Layer / Manual Dynamics vs. Greedy)
| Layer / Model | $\lambda$ | $p$ | Jaccard vs. Greedy | Greedy mAP (control) | Dynamics mAP (control) | Pass? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *TBD* | | | | | | |

---

## 2. Main Comparison (Research Question D1)
| Method | Track | Search Evals | Params (M) | FLOPs (G) | Val `mAP@0.5:0.95` | Val `mAP@0.5` | Latency (ms, b=1) | CPU FPS | Hypervolume |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense YOLO | A | 0 | | | | | | | — |
| Uniform Taylor | A | 0 | | | | | | | |
| Network Slimming | A | 0 | | | | | | | |
| FPGM | A | 0 | | | | | | | |
| Knapsack (HALP) | A | | | | | | | | |
| GA-on-Widths (ECP) | B | | | | | | | | |
| **Ours (NSGA-II)** | B | | | | | | | | |
| **Ours (3-Species Co-Evo)** | B | | | | | | | | |

---

## 3. Ablations (Research Questions D2a–D5)
| ID | Question | Variant | Val `mAP@0.5:0.95` | Latency (ms) | % Tile-Aligned Layers | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **D2a** | Competition needed? | $\lambda = 0$ | | | | |
| **D2b** | Overlap metric | $p = 1$ vs. $p = 2$ | | | | |
| **D2b** | Overlap metric | Weight vs. Activation sim | | | | |
| **D3** | Hardware cost & alignment | $\kappa = 0$ | | | | |
| **D3** | Tile step sensitivity | $T = 8$ vs. $T = 16$ | | | | Verify whether $T=8$ is optimal on CPU ONNX Runtime |
| **D3** | Fair final rounding | Aligned (mult. of $T$) vs. unrounded | | | | Apply identically to all baselines & evolved models |
| **D3** | Abstract metabolic cost | Budgeted Broadcast cost | | | | |
| **D4** | Decaying rate | $d = 1$ (constant) | | | | |
| **D5** | Co-evolution vs. NSGA-II | 3 species vs. single genome | | | | |
| **Support** | Layer trophic support | $\gamma = 0$ (isolated layers) | | | | |

---

## 4. Optional Phase 6 Stretch Goal — Cross-Dataset Frozen-Genome Transfer (`VisDrone.yaml`, 10 classes)
*Zero re-evolution: fine-tune dense `YOLOv8s` on VisDrone, measure static $s_L$, run single developmental passes with 2–3 VOC-evolved Pareto genomes reusing the existing hardware LUT, physically prune + fine-tune, and compare against fast baselines.*

| Method / Genome | Params (M) | FLOPs (G) | Val `mAP@0.5:0.95` | Val `mAP@0.5` | Latency (ms, b=1) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Dense `YOLOv8s` (VisDrone) | | | | | | Reference |
| Fast Baselines (Taylor / Slimming / FPGM) | | | | | | Same Phase 2 fine-tuning |
| Frozen VOC Pareto Genomes (2–3 points) | | | | | | Zero re-evolution |