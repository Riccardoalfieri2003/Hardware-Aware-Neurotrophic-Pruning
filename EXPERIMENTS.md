# EXPERIMENTS.md — Results & Ablations

*Record only reproducible runs. Never log Phase 1 control-split mAP in the final validation columns.*

## Experimental Configuration
- **Main Model:** `YOLOv8s` (Prototype: `YOLOv8n`)
- **Dataset:** `<TBD: PASCAL VOC / VisDrone>`
- **Target Latency Device & Runtime:** `<TBD: e.g., CPU OpenVINO / T4 TensorRT FP16>`
- **Shared Search Budget (Phase 1):** `<TBD: e.g., 500 evaluations>`
- **Shared Final Fine-Tuning (Phase 2):** `<TBD: epochs, optimizer, LR>`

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
| **D3** | Abstract metabolic cost | Budgeted Broadcast cost | | | | |
| **D4** | Decaying rate | $d = 1$ (constant) | | | | |
| **D5** | Co-evolution vs. NSGA-II | 3 species vs. single genome | | | | |