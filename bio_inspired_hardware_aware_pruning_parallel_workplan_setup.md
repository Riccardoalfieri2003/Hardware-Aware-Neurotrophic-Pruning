# Bio-Inspired Hardware-Aware Pruning: Parallel Workplan & Setup

This document defines the division of work, dataset strategy, shared code interfaces, and `.py` / `.ipynb` workflow so both teammates can work in parallel without blocking each other—regardless of whether each person is running on a local NVIDIA GPU or via VS Code + Google Colab.

---

## 1. Core Experimental Setup

### Model Strategy
* **Prototyping & Debugging (Phases 1–3):** `YOLOv8n` (3.2M params). Fast iterations for verifying DepGraph hooks, Lotka-Volterra stability, and Test D0.
* **Main Experiments (Phases 4–6):** `YOLOv8s` (11.2M params). Unpruned, it is sluggish on CPU (~5–12 FPS) compared to GPU, and it has higher channel redundancy ($R^2$ up to $0.76$), giving Lotka-Volterra competition meaningful room to outperform simple pruning while still fitting easily in T4/L4 VRAM (~1 GB FP16).

### Hardware Separation Rule (Critical)
Training and evolution can run on **any** GPU (local GeForce, Colab T4, or Colab L4) because Phase 1 reads latency from a static Lookup Table (LUT) file. However:
* **One single target device** must be used to generate the LUT **and** measure all final inference benchmarks.
* **Option A (CPU-First Target):** Measure the LUT and final FPS on **one designated CPU** using ONNX Runtime or OpenVINO. Both GPUs are used purely as interchangeable training/evolution engines.
* **Option B (GPU-First Target):** Measure the LUT and final latency on **one designated GPU** (e.g., Colab T4 or local GeForce) in TensorRT FP16, then export final models to ONNX/OpenVINO to report bonus CPU FPS.

---

## 2. Dataset Strategy & Data Splits

### Recommended Dataset
* **Primary Choice — PASCAL VOC (2007 + 2012):**
  * **Config:** `data="VOC.yaml"` in Ultralytics (auto-downloads ~2.8 GB, 21,503 images, 20 classes).
  * **Why:** Directly comparable to the HALP detection benchmark, fast to adapt from COCO-pretrained weights (all 20 classes overlap with COCO), and well-sized for ~500 short evolutionary evaluations.
* **Alternative — VisDrone (2019-DET):**
  * **Config:** `data="VisDrone.yaml"` (~2.7 GB, 8,629 images, 10 classes).
  * **Why:** Faster epochs and higher channel redundancy (aerial traffic domain), though tiny crowded objects make baseline mAP lower and fine-tuning more sensitive.

### Mandatory 3-Way Split
To prevent the evolutionary search from overfitting to the validation set:
1. **Training Split:** Used for fine-tuning during development (Phase 1) and full fine-tuning (Phase 2).
2. **Held-Out Control Split:** A fixed subset (e.g., 500–1,000 images) carved **out of the training set** using a fixed random seed. Used exclusively for fast fitness mAP evaluation (with Adaptive Batch Normalization) during Phase 1.
3. **Official Validation Split:** Strictly untouched during all of Phase 1. Used **only** in Phase 2 for final reported `mAP@0.5:0.95` and `mAP@0.5`.

---

## 3. Hybrid `.py` + `.ipynb` Repository Workflow

To avoid Git merge conflicts on Jupyter notebooks while supporting both local scripts and VS Code + Colab:

* **Rule 1: All logic lives in `.py` files.** Never write core algorithms, training loops, or metrics inside notebook cells.
* **Rule 2: Notebooks are thin launchers.** `.ipynb` files only pull the repo, mount Google Drive (for datasets/checkpoints), and execute `.py` CLI scripts (e.g., `!python scripts/run_evolution.py --config configs/nsga2.yaml`).
* **Rule 3: Store heavy artifacts outside Git.** Keep datasets, `.pt` weights, and large checkpoints in a shared Google Drive folder (or local ignored `data/` and `runs/` directories). Commit only code, configs, small JSON/CSV lookup tables, and final result tables.

### Suggested Repository Layout
```text
bio-pruning-yolo/
├── configs/                 # Shared YAML configs (dataset splits, hyperparameters)
├── notebooks/               # Thin Colab/VS Code launchers (e.g., launch_evo.ipynb)
├── src/
│   ├── hardware/            # Person A: LUT profiling, TensorRT/ONNX export, benchmarking
│   ├── baselines/           # Person A: Uniform Taylor, Slimming, FPGM, Knapsack (HALP)
│   ├── dynamics/            # Person B: Lotka-Volterra, Taylor EMA, correlation, tile cost
│   ├── evolution/           # Person B: pymoo NSGA-II, 3-species Co-evolution, GA-on-widths
│   └── common/              # Shared: DepGraph wrapper, masking, fast fitness, data splits
├── scripts/                 # CLI entry points called by both terminal and notebooks
├── artifacts/               # Small committed files (e.g., lut_t4.json, group_map.json)
└── requirements.txt
```

---

## 4. Shared Foundation & Interface Contracts (Do Together First)

Before splitting into parallel tracks, spend 1–2 days locking in these three Python contracts in `src/common/`:

1. **Lookup Table (LUT) Interface (`src/common/lut.py`):**
   * `get_pair_latency(layer_id: str, out_ch: int, next_in_ch: int) -> float`
   * *Parallel unblocker:* Implement a **mock step-function LUT** (idealized multiples of 16) on Day 1 so Person B can build and test the dynamics immediately while Person A profiles the real hardware.
2. **DepGraph Group Map (`src/common/depgraph.py`):**
   * Exports a fixed `group_map.json` listing every `torch-pruning` dependency group, its constituent layers, initial channel count, and YOLO partition (`backbone`, `neck`, or `head`).
3. **Masking & Physical Pruning Contract (`src/common/pruning.py`):**
   * A standard dictionary `{group_id: binary_mask}` that Person B's dynamics produce during fine-tuning (soft masking) and Person A's pipeline consumes at the end for physical `torch-pruning` removal and export.

---

## 5. Division of Chores (Parallel Tracks)

### Person A — Hardware, Infrastructure & Engineering Baselines
* **Step 1 Hardware Profiling:** Sweep 1–128 channels on sample YOLO layers on the target device to plot the real latency step curve and confirm the tile size (e.g., 8, 16, or 32).
* **Full Lookup Table:** Measure pairwise-layer latency across the chosen YOLO model (using CUDA events with warmup/median for GPU, or median ONNX/OpenVINO timings for CPU) and validate it against a few full-network measurements.
* **Physical Pruning & Export:** Build the `torch-pruning` physical channel removal and ONNX / TensorRT / OpenVINO export pipeline.
* **Engineering Baselines:**
  * Dense YOLO (unpruned reference)
  * Uniform Taylor pruning
  * Network Slimming (BatchNorm scale penalty)
  * FPGM (Geometric Median redundancy baseline)
  * Simplified HALP Knapsack optimizer (tuned with the exact same evaluation budget as Phase 1)
* **Final Benchmarking:** Measure real latency (batch 1), throughput (larger batches), FLOPs, parameter counts, and Pareto Hypervolume for all final models.

### Person B — Bio-Inspired Dynamics & Evolution
* **Trophic Lotka-Volterra Engine:** Implement EMA Taylor utility ($u_i$), EMA activation correlation matrices ($\rho_{ij}$), pairwise niche overlap ($\alpha_{ij} = \lambda |\rho_{ij}|^p$), shared tile-based metabolic cost ($m_i$), apoptosis counters ($\theta, \kappa$), and decaying update rate ($\eta_t = \eta_0 \cdot d^t$).
* **Manual Dynamics & Test D0:** Tune manual parameters to verify stable channel death and run the two-sided Test D0 (checking Jaccard distance from greedy top-$N$ and ensuring post-pruning mAP is not worse than greedy).
* **Fast Fitness Function:** Implement the Baldwinian evaluation loop (reset to dense YOLO $\rightarrow$ short fine-tuning with dynamics $\rightarrow$ Adaptive Batch Normalization $\rightarrow$ mAP on held-out control split + instant LUT latency).
* **Evolution & Co-evolution (`pymoo`):**
  * Full-genome NSGA-II (~18 genes: 5 per partition + 3 global)
  * 3-Species Cooperative Co-evolution (`backbone`, `neck`, `head`)
  * ECP-style GA-on-widths baseline (under the exact same evaluation budget)
* **Ablations (Questions D2a–D4):** Run $\lambda = 0$, $p = 1$ vs. $p = 2$, weight vs. activation similarity, $\kappa = 0$, $d = 1$, and the abstract-cost baseline (Budgeted Broadcast).

---

## 6. Parallel Phase-by-Phase Roadmap

| Phase | Person A (Hardware & Baselines) | Person B (Bio-Dynamics & Evolution) | Sync / Decision Gate |
| :--- | :--- | :--- | :--- |
| **1. Setup & Steps** | Profile initial latency steps on target device; set up export pipeline. | Set up `torch-pruning` DepGraph hooks, Taylor scores, and mock LUT. | **Gate 1:** Confirm tile step size (or trigger Plan B); freeze 3 interfaces & data splits. |
| **2. LUT & Dynamics** | Measure full pairwise LUT; implement Dense, Uniform Taylor, Slimming, FPGM. | Code Lotka-Volterra dynamics using mock LUT; verify stability & masking. | Person A delivers real LUT; Person B swaps it in. |
| **3. Test D0 & Knapsack** | Implement HALP Knapsack baseline; build first reference Pareto front. | Run manual-parameter dynamics and **Test D0** (Jaccard + mAP vs. greedy). | **Gate 2 (Critical):** Dynamics must choose differently from greedy without worse mAP before evolving. |
| **4. Evolution** | Tune Knapsack within shared evaluation budget; finalize Phase 2 fine-tuning script. | Run full-genome NSGA-II and GA-on-widths (ECP); log real GPU hours/gen. | Check compute budget; tune fitness levers (control images / steps / pop size) if needed. |
| **5. Co-evo & Ablations** | Run full fine-tuning & export on baseline Pareto points. | Run 3-species Co-evolution (D5) and ablations (D2a–D4, abstract cost). | Person B hands over final Pareto-front genomes and pruned masks. |
| **6. Final Benchmarks** | Physically prune, export, and benchmark real latency, CPU FPS, mAP, and Hypervolume. | Run optional transfer test (`YOLOv8n` rules on `YOLOv8s`) and final literature check. | Freeze all tables and Pareto plots. |
| **7. Report & Slides** | Write hardware, LUT, baselines, benchmarking, and tile-alignment (D3) sections. | Write biology, Lotka-Volterra math, evolution/co-evolution, and D0/D2/D4/D5 sections. | Co-write honest discussion of D1 and limitations. |

---

## 7. Fairness Rules (Do Not Drift)

1. **Identical Final Fine-Tuning:** Every baseline (Person A) and evolved model (Person B) must be fine-tuned with the exact same script, optimizer, learning rate schedule, and epoch count in Phase 2.
2. **Identical Search Budget:** Lock in a single evaluation budget (e.g., ~500 evaluations) shared across NSGA-II, 3-species Co-evolution, GA-on-widths, and Knapsack hyperparameter tuning.
3. **Strict Validation Isolation:** Neither person ever evaluates on the official validation split during Phase 1.