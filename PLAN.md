# PLAN.md — Operational Roadmap

Status legend: `[ ]` Todo | `[~]` In Progress | `[x]` Done

## Phase 0 — Shared Foundation (Both)
- [x] Set up GitHub repo, `.gitignore`, and `requirements.txt` (`ultralytics`, `torch-pruning`, `pymoo`, `pytest`).
- [x] Lock dataset choice (**PASCAL VOC 2007+2012**, `VOC.yaml`, 20 classes, 16,551 train / 4,952 official val) and implement deterministic 3-way split tooling (`src/common/data.py`, `scripts/prepare_voc_splits.py` -> `configs/splits/*.txt`, `configs/voc_search.yaml`, `configs/voc_final.yaml`, ~800 stratified `control` images, seed `42`).
- [ ] **[Person B / GPU]** Fine-tune dense `YOLOv8s` (main model; `YOLOv8n` for prototyping) on VOC until converged to establish the shared dense starting checkpoint (run on Person B's GPU or Colab GPU; share `.pt` via Drive).
- [~] Lock target latency device (CPU ONNX Runtime locked; single designated idle PC to run full LUT & final benchmarks).
- [x] Implement shared contracts in `src/common/`: `lut.py` (with mock step-function LUT and `PerConvLatencyLUT`), `depgraph.py`, `pruning.py`, and `data.py`.

---

## Phase 1 — Setup & Hardware Steps
- [x] **[Person A]** Set up target runtime export pipeline (TensorRT or ONNX/OpenVINO) and `scripts/profile_steps.py`.
- [x] **[Person A]** Sweep 1–128 channels on sample YOLO layers to measure real latency steps and determine true tile size.
- [x] **[Person B]** Implement `DepGraph` group extraction (`group_map.json`) and Taylor EMA / activation correlation hooks.
- [x] **[Gate 1 — Go/No-Go]** Confirm usable latency steps on `YOLOv8n` or trigger Plan B (`YOLOv8s`, higher resolution, or CPU-first target). Freeze `src/common/` interfaces. *(Passed on CPU ONNX Runtime; strong alignment effect confirmed, `PerConvLatencyLUT` + `conv_widths()` + unbiased `compute_tile_costs` frozen; $T$ kept configurable with default 8 and ablation planned.)*

---

## Phase 2 — Lookup Table & Core Dynamics
- [~] **[Person A]** Measure per-convolution LUT (`artifacts/lut_<device>.json`, `(in_ch, out_ch) -> ms`) and validate against full-network timings. *(Profiler + validator built and smoke-validated on `YOLOv8n`; full 640 px LUT to be executed on the single designated idle PC.)*
- [x] **[Person A]** Implement engineering baselines: Dense YOLO, Uniform Taylor, Network Slimming, and FPGM.
- [~] **[Person B]** Implement Lotka-Volterra trophic dynamics in `src/dynamics/` using the mock LUT.
- [~] **[Person B]** Verify numerical stability (no NaNs on masked channels, alive-only normalization, apoptosis counter $\kappa$).
- [ ] **[Sync]** Person A hands over real LUT; Person B swaps it in.

---

## Phase 3 — Test D0 & Knapsack Baseline
- [ ] **[Person A]** Implement simplified HALP Knapsack baseline using the real LUT and Taylor scores; build initial reference Pareto front.
- [ ] **[Person B]** Tune manual parameters for the dynamics and run **Test D0** (Jaccard vs. greedy top-$N$ and post-pruning mAP).
- [ ] **[Gate 2 — Critical]** Confirm dynamics choose differently from greedy (Jaccard away from 1) without worse mAP before launching evolution.

---

## Phase 4 — Evolution & Search Baselines
- [ ] **[Person A]** Tune Knapsack hyperparameters within the shared evaluation budget; finalize Phase 2 full fine-tuning script.
- [ ] **[Person B]** Implement Baldwinian fast-fitness evaluator (short fine-tuning + Adaptive BN on `control` split + LUT latency).
- [ ] **[Person B]** Run full-genome `NSGA-II` (19 genes) and measure real GPU hours per generation.
- [ ] **[Person B]** Run `GA-on-widths` (ECP-style) baseline under the exact same evaluation budget.
- [ ] **[Sync]** Verify compute budget; adjust fitness levers (control images / steps / pop size) if needed.

---

## Phase 5 — Co-Evolution & Ablations
- [ ] **[Person A]** Begin Phase 2 full fine-tuning and export on baseline Pareto points.
- [ ] **[Person B]** Run 3-species Cooperative Co-evolution (`backbone`, `neck`, `head`) under the same evaluation budget (D5).
- [ ] **[Person B]** Run ablations: $\lambda = 0$ (D2a), $p=1$ vs. $p=2$ and weight vs. activation similarity (D2b), $\kappa = 0$ (D3), tile step $T$ sensitivity (e.g., $T=8$ vs. $T=16$), $d = 1$ (D4), $\gamma = 0$ (no layer trophic support), and abstract metabolic cost (Budgeted Broadcast). Report both aligned (multiples of $T$) and unrounded final networks across all methods.
- [ ] **[Sync]** Person B hands over final Pareto-front genomes and pruned masks.

---

## Phase 6 — Final Benchmarking
- [ ] **[Person A]** Physically prune (`torch-pruning`), run identical Phase 2 fine-tuning, and export all final models.
- [ ] **[Person A]** Measure real latency (batch 1), throughput, CPU FPS, `mAP@0.5:0.95`, `mAP@0.5`, FLOPs, params, and Pareto Hypervolume.
- [ ] **[Person B]** Optional cross-dataset transfer stretch goal: **VisDrone (`VisDrone.yaml`, 10 classes)** frozen-genome transfer test (zero re-evolution — fine-tune dense `YOLOv8s` on VisDrone, measure static $s_L$, run single developmental passes with 2–3 VOC-evolved Pareto genomes reusing the existing hardware LUT, physically prune + fine-tune, and compare against fast baselines) and final literature check.
- [ ] **[Sync]** Freeze all tables in `EXPERIMENTS.md` and generate final Pareto plots.

---

## Phase 7 — Report & Presentation
- [ ] **[Person A]** Draft hardware, LUT, engineering baselines, benchmarking, and tile-alignment (D3) sections.
- [ ] **[Person B]** Draft biology, Lotka-Volterra math, evolution/co-evolution, and D0/D2/D4/D5 sections.
- [ ] **[Both]** Co-write honest discussion of D1, limitations, and presentation slides.