# PROGRESS.md — Session Log

*Add new entries at the **top** of this file (3–5 lines per session).*

---

## [2026-12-30] — Phase 0 finished: PASCAL VOC 3-way split tooling & doc sync
- **Author:** Riccardo / Gemini (Person A, branch `Riccardo`)
- **Done:** Implemented deterministic, primary-class-stratified PASCAL VOC 2007+2012 3-way split tooling (`src/common/data.py`, `scripts/prepare_voc_splits.py`) generating portable `configs/splits/*.txt`, `configs/voc_search.yaml` (`train_search` + ~800 `control`, seed 42), and `configs/voc_final.yaml` (16,551 train + 4,952 official val). Updated `_MaskHook.__call__` in `src/common/pruning.py` to cast device/dtype locally without mutating the shared mask dict. Synced locked-in model/dataset/transfer/LUT-v2/Dynamics-v2 decisions across `PLAN.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, and `src/README.md` (`src/dynamics/` untouched).
- **Files created/modified:** `src/common/data.py`, `src/common/__init__.py`, `src/common/pruning.py`, `scripts/prepare_voc_splits.py`, `tests/test_data.py`, `PLAN.md`, `ARCHITECTURE.md`, `EXPERIMENTS.md`, `src/README.md`, `PROGRESS.md`.
- **Tested:** `pytest tests/ --models yolov8n --imgsz 160` — **58 passed, 3 slow skipped** (including 3 new split-disjointness/YAML tests in `tests/test_data.py`).
- **Next:** Run `python scripts/prepare_voc_splits.py` on a machine with VOC downloaded (or trigger the 2.8 GB auto-download) to materialize `configs/splits/` + YAMLs, then fine-tune dense `YOLOv8s` on VOC until converged.

---

## [2026-12-29] — Phase 2 Person A: Per-conv LUT contract/profiler, unbiased tile costs, & 4 baselines
- **Author:** Riccardo / Gemini (Person A, branch `Riccardo`)
- **Decisions:** Locked **CPU + ONNX Runtime** as target runtime (full 640 px LUT to run on Alessio's designated idle PC); kept `tile_step` configurable (default `T=8`, added $T$ ablation to `EXPERIMENTS.md`/`PLAN.md`); supported both aligned (`align_to=8`) and unrounded (`align_to=1`) outputs across all baselines for fair comparison.
- **Done:** Added `PerConvLatencyLUT` + `ConvLatencyTable` (`aligned_aware` lookup preserving misaligned CPU penalties) and fixed `compute_tile_costs` (actual width `end`, removing linear-curve step bias) in `src/common/lut.py`. Built `src/hardware/lut_profiler.py`, `scripts/profile_lut.py`, and randomized multi-round support in `steps.py`/`profile_steps.py`. Implemented all 4 Phase 2 baselines in `src/baselines/` (`dense`, `taylor`, `slimming`, `fpgm`). Disabled TF32 in `tests/conftest.py` for RTX 4060 equivalence tests.
- **Tested:** Full fast suite `pytest tests/` (`yolov8n` + `yolov8s`, `imgsz=320`) — **68 passed, 6 slow skipped** (47.1 s); slow Ultralytics integration suite `pytest tests/test_yolo_ultralytics.py --models yolov8n --imgsz 320 --run-slow` (`val`, ONNX export equivalence, 1-epoch pruned training) — **3 passed** (10.3 s). Smoke LUT (`scripts/profile_lut.py --model yolov8n --classes 20 --smoke`) validated against 6 real pruned networks with Pearson $r = 0.920$, Spearman $\rho = 0.943$.
- **Next:** Run full 640 px per-conv LUT (`scripts/profile_lut.py --model yolov8n --classes 20 --imgsz 640 --tile-step 8 --threads 4 --rounds 3 --validate`) on Alessio's idle PC; lock dataset (PASCAL VOC) and proceed to Phase 3 (Knapsack baseline & Test D0).

---

## [2026-12-29] — Group map ready for the per-convolution LUT; alignment measured
- **Author:** Alessio / Claude (Person B)
- **Done:** `DepGraphGroupMap.conv_widths()` in `src/common/depgraph.py` (shared file, additions only), `scripts/export_group_map.py`, group maps of YOLOv8n and YOLOv8s for 20 classes in `artifacts/`, `scripts/measure_alignment.py` (needs `src/hardware/` from branch `Riccardo`). `PROPOSAL_dynamics.md` translated: the repository is now in English only.
- **Found:** on CPU with ONNX Runtime the step is 8, and misaligned widths are slower than larger aligned ones: one channel less in every group makes YOLOv8n 1.30x slower than dense. Numbers in `EXPERIMENTS.md`, section 0.
- **Tested:** fast tests on CPU; predicted widths equal those of the really pruned YOLOv8n and YOLOv8s. Three tests of `tests/test_yolo_models.py` fail on an RTX 4060 with real weights because of TF32 precision.
- **Next:** Riccardo to answer the points at the end of `NOTE_phase1.md`; Person B needs the dataset for Test D0.

---

## [2026-12-28] — Phase 1 runtime pipeline & CPU step sweeps (ONNX Runtime + OpenVINO)
- **Author:** Riccardo / Gemini (Person A, branch `Riccardo`)
- **Done:** Built `src/hardware/` (`runtime.py`, `steps.py`) with ONNX Runtime, OpenVINO, and TensorRT FP16 backends, `scripts/profile_steps.py`, thin Colab TensorRT launcher `notebooks/profile_steps_colab.ipynb`, and 8 unit tests in `tests/test_hardware.py`.
- **Measured (YOLOv8n, imgsz=640, batch=1, 1–128 ch, 4 CPU threads):** Both runtimes show real width-dependent structure. **OpenVINO** shows clean AVX2 `step=8` staircases (contrast up to 4.33 on `model.4.m.0.cv1.conv` 80x80) plus a oneDNN kernel switch at 64 ch; **ONNX Runtime** shows strong penalties on non-multiples of 8 and `step=32` boundary contrast (2.68–3.31). Artifacts saved under `artifacts/step_profile_yolov8n_{onnxruntime,openvino}/`.
- **Tested:** `pytest tests/test_hardware.py` (8 passed). TensorRT backend written and ready for Colab but not executed locally (CPU-only machine).
- **Next:** Decide Gate 1 target runtime (ONNX Runtime vs. OpenVINO CPU vs. TensorRT GPU), freeze per-convolution LUT interface in `src/common/lut.py`, and build Phase 2 full per-conv LUT profiler.

---

## [2026-12-28] — Proposal v2 adopted & soft-mask deepcopy fix
- **Author:** Riccardo / Gemini (Person A)
- **Done:** Accepted `PROPOSAL_dynamics.md` (v2 equations, 19-gene genome with $\gamma$, per-convolution LUT design, $\gamma = 0$ ablation). Added `_MaskHook.__deepcopy__` in `src/common/pruning.py` so `trainer_for` and EMA copies stay synchronized with mask updates, plus `test_soft_mask_follows_deepcopy` in `tests/test_yolo_models.py`.
- **Files modified:** `src/common/pruning.py`, `tests/test_yolo_models.py`, `ARCHITECTURE.md`, `AGENTS.md`, `PLAN.md`, `EXPERIMENTS.md`, `src/README.md`, `PROGRESS.md` (`PROPOSAL_dynamics.md` left untouched).
- **Tested:** `pytest tests/ --models yolov8n --imgsz 160` — 37 passed, 3 slow skipped.
- **Next:** Lock dataset and target latency device; implement per-convolution LUT (`(in_ch, out_ch) -> ms`) in `src/common/lut.py` alongside hardware step profiling.

---

## [2026-12-25] — Signals measured on YOLOv8n
- **Author:** Alessio / Claude (Person B)
- **Done:** `SignalCollector` and `trophic_support` in `src/dynamics/signals.py`, plus three scripts: `measure_signals.py`, `compare_with_ranking.py`, `layer_damage.py`. 6 tests on a tiny network with known answers.
- **Found:** the dynamics is not a disguised ranking, but without fine-tuning it damages the loss more than the ranking in most layers. With lambda 0.25-0.5 it keeps channels that are harder to rebuild. Numbers in `EXPERIMENTS.md`, section 0.
- **Note:** commit `80ee175` lacks `src/dynamics/signals.py`, so `import src.dynamics` fails there; it needs the files of this entry.
- **Next:** the same comparison after a short fine-tuning, which is the real Test D0. It needs the dataset choice.

---

## [2026-12-25] — Trophic equations implemented (not yet on YOLO)
- **Author:** Alessio / Claude (Person B)
- **Done:** `TrophicParams` and `TrophicLayer` in `src/dynamics/trophic.py`: one layer, NumPy only, mock LUT. The caller passes Taylor importance and correlation, and gets the alive mask back.
- **Tested:** 15 tests in `tests/test_trophic.py`; same survivors as the proposal simulation in 24 of 24 cases. About 1 ms per update at 256 channels, 8 ms at 512.
- **Files:** `src/dynamics/`, `tests/test_trophic.py`, `PLAN.md`. **Next:** measure Taylor importance, correlation and layer support on a real YOLO.

---

## [2026-12-25] — Proposal for the dynamics, version 2 (awaiting Riccardo)
- **Author:** Alessio / Claude (Person B: `src/dynamics/`, `src/evolution/`; Riccardo is Person A)
- **Done:** Wrote `PROPOSAL_dynamics.md`: rescaled local cost, layer trophic support with a new gene gamma, exponential update, bias-corrected correlations, p = 2 as starting point. Checked on synthetic data only (`scripts/sim_dynamics_proposal.py`), not on YOLO.
- **Tested:** Riccardo's fast tests pass with random weights on CPU, and on an RTX 4060 except `test_pruning_one_group_at_a_time`, not run there. Slow tests not run.
- **Open bug:** soft masks do not follow `deepcopy`, so the model built by `trainer_for` and the EMA copy stay dense without any error. Fix suggested in the proposal, not applied.
- **Next:** Riccardo to answer the three questions at the top of the proposal; Person B starts `src/dynamics/`.

---

## [2026-12-25] — Shared code fixed and tested
- **Author:** Claude (with Person A)
- **Done:** Fixed `C2f_v2` (forward crash, wrong BatchNorm eps) and soft masks (did not match physical pruning); stable `group_id`; added `prepare_model`, `trainer_for`, tests, `requirements.txt`, `.gitignore`.
- **Tested:** CPU only, torch 2.16.0, ultralytics 8.4.255, torch-pruning 1.6.1. Fast tests pass on v8n/v8s; slow tests run on v8n at 64 px only.
- **Open:** dataset + target device not locked (no `data.py` yet); `estimate_network_latency` would count layers twice with a real pairwise LUT (settle before profiling).
- **Next:** run tests on GPU; Person A starts latency step profiling.

---

## [YYYY-MM-DD] — Initial Repository Setup (Template)
- **Author:** <Name / Agent>
- **Done:** Created GitHub repository and added root agent-driven documentation (`AGENTS.md`, `CLAUDE.md`, `PLAN.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `EXPERIMENTS.md`).
- **Files modified:** Root `.md` files.
- **Next:** Lock dataset (`VOC.yaml` vs. `VisDrone.yaml`), target latency device, and assign Person A / Person B tracks.
