# PROGRESS.md — Session Log

*Add new entries at the **top** of this file (3–5 lines per session).*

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
- **Done:** Wrote `PROPOSAL_dynamics.md` (in Italian): rescaled local cost, layer trophic support with a new gene gamma, exponential update, bias-corrected correlations, p = 2 as starting point. Checked on synthetic data only (`scripts/sim_dynamics_proposal.py`), not on YOLO.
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
