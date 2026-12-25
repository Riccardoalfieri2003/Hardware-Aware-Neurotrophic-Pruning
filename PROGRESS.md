# PROGRESS.md — Session Log

*Add new entries at the **top** of this file (3–5 lines per session).*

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