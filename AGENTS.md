# AGENTS.md — Repository Constitution

This file defines the strict architectural, experimental, and collaboration rules for this repository (`bio-pruning-yolo`). All coding agents and human contributors must follow these rules.

## 1. Project Summary
We are implementing **Hardware-Aware Neurotrophic Pruning** for YOLO (`YOLOv8n` for prototyping, `YOLOv8s` for main experiments). Channels (or `DepGraph` dependency groups) compete via Lotka-Volterra niche-overlap dynamics, where utility is EMA Taylor importance and metabolic cost is real hardware latency from a per-convolution Lookup Table (LUT). An evolutionary algorithm (`NSGA-II` and 3-species Cooperative Co-evolution) evolves the parameters of the pruning rule under a Baldwinian paradigm.

## 2. Hard Architectural & Code Rules
1. **All logic lives in `.py` files under `src/` and `scripts/`.** Never write core algorithms, training loops, or evaluation logic inside Jupyter notebooks.
2. **Notebooks (`notebooks/`) are thin launchers only.** They exist solely to pull the repo, mount Google Drive, and invoke CLI commands (e.g., `!python scripts/run_evolution.py --config configs/nsga2.yaml`).
3. **Never commit heavy artifacts.** Datasets, `.pt` weights, `.onnx`/`.engine` exports, and training `runs/` must remain in `.gitignore` (stored locally or on Google Drive). Commit only code, configs, small JSON/CSV lookup tables (`artifacts/`), and documentation.
4. **Respect module boundaries:**
   - `src/hardware/` and `src/baselines/` — Owned by **Person A**.
   - `src/dynamics/` and `src/evolution/` — Owned by **Person B**.
   - `src/common/` — Shared contracts; do not change function signatures without coordinating and updating `ARCHITECTURE.md`.

## 3. Hard Scientific & Fairness Rules (Non-Negotiable)
1. **Strict Validation Isolation:** NEVER evaluate on the official validation split during Phase 1 (evolution / hyperparameter search). Phase 1 fitness must use only the fixed held-out control split carved from the training set.
2. **Single Target Device for Latency:** Training and evolution may run on any GPU (local GeForce, Colab T4/L4), but the Lookup Table (LUT) and all final inference benchmarks must be measured on **one single designated target device**.
3. **Identical Final Fine-Tuning:** Every baseline (Person A) and evolved model (Person B) must use the exact same Phase 2 fine-tuning script, optimizer, LR schedule, and epoch count.
4. **Identical Search Budget:** Lock a single evaluation budget (e.g., ~500 evaluations) across NSGA-II, 3-species Co-evolution, GA-on-widths (ECP), and Knapsack (HALP) hyperparameter tuning.
5. **Alive-Channel Normalization:** All utility normalizations and means in the Lotka-Volterra dynamics must be computed strictly over *alive* channels to prevent cascading channel deaths.

## 4. Standard CLI Commands
*(Update exact flags as scripts are implemented)*
```bash
# Run unit tests
pytest tests/

# Step 1: Profile hardware latency steps
python scripts/profile_steps.py --model yolov8n --device <target>

# Phase 1: Run manual dynamics & Test D0
python scripts/test_d0.py --config configs/d0.yaml

# Phase 1: Run evolutionary search (NSGA-II / Co-evolution / GA-on-widths)
python scripts/run_evolution.py --config configs/nsga2.yaml

# Phase 2: Physical pruning, final fine-tuning, and benchmarking
python scripts/eval_final.py --genome artifacts/best_genome.json --config configs/final.yaml
```

## 5. Mandatory Agent Session Workflow
**Before starting any change:**
1. Read `PLAN.md` to check the current phase, active tasks, and decision gates.
2. Read `PROGRESS.md` to see what your teammate or previous agent sessions completed, any open bugs, and recent experimental numbers.
3. Consult `ARCHITECTURE.md` before touching any equations or `src/common/` interfaces.

**At the end of every task:**
1. Update the checkboxes (`[ ]`, `[~]`, `[x]`) in `PLAN.md`.
2. Add **3–5 lines at the top of `PROGRESS.md`** summarizing what was implemented/tested, which files were modified, and any blockers or next steps.
3. If an experiment or ablation was completed, record the metrics in `EXPERIMENTS.md`.