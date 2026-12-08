# AI Log — Deliverable 3 (Person A, Step A2): Dataset Generation & `gol16_mini`

**Date**: 2026-12-08T15:18:00+02:00  
**Model**: Gemini 4 Hydrogen  
**Author**: Antigravity (AI Coding Assistant)

---

## Prompt Summary

Implemented Person A's Step A2 dataset generation pipeline (`cellab/dataset.py`, `scripts/generate_dataset.py`, `tests/test_dataset.py`) following the exact format contract expected by teammates B (`cellab/nn_cls`) and C (`cellab/nn_reg`), and generated the `data/gol16_mini` dataset (`n=500`).

### Key Requirements Given

| # | Requirement | Status |
|---|-------------|--------|
| 1 | Reuse `load_automaton("game_of_life")`, `world.random_world`, `analysis.first_repeat` | ✅ Implemented |
| 2 | Explicit `0 = DEAD`, `1 = ALIVE` mapping (`np.uint8`) in `samples.npz` under key `X` | ✅ Implemented |
| 3 | Deterministic master RNG (`seed`), density in `[0.15, 0.50]`, `traj_seed = seed + traj_id` | ✅ Implemented |
| 4 | Skip non-repeating trajectories within `t_max` cleanly and log count in `meta.json` | ✅ Implemented |
| 5 | Sample `min(snapshots, t_enter + 1)` distinct generations in `0..t_enter` | ✅ Implemented |
| 6 | Strict trajectory-level 70% / 15% / 15% `train` / `val` / `test` split (zero leakage) | ✅ Implemented |
| 7 | Exact columns for `labels.csv`, `trajectories.csv`, and required `meta.json` fields | ✅ Verified |
| 8 | CLI `scripts/generate_dataset.py` with `--n`, `--size`, `--tmax`, `--k`, `--snapshots`, `--seed`, `--out` | ✅ Implemented |
| 9 | Pytest suite `tests/test_dataset.py` and mini-dataset generation in `data/gol16_mini` | ✅ Verified |

### Design Decisions

1. **Zero extra dependencies.**  
   CSV writing/reading uses Python's built-in `csv` module rather than `pandas`, matching `nn_cls/data.py` and `nn_reg/data.py` and avoiding changes to `requirements.txt`.
2. **Leakage-free trajectory split.**  
   Unique kept `traj_id` values are shuffled with `np.random.default_rng(seed)` and partitioned 70% / 15% / 15% (`train` / `val` / `test`, guarding non-empty splits when `num_trajectories >= 3`), then assigned to every snapshot row belonging to that `traj_id`.
3. **Standalone script execution.**  
   `scripts/generate_dataset.py` ensures the repository root is on `sys.path` so running `python scripts/generate_dataset.py ...` works directly from any working directory.

### Verification

- `.\.venv\Scripts\python.exe -m pytest tests/test_dataset.py -v`: **7 passed** (format, columns, split disjointness, `meta.json` fields, CLI reproducibility, and skipping behavior).
- `.\.venv\Scripts\python.exe scripts/generate_dataset.py --n 500 --size 16 --tmax 1000 --k 20 --snapshots 4 --seed 0 --out data/gol16_mini`:
  - `Generated 2000 samples (trajectories=500, skipped=0) | positive_ratio=0.2810 | time=6.261s (12.52 ms/traj)`
  - Split counts: `train=1400` (350 trajectories), `val=300` (75 trajectories), `test=300` (75 trajectories).
- Verified `cellab.nn_cls.data.load_split` and `cellab.nn_reg.data.load_split` load `train`, `val`, and `test` from `data/gol16_mini` with expected shapes `(1400, 1, 16, 16)`, `(300, 1, 16, 16)`, and `(300, 1, 16, 16)`.

### Files Created

| File | Purpose |
|------|---------|
| `cellab/dataset.py` | Reproducible dataset generator (`generate_dataset`) |
| `scripts/generate_dataset.py` | `argparse` CLI script for dataset generation |
| `tests/test_dataset.py` | Pytest suite verifying format, columns, zero leakage, and reproducibility |
| `data/gol16_mini/` | Generated 500-trajectory mini-dataset (`samples.npz`, `labels.csv`, `trajectories.csv`, `meta.json`) |
| `ai_logs/d3_A_dataset_log.md` | This log file |
