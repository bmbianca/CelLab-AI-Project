# AI Log — Deliverable 3 (Person B, Steps B5–B6): Validation Experiments, Final Test & Report Section

**Date**: 2026-12-09T14:00:00+02:00  
**Model**: Claude Opus 5.5  
**Author**: Claude (AI Coding Assistant)

---

## Prompt Summary

Ran Person B's classification experiments on the final dataset `data/gol16_v1/` 
(39 998 samples, split 70/15/15 by `traj_id`): fixed the density baseline, trained three CNN configurations, 
selected the final model on validation only, ran the test split exactly once,
and wrote the report section `reports/sections/B_clasificare.md` with its figures.
Work was done on the branch `classification-experiments`.

### Key Requirements Given

| # | Requirement | Status |
|---|-------------|--------|
| 1 | Baseline 2 must use the alive fraction of the shown generation, not the trajectory's initial density | ✅ Fixed |
| 2 | At least 3 configurations, trained on `train`, compared on `val` | ✅ `cls_base`, `cls_low_lr`, `cls_wide` |
| 3 | Model and baselines 0–3 evaluated on `val` for every configuration | ✅ Done |
| 4 | Final model chosen **on validation only** | ✅ `cls_low_lr` |
| 5 | Test split run **exactly once**, model + baselines | ✅ Done |
| 6 | Report section with validation table, test table, learning curves, confusion matrix, discussion | ✅ Written |

### Baseline Fix (`cellab/nn_cls/data.py`)

The `density` column in `labels.csv` is the trajectory's **initial** density, so baseline 2 was artificially weak (≈ 0.41 macro-F1 in a quick check vs ≈ 0.65 in the pilot study):

```python
# before
density = float(row["density"])
# after
density = float(samples[sample_id].mean())
```

The same issue was reported for `cellab/nn_reg/data.py`.

### Validation Results

Shared settings: Adam, `weight_decay = 1e-4`, batch 128, seed 0, patience 10, CPU.

| Configuration | lr | Channels | Augment | Best epoch | Stopped | Val macro-F1 | Time |
|---|---:|---:|:---:|---:|---:|---:|---:|
| `cls_base` | 0.001 | 32 | yes | 9 | 19 | 0.7278 | 20 min |
| **`cls_low_lr`** | 0.0003 | 32 | yes | 21 | 31 | **0.7354** | 49 min* |
| `cls_wide` | 0.001 | 64 | no | 9 | 19 | 0.7286 | 74 min* |

\* run in parallel. Best baseline on validation: 0.6739 (pixel logistic regression).

`cls_wide` (no augmentation) reached the lowest training loss (≈ 0.40) but its validation score fluctuated more (0.64–0.73), a mild overfitting sign; a lower learning rate with augmentation worked best.

### Test Results (single run, `cls_low_lr`)

```powershell
python -m cellab.nn_cls.evaluate --data data/gol16_v1 --split test --checkpoint runs/cls_low_lr/best.pt --out runs/cls_test
```

| Model | Acc | Prec | Recall | F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Baseline 0 — majority | 0.7223 | 0.0000 | 0.0000 | 0.0000 | 0.4194 |
| Baseline 1 — random | 0.5978 | 0.2727 | 0.2689 | 0.2708 | 0.4966 |
| Baseline 2 — density logreg | 0.7710 | 0.6667 | 0.3505 | 0.4595 | 0.6571 |
| Baseline 3 — pixel logreg | 0.7717 | 0.6520 | 0.3812 | 0.4811 | 0.6673 |
| **CNN (`cls_low_lr`)** | **0.7992** | **0.6939** | **0.4952** | **0.5779** | **0.7231** |

Confusion matrix (test): TN 3 970, FP 364, FN 841, TP 825. The CNN beats every baseline (+5.6 macro-F1 points over the best one), mainly through higher recall on the positive class.

### Design Decisions

1. **No threshold tuning after the test run.** A decision threshold other than 0.5 could raise recall; it is mentioned in the report only as possible future work, since choosing it after seeing the test results would leak test information.
2. **Run artifacts stay local.** `runs/` is git-ignored; the numbers and figures needed for the report are copied into `reports/`.

### Verification

- `.\.venv\Scripts\python.exe -m pytest -q tests/test_nn_cls.py`: **5 passed** after the baseline fix.
- End-to-end smoke runs of `cellab.nn_cls` and `cellab.nn_reg` (3 epochs on a small dataset in the same format) completed and produced metrics and figures.
- All three trainings stopped through early stopping and saved `best.pt`, `history.csv`, `config.json`, `result.json` in `runs/cls_*/`.
- The test split was evaluated once, after the model choice.

### Files Created / Modified

| File | Purpose |
|------|---------|
| `cellab/nn_cls/data.py` | Baseline 2 uses the shown generation's alive fraction |
| `reports/sections/B_clasificare.md` | Section „3. Clasificare” of the D3 report |
| `reports/figures/cls_curves.png` | Training curves of the final model |
| `reports/figures/cls_confusion.png` | Test confusion matrix |
| `ai_logs/d3_B_experiments_log.md` | This log file |
