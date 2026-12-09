# AI Log — Deliverable 3 (Person B, Steps B1–B4): Classification CNN, Baselines, Training & Evaluation

**Date**: 2026-12-07T18:20:00+02:00  
**Model**: Claude Opus 5.5  
**Author**: Claude (AI Coding Assistant)

---

## Prompt Summary

Implemented Person B's Deliverable 3 classification package (`cellab/nn_cls/`) and its pytest suite (`tests/test_nn_cls.py`), following section 8 of the D3 task guide. The model answers the main research question (Q2 + Q5): given a single 16×16 toroidal Game of Life generation, will the world reach a stable state or enter a cycle within `K = 20` generations (`label = 1` iff `steps_left <= 20`)? The regression package (`cellab/nn_reg/`) was used as a style reference only and was not modified.

### Key Requirements Given

| # | Requirement | Status |
|---|-------------|--------|
| 1 | **B1** — `load_split(data_dir, split)` reading `samples.npz` + `labels.csv`, returning `X` (`float32`, `(n, 1, 16, 16)`), `y` (`0/1`) and `density` | ✅ Implemented |
| 2 | Validate split name, required columns, `sample_id` range, duplicates and binary labels | ✅ Implemented |
| 3 | **B2** — `CNNClassifier`: 4 × [Conv 3×3, `padding_mode="circular"`, BatchNorm, ReLU] → global avg ‖ max pooling → Linear 64 → ReLU → Dropout 0.3 → 1 logit | ✅ Implemented |
| 4 | Output invariant to circular translations (`torch.roll`) in `eval` mode | ✅ Verified |
| 5 | **B3** — Baselines 0–3: majority class, stratified random, logistic regression on density, logistic regression on 256 pixels | ✅ Implemented |
| 6 | `scores(y_true, y_pred)` → accuracy, precision, recall, F1, macro-F1 (`sklearn.metrics`) | ✅ Implemented |
| 7 | **B4** — `train.py`: `BCEWithLogitsLoss`, Adam (`weight_decay = 1e-4`), batch 128, 90° rotations + circular shifts augmentation, early stopping on validation macro-F1 (patience 10), `best.pt`, `history.csv`, `config.json`, `result.json` | ✅ Implemented |
| 8 | `evaluate.py` CLI: model + baselines on `val` or `test`, saving `metrics.csv`, `confusion_matrix.csv/.png`, `training_curves.png` | ✅ Implemented |
| 9 | Training never reads the `test` split | ✅ Verified |

### Signatures

```python
def load_split(data_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

class CNNClassifier(nn.Module):
    def __init__(self, channels: int = 32) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...   # (batch,) logits

def fit_baselines(x_train, y_train, density_train, seed: int = 0) -> BaselineModels: ...
def predict_baselines(models: BaselineModels, x, density) -> dict[str, np.ndarray]: ...
def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]: ...
def train_model(...) -> dict: ...   # CLI: --data --out --lr --channels --augment --seed --epochs --patience --batch-size
```

### Design Decisions

1. **Same layout as the regression package.**  
   `data.py` / `model.py` / `baselines.py` / `train.py` / `evaluate.py` mirror `cellab/nn_reg/`, so both experiments are run and read the same way; the two packages share no code and stay independent.
2. **Circular padding + global pooling.**  
   The world is toroidal, so convolutions use `padding_mode="circular"`; combined with global average and max pooling, the prediction does not depend on where a structure sits on the grid.
3. **Validation-only model selection.**  
   `train.py` loads only `train` and `val`; the best checkpoint is chosen by validation macro-F1 (the main metric, since only ≈ 28% of samples are positive). The `test` split is used only by `evaluate.py --split test`.
4. **Density feature for baseline 2.**  
   The density was initially read from the `density` column of `labels.csv`. This was later found to be the trajectory's initial density rather than the shown generation's alive fraction, and was corrected in step B5 (see `d3_B_experiments_log.md`).

### Verification

- `.\.venv\Scripts\python.exe -m pytest -q tests/test_nn_cls.py`: **5 passed** (loader on a synthetic dataset folder, invalid split/labels, output shape + `torch.roll` invariance, baselines + scores, training → checkpoint/history → evaluation).
- `.\.venv\Scripts\python.exe -m pytest -q`: **88 passed** (whole project).
- `--help` checked for `cellab.nn_cls.train` and `cellab.nn_cls.evaluate`.

### Files Created

| File | Purpose |
|------|---------|
| `cellab/nn_cls/__init__.py` | Package for the classification experiment (stable/cycle within 20 generations) |
| `cellab/nn_cls/data.py` | `load_split` loader for `samples.npz` + `labels.csv` |
| `cellab/nn_cls/model.py` | `CNNClassifier` with circular padding and a single logit output |
| `cellab/nn_cls/baselines.py` | Baselines 0–3 (`fit_baselines`, `predict_baselines`) |
| `cellab/nn_cls/train.py` | Training loop with augmentation, early stopping and run artifacts |
| `cellab/nn_cls/evaluate.py` | `scores` + CLI for metrics, confusion matrix and training curves |
| `tests/test_nn_cls.py` | Pytest suite on synthetic data |
| `ai_logs/d3_B_classification_log.md` | This log file |
