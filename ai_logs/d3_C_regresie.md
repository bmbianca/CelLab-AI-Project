# Log AI — D3, Persoana C (regresie)

## Cererea

Am cerut ajutor pentru partea C din ghidul Livrabilului 3: loader pentru datele de
regresie, CNN toroidal, baseline-uri, metrici, antrenare cu early stopping și
artefactele necesare evaluării/raportării.

## Decizii acceptate

- Ținta este `log1p(steps_left)`; loader-ul returnează imaginile `float32` cu forma
  `(n, 1, 16, 16)`, ținta `float32` și densitatea.
- Modelul folosește convoluții circulare, pooling mediu/max global și un output real.
- Se păstrează cele trei baseline-uri din ghid și se raportează MAE atât pe ținta
  logaritmică, cât și după conversia în generații.
- Antrenarea selectează checkpoint-ul doar pe MSE de validare și nu citește split-ul
  de test.
- Rezultatele pe setul real rămân necompletate până când setul A este disponibil;
  nu se inventează scoruri.

## Modificări

- Adăugate `cellab/nn_reg/data.py`, `model.py`, `baselines.py`, `evaluate.py` și
  `train.py`.
- Adăugat `tests/test_nn_reg.py` cu date sintetice, test de invarianță la roll,
  verificarea baseline-urilor și smoke test pentru checkpoint/history.
- Adăugate dependențele PyTorch, scikit-learn și matplotlib în `requirements.txt`.
- Adăugată secțiunea de raport cu procedura și locuri explicite pentru rezultatele
  care trebuie măsurate ulterior pe setul real.

## Verificare efectuată

- `python -m pytest -q tests/test_nn_reg.py`: 5 passed.
- `python -m pytest -q`: 83 passed.
- Am verificat și `--help` pentru ambele module CLI.
- Testele folosesc un mini-set sintetic; datasetul real `data/gol16_v1/` nu există
  în workspace, deci experimentele pe validare și testul final nu au fost rulate.

Experimentele recomandate și comenzile pentru validare/test sunt documentate în
`reports/sections/C_regresie.md`.
