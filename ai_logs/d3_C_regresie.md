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
- Mini-setul real contine 2.000 exemple, iar setul final contine 39.998 exemple.
- Baseline-urile pe validarea mini-setului au obtinut MSE 1.3669, 1.1070 și
  1.4663.
- Cele trei configuratii finale au obtinut pe validare MSE 0.779021 la epoca 33,
  0.788314 la epoca 33 și 0.829241 la epoca 11.
- Modelul ales este `runs/reg_base/best.pt`.
- Densitatea baseline-ului este calculata din imaginea curenta
  (`float(samples[sample_id].mean())`) si nu din densitatea traiectoriei initiale.
- Pe validare, modelul a obtinut MSE 0.7790, MAE 0.7099, R² 0.4552 și MAE real
  41.3088 generatii.
- Pe test, rulat o singura data, modelul a obtinut MSE 0.8087, MAE 0.7233,
  R² 0.4437 și MAE real 43.5242 generatii.
- Baseline 0 a obtinut pe test MSE 1.4538, baseline 1 MSE 1.2087, iar baseline 2
  MSE 1.2139.
- Rezultatele și graficele sunt salvate in `runs/reg_tes/`.

Experimentele recomandate și comenzile pentru validare/test sunt documentate în
`reports/sections/C_regresie.md`.
