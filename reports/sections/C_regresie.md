# 4. Regresie

## Întrebarea și ținta

Pornind de la o singură generație Game of Life 16×16, modelul estimează peste câte
generații ajunge simularea într-o stare stabilă sau într-un ciclu. Ținta antrenată
este `y = log(1 + steps_left)`. Split-ul este făcut pe `traj_id`, astfel încât
exemplele aceleiași traiectorii să nu ajungă în seturi diferite.

## Model și protocol

Modelul este un CNN cu patru straturi convoluționale 3×3, padding circular, Batch
Normalization și ReLU. Canalele implicite sunt 32, 64, 64, 64. Pooling-ul mediu
global și pooling-ul maxim global sunt concatenate, apoi urmează un strat liniar
de 64 de unități, ReLU, Dropout 0,3 și un neuron de regresie fără activare finală.
Se folosește Adam (`lr=0,001`, `weight_decay=0,0001`), batch 128, MSELoss și
augmentare opțională prin rotații de 90° și translații circulare. Early stopping
urmărește MSE pe validare, cu răbdare 10; checkpoint-ul ales este `best.pt`.

Baseline-urile sunt media țintei din train (DummyRegressor), regresie liniară pe
density și Ridge pe cei 256 de pixeli. Raportăm MSE, MAE și R² în spațiul logaritmic,
precum și MAE în generații după transformarea `exp(y) - 1`.

## Experimente pe validare

Completați tabelul numai după rularea configurațiilor de mai jos. Modelul final se
alege după MSE pe validare; setul de test nu se folosește pentru selecție.

| Configurație | Epoca optimă | MSE validare |
|---|---:|---:|
| `reg_base`: 32 canale, lr 0,001, cu augmentare | 33 | 0,779021 |
| `reg_low_lr`: 32 canale, lr 0,0003, cu augmentare | 33 | 0,788314 |
| `reg_wide`: 64 canale, lr 0,001, fara augmentare | 11 | 0,829241 |

Rulările de mai jos oferă trei configurații diferite. Completați epoca cu cel mai
bun MSE pentru fiecare run:

```powershell
python -m cellab.nn_reg.train --data data/gol16_v1 --out runs/reg_base --seed 0 --channels 32 --lr 0.001 --augment
python -m cellab.nn_reg.train --data data/gol16_v1 --out runs/reg_low_lr --seed 0 --channels 32 --lr 0.0003 --augment
python -m cellab.nn_reg.train --data data/gol16_v1 --out runs/reg_wide --seed 0 --channels 64 --lr 0.001

python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split val --checkpoint runs/reg_base/best.pt --out runs/reg_base/validation
python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split val --checkpoint runs/reg_low_lr/best.pt --out runs/reg_low_lr/validation
python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split val --checkpoint runs/reg_wide/best.pt --out runs/reg_wide/validation
```

Prima evaluare raportează baseline-urile pe validare; evaluările următoare refac
baseline-urile identic din train și adaugă predicțiile CNN-ului.

## Rezultate finale pe test

Comanda de mai jos a fost rulata o singura data dupa alegerea checkpoint-ului.
Rezultatele sunt salvate in `runs/reg_tes/metrics.csv`, iar graficele sunt in
`runs/reg_tes/prediction_vs_truth.png` și `runs/reg_tes/training_curves.png`.

```powershell
python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split test --checkpoint runs/reg_base/best.pt --out runs/reg_test
```

| Model | MSE | MAE | R² | MAE (generații) |
|---|---:|---:|---:|---:|
| Baseline 0 — media | 1,4538 | 0,9537 | -0,0001 | 48,8663 |
| Baseline 1 — density | 1,2087 | 0,8913 | 0,1685 | 48,0416 |
| Baseline 2 — Ridge pixeli | 1,2139 | 0,8923 | 0,1649 | 48,1497 |
| CNN ales pe validare | 0,8087 | 0,7233 | 0,4437 | 43,5242 |

Modelul final este `runs/reg_base/best.pt`. Celelalte configuratii au fost comparate
doar pe validare, iar setul de test a fost evaluat o singura data dupa alegerea
modelului. CNN-ul bate toate cele trei baseline-uri la MSE, MAE, R² și MAE în
generații pe test.
