# 3. Clasificare

## Întrebarea

Pornind de la o singură generație Game of Life 16×16 (toroidală), modelul prezice dacă lumea
ajunge într-o stare stabilă (Q2) sau intră într-un ciclu (Q5) în cel mult `K = 20` generații
(`label = 1` dacă `steps_left <= 20`). Clasa pozitivă reprezintă aproximativ 28% din exemple,
de aceea metrica principală este **macro-F1**.

## Model și protocol

CNN cu patru straturi convoluționale 3×3 (`padding_mode="circular"`, pentru că lumea este
toroidală), fiecare cu BatchNorm și ReLU, urmate de pooling mediu și maxim global (concatenate),
un strat liniar de 64 de unități, ReLU, Dropout 0,3 și un neuron de ieșire (logit).
Antrenarea folosește `BCEWithLogitsLoss`, Adam (`weight_decay = 1e-4`), batch 128, seed 0 și
augmentare prin rotații de 90° și translații circulare (regula Game of Life este simetrică, deci
eticheta nu se schimbă). După fiecare epocă modelul este evaluat pe validare; păstrăm
checkpoint-ul cu cel mai bun macro-F1 și oprim după 10 epoci fără îmbunătățire (early stopping).

Baseline-uri: (0) clasa majoritară, (1) răspuns aleator cu probabilitatea clasei pozitive din
train, (2) regresie logistică pe procentul de celule vii al generației, (3) regresie logistică
pe cei 256 de pixeli.

## Experimente pe validare

Modelul final a fost ales **doar pe baza validării**; setul de test a fost rulat o singură dată,
la final.

| Configurație | lr | Canale | Augmentare | Epoca optimă | Oprit la | Val macro-F1 |
|---|---:|---:|:---:|---:|---:|---:|
| `cls_base` | 0.001 | 32 | da | 9 | 19 | 0.7278 |
| **`cls_low_lr`** | **0.0003** | **32** | **da** | **21** | **31** | **0.7354** |
| `cls_wide` | 0.001 | 64 | nu | 9 | 19 | 0.7286 |

Toate cele trei configurații depășesc baseline-urile pe validare (cel mai bun baseline:
0.6739, regresie logistică pe pixeli). Learning rate-ul mai mic a dat cel mai bun rezultat și a
continuat să se îmbunătățească mai mult timp (epoca 21). Rețeaua mai largă, fără augmentare,
a ajuns la cel mai mic loss de antrenare (≈ 0.40), dar scorul pe validare a oscilat mai mult
(0.64–0.73), un semn ușor de overfit: capacitatea în plus nu ajută, în timp ce augmentarea și un
lr mai mic ajută. Antrenarea pe CPU a durat între 20 și 74 de minute pe configurație (ultimele
două au rulat în paralel).

![Curbele de antrenare pentru modelul final](../figures/cls_curves.png)

## Rezultate pe test (o singură rulare, `cls_low_lr`)

Set de test: 6 000 de exemple din 1 500 de traiectorii nevăzute la antrenare, 27,8% pozitive.

| Model | Acuratețe | Precizie | Recall | F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Baseline 0: clasa majoritară | 0.7223 | 0.0000 | 0.0000 | 0.0000 | 0.4194 |
| Baseline 1: aleator stratificat | 0.5978 | 0.2727 | 0.2689 | 0.2708 | 0.4966 |
| Baseline 2: log. regr. pe densitate | 0.7710 | 0.6667 | 0.3505 | 0.4595 | 0.6571 |
| Baseline 3: log. regr. pe pixeli | 0.7717 | 0.6520 | 0.3812 | 0.4811 | 0.6673 |
| **CNN (`cls_low_lr`)** | **0.7992** | **0.6939** | **0.4952** | **0.5779** | **0.7231** |

CNN-ul bate toate baseline-urile la toate metricile pentru clasa pozitivă. Față de cel mai bun
baseline, câștigă **+5,6 puncte macro-F1** (0.7231 față de 0.6673) și +9,7 puncte F1 pe clasa
pozitivă. Scorul pe test (0.7231) este apropiat de cel pe validare (0.7354), deci alegerea pe
validare nu a supraestimat mult performanța.

![Matricea de confuzie pe test](../figures/cls_confusion.png)

| | Prezis 0 | Prezis 1 |
|---|---:|---:|
| **Real 0** | 3 970 | 364 |
| **Real 1** | 841 | 825 |

## Discuție

Câștigul vine în principal din **recall**: CNN-ul recunoaște 49,5% din lumile care se vor
stabiliza în ≤ 20 de generații, față de 35–38% pentru baseline-uri, la o precizie similară sau
mai bună. Filtrele convoluționale circulare detectează structuri locale (blocuri stabile,
oscilatoare, zone încă active), informație pe care densitatea sau un model liniar pe pixeli nu o
pot surprinde.

Principala sursă de erori sunt falsurile negative (841): jumătate din exemplele pozitive sunt
clasificate ca „mai durează”. Probabil multe sunt aproape de prag (`steps_left` puțin sub 20) sau
conțin o mică zonă activă care se stinge, greu de distins de una care mai evoluează mult.
Pragul de decizie 0,5 favorizează clasa majoritară; un prag ales pe validare ar putea crește
recall-ul (posibilă îmbunătățire, neaplicată aici ca să nu modificăm protocolul după test).

**Limite:** o singură dimensiune a lumii (16×16), un singur automat, un singur prag `K = 20` și
un singur seed de antrenare per configurație.
