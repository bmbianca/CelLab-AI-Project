# Livrabil 3 — Predicția evoluției în Game of Life 16×16 toroidal

## 1. Întrebarea de cercetare

Pornind de la o singură stare observată a unui automat celular **Game of Life** pe o grilă **16×16 toroidală** (vecinătate Moore), dorim să anticipăm comportamentul asimptotic al traiectoriei fără a rula simularea completă până la convergență. Problema leagă direct două întrebări fundamentale ale proiectului CelLab:

- **Q2 (stabilizare):** la ce generație `t_enter` intră lumea într-o stare stabilă (`period == 1`)?
- **Q5 (ciclu periodic):** la ce generație `t_enter` intră lumea într-un ciclu periodic (`period >= 2`) și cu ce perioadă?

Pentru orice cadru extras la generația `t` (`0 <= t <= t_enter`), definim numărul de generații rămase până la intrarea în atractor ca `steps_left = t_enter - t`. De aici rezultă cele două sarcini de predicție:

1. **Sarcina principală — clasificare binară (`cellab.nn_cls`):** o configurație curentă va intra într-o stare stabilă sau într-un ciclu în cel mult `K = 20` generații (`label = 1` dacă `steps_left <= 20`, altfel `0`)?
2. **Sarcina secundară — regresie (`cellab.nn_reg`):** estimarea timpului rămas până la atractor folosind ținta transformată logaritmic `y = log(1 + steps_left)`.

### De ce prezicem din snapshot-uri de traiectorie și nu din generația 0

Într-un experiment pilot realizat pentru alegerea formulării problemei, s-a comparat predicția pornind exclusiv de la configurația inițială aleatorie (`t = 0`) față de predicția pornind de la o generație intermediară extrasă de pe traiectorie (metrica de comparație fiind **macro-F1** pe setul de test):

| Formulare | Clasa majoritară | Regresie logistică pe densitate | Regresie logistică pe pixeli | CNN mic |
|---|---:|---:|---:|---:|
| Din generația 0 (`se repetă în ≤ 100 gen.?`) | 0.34 | 0.52 | 0.52 | 0.52 |
| Din o generație oarecare (`stabil/ciclu în ≤ 20 gen.?`) | 0.42 | 0.65 | 0.66 | 0.72 |

În formularea din generația 0, CNN-ul (`0.52`) nu depășește baseline-urile lineare pe densitate sau pixeli (`0.52`), deoarece grila inițială este zgomot Bernoulli i.i.d. lipsit de structură spațială corelată, iar evoluția Game of Life prezintă sensibilitate haotică la perturbații locale pe orizont lung. În schimb, snapshot-urile intermediare din traiectorie conțin structuri emergente — blocuri, oscilatoare, planoare, regiuni deja stabilizate sau frontiere active aflate în disipare — pe care filtrele convoluționale toroidale ale unui CNN le pot recunoaște pentru a depăși clar modelele bazate doar pe densitate sau pixeli independenți (`0.72` vs. `0.66`).

---

## 2. Setul de date

Setul de date complet este stocat în directorul `data/gol16_v1/` și a fost generat determinist cu `seed = 0` folosind `cellab/dataset.py`:

- **Traiectorii simulate:** `10.000` traiectorii independente (`num_trajectories = 10000`, `skipped_trajectories = 0`), fiecare pornită cu o densitate inițială țintă eșantionată uniform în intervalul `[0.15, 0.50]` și seed determinist `traj_seed = seed + traj_id`.
- **Orizont și detecție:** fiecare traiectorie este simulată până la `T_max = 1000` generații cu `cellab.analysis.first_repeat`, identificând exact `t_enter` și `period` prin hash-urile BLAKE2b ale grilelor.
- **Eșantionare:** din fiecare traiectorie se extrag aleatoriu până la `4` generații distincte (`min(4, t_enter + 1)`) din `[0, t_enter]`. Deoarece toate cele `10.000` de traiectorii au convers în limita `T_max = 1000` (două traiectorii având `t_enter = 2`, deci doar 3 cadre disponibile), rezultă **`39.998` de eșantioane** (`16 × 16`, `uint8` cu `0 = DEAD`, `1 = ALIVE`), cu o proporție a clasei pozitive (`steps_left <= 20`) de **`27,68%`** (`positive_ratio = 0.2768`).
- **Timp de generare măsurat (`data/gol16_v1/meta.json`):** `85.41 s` (`8.54 ms / traiectorie`).

### Metodologia de împărțire (Train / Val / Test)

Împărțirea în **70% `train` / 15% `val` / 15% `test`** este realizată **strict la nivel de `traj_id`**: identificatorii unici de traiectorie sunt amestecați determinist cu `seed = 0`, apoi toate snapshot-urile aceleiași traiectorii primesc același split:

- `train`: **27.998** exemple (**7.000** traiectorii)
- `val`: **6.000** exemple (**1.500** traiectorii)
- `test`: **6.000** exemple (**1.500** traiectorii)

O împărțire aleatorie direct la nivel de eșantion ar produce scurgeri de date (*data leakage*), deoarece snapshot-urile provenite din aceeași traiectorie sunt corelate temporal, împărtășesc aceleași valori `t_enter` și `period` și conțin configurații locale foarte apropiate; astfel, rețeaua ar obține scoruri artificial ridicate memorând traiectoriile din antrenare în locul generalizării pe lumi noi.

### Analiza exploratorie a distribuțiilor

![Distribuția timpului de intrare în regim t_enter](figures/data_t_enter.png)

Distribuția lui `t_enter` peste cele 10.000 de traiectorii este puternic asimetrică la dreapta (interval `[2, 847]`), cu o **mediană de `102.0` generații** și o **medie de `131.78` generații**. Nicio traiectorie nu a depășit pragul `T_max = 1000`.

![Distribuția perioadelor atractorilor](figures/data_periods.png)

Majoritatea traiectoriilor se stabilizează într-un punct fix (`1 (stabil)`: `5.991` traiectorii, `59.91%`) sau într-un oscilator de perioadă 2 (`2 (oscilator)`: `3.793` traiectorii, `37.93%`). Aproximativ `1.98%` (`198` traiectorii) converg la un planor toroidal cu perioadă `64`, iar numai `0.18%` (`18` traiectorii) intră în alte cicluri periodice (perioade observate: `3` și `32`).

![Distribuția claselor pe split-uri train, val și test](figures/data_splits.png)

Proporția clasei pozitive (`label = 1`, `steps_left <= 20`) rămâne consistentă între partiții: **`27.5%`** în `train` (`7.711` pozitive din `27.998`), **`28.2%`** în `val` (`1.694` din `6.000`) și **`27.8%`** în `test` (`1.666` din `6.000`), confirmând că împărțirea pe `traj_id` păstrează echilibrul claselor.

![Distribuția steps_left și pragul K=20](figures/data_steps_left.png)

Variabila `steps_left` acoperă intervalul `[0, 755]` (mediană `44.0`, medie `65.94`), cu o concentrare accentuată în apropierea atractorului: **`27.68%`** dintre eșantioane se află la cel mult `K = 20` generații de intrarea în regim stabil sau periodic.

### Benchmark de performanță la generare

Rularea benchmark-ului cu `scripts/dataset_stats.py` (în directoare temporare, `seed = 0`, `T_max = 1000`, `snapshots = 4`) confirmă scalarea liniară a timpului de simulare la ~`8.4–8.7 ms / traiectorie`:

| N | Timp total (s) | ms / traiectorie |
|---:|---:|---:|
| 1000 | 8.66 | 8.66 |
| 5000 | 42.03 | 8.41 |
| 10000 | 84.18 | 8.42 |

### Locație și regenerare

Setul de date complet se află în `data/gol16_v1/` (documentat în [`../data/README.md`](../data/README.md)) și poate fi regenerat identic din rădăcina repository-ului cu comanda:

```powershell
python scripts/generate_dataset.py --n 10000 --size 16 --tmax 1000 --k 20 --snapshots 4 --seed 0 --out data/gol16_v1
```

---

## 3. Clasificare

### Întrebarea

Pornind de la o singură generație Game of Life 16×16 (toroidală), modelul prezice dacă lumea
ajunge într-o stare stabilă (Q2) sau intră într-un ciclu (Q5) în cel mult `K = 20` generații
(`label = 1` dacă `steps_left <= 20`). Clasa pozitivă reprezintă aproximativ 28% din exemple,
de aceea metrica principală este **macro-F1**.

### Model și protocol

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

### Experimente pe validare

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

![Curbele de antrenare pentru modelul final](figures/cls_curves.png)

### Rezultate pe test (o singură rulare, `cls_low_lr`)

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

![Matricea de confuzie pe test](figures/cls_confusion.png)

| | Prezis 0 | Prezis 1 |
|---|---:|---:|
| **Real 0** | 3 970 | 364 |
| **Real 1** | 841 | 825 |

### Discuție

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

---

## 4. Regresie

> *Secțiune de completat în Ziua 7 cu rezultatele experimentale ale Persoanei C (`cellab.nn_reg`, vezi și [`sections/C_regresie.md`](sections/C_regresie.md)).*

---

## 5. Concluzii și limite

> *Secțiune de completat în Ziua 7 după integrarea rezultatelor de clasificare și regresie.*

---

## 6. Logurile AI

> *Secțiune de completat în Ziua 7 cu sinteza și trimiterile către fișierele din [`../ai_logs/`](../ai_logs/).*
