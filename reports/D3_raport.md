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

### Întrebarea și ținta

Pornind de la o singură generație Game of Life 16×16 (toroidală), modelul estimează peste câte
generații ajunge simularea într-o stare stabilă (Q2) sau într-un ciclu periodic (Q5). Ținta
antrenată este transformată logaritmic: `y = log(1 + steps_left)`. Split-ul (`27.998` train,
`6.000` val, `6.000` test) este realizat strict la nivel de `traj_id`, astfel încât exemplele
provenite din aceeași traiectorie să nu ajungă în seturi diferite.

### Model și protocol

Modelul (`CNNRegressor`, `cellab.nn_reg`) este un CNN cu patru straturi convoluționale 3×3
(`padding_mode="circular"`, pentru geometria toroidală), fiecare urmat de `BatchNorm2d` și `ReLU`
(canale implicite `32, 64, 64, 64`). Pooling-ul mediu global și pooling-ul maxim global sunt
concatenate, apoi urmează un strat liniar de `64` unități, `ReLU`, `Dropout(0.3)` și un neuron
de regresie fără activare finală.

Antrenarea folosește `MSELoss`, Adam (`weight_decay = 1e-4`), batch `128`, `seed = 0` și
augmentare opțională prin rotații de 90° și translații circulare. Early stopping urmărește **MSE
pe validare**, cu răbdare `10` epoci; checkpoint-ul cu cel mai bun MSE pe validare este salvat ca
`best.pt`.

Baseline-urile sunt: (0) media țintei din `train` (`DummyRegressor`), (1) regresie liniară pe
densitatea de celule vii a generației curente (`mean(X[sample_id])`) și (2) regresie Ridge pe
cei 256 de pixeli. Raportăm `MSE`, `MAE` și `R²` în spațiul logaritmic, precum și `MAE` în
generații după transformarea inversă `exp(y) - 1`.

### Experimente pe validare

Modelul final a fost ales **exclusiv pe baza MSE de validare**; setul de test nu a fost folosit
pentru selecție.

| Configurație | lr | Canale | Augmentare | Epoca optimă | Val MSE |
|---|---:|---:|:---:|---:|---:|
| **`reg_base`** | **0.001** | **32** | **da** | **33** | **0.779021** |
| `reg_low_lr` | 0.0003 | 32 | da | 33 | 0.788314 |
| `reg_wide` | 0.001 | 64 | nu | 11 | 0.829241 |

Configurația **`reg_base`** (`32` canale, `lr = 0.001`, cu augmentare) obține cel mai bun scor
pe validare (`MSE = 0.779021` la epoca `33`, oprindu-se după `10` epoci fără îmbunătățire; pe
validare a atins și `MAE = 0.7099`, `R² = 0.4552`, `MAE = 41.3088` generații). Reducerea ratei de învățare
(`reg_low_lr`) obține un MSE foarte apropiat (`0.788314` la epoca `33`), în timp ce rețeaua mai
largă fără augmentare (`reg_wide`, `64` canale) se oprește mai devreme (epoca optimă `11`) la un
MSE vizibil mai slab (`0.829241`), confirmând utilitatea augmentărilor geometrice toroidale.

![Curbele de antrenare pentru modelul final de regresie](figures/reg_curves.png)

### Rezultate pe test (o singură rulare, `reg_base`)

Evaluarea finală a fost rulată o singură dată pe setul de test (`6.000` de exemple din `1.500` de
traiectorii nevăzute la antrenare) cu checkpoint-ul selectat pe validare (`runs/reg_base/best.pt`):

| Model | MSE | MAE | R² | MAE (generații) |
|---|---:|---:|---:|---:|
| Baseline 0 — media | 1.4538 | 0.9537 | -0.0001 | 48.8663 |
| Baseline 1 — regresie liniară pe densitate | 1.2087 | 0.8913 | 0.1685 | 48.0416 |
| Baseline 2 — Ridge pe pixeli | 1.2139 | 0.8923 | 0.1649 | 48.1497 |
| **CNN (`reg_base`)** | **0.8087** | **0.7233** | **0.4437** | **43.5242** |

CNN-ul depășește toate cele trei baseline-uri la toate metricile evaluate: reduce `MSE` de la
`1.2087` (cel mai bun baseline, pe densitate) la **`0.8087`**, scade `MAE` logaritmic de la
`0.8913` la **`0.7233`**, crește **`R²`** de la `0.1685` la **`0.4437`** și reduce `MAE` în
generații de la `48.0416` la **`43.5242`**. Performanța pe test (`MSE = 0.8087`, `R² = 0.4437`)
este apropiată de cea obținută pe validare (`MSE = 0.7790`, `R² = 0.4552`), indicând o
generalizare consistentă pe traiectorii noi.

![Predicții vs. valori reale în generații pe setul de test](figures/reg_scatter.png)

### Discuție

Avantajul net față de modelele liniare pe densitate și pe pixeli (`R² = 0.4437` vs. `0.1685`)
arată că filtrele convoluționale circulare extrag structuri spațiale locale relevante pentru durata
rămasă până la atractor (configurații stabile, oscilatoare, zone active reziduale).

Totuși, diagrama de dispersie în generații (`figures/reg_scatter.png`) arată că predicțiile
modelului se concentrează în intervalul `~0–115` generații chiar și atunci când traiectoriile
reale mai au `200–700` de pași până la stabilizare sau ciclu. Acest fenomen reflectă comprimarea
spre valori medii produsă de optimizarea `MSE` în spațiul logaritmic `log(1 + steps_left)`
(amplificată la reconversia `exp(y) - 1`), precum și dificultatea intrinsecă de a estima exact
orizonturi lungi în Game of Life pornind de la o singură stare statică.

**Limite:** o singură dimensiune a grilei (16×16 toroidală), un singur automat (`game_of_life`),
antrenarea exclusivă pe ținta logaritmică cu `MSELoss` și un singur seed per configurație (vezi și
secțiunea sursă [`sections/C_regresie.md`](sections/C_regresie.md)).

---

## 5. Concluzii și limite

### Concluzii principale

1. **Formularea pe snapshot-uri intermediare face problema predictibilă.** Spre deosebire de predicția din generația inițială aleatorie (`t = 0`), unde CNN-ul nu depășește baseline-urile liniare (`macro-F1 = 0.52`), cadrele prelevate pe parcursul evoluției conțin structuri locale emergente (blocuri stabile, oscilatoare, zone active în curs de disipare) din care modelul extrage semnal util atât pentru **Q2/Q5 clasificare** (`steps_left <= 20`), cât și pentru **regresie** (`log(1 + steps_left)`).
2. **Arhitectura toroidală cu convoluții circulare depășește clar toate baseline-urile.** Pe cele `6.000` de eșantioane de test din `1.500` de traiectorii nevăzute (`data/gol16_v1/`):
   - În **clasificare**, `cls_low_lr` obține **`macro-F1 = 0.7231`** (`Accuracy = 0.7992`, `F1 = 0.5779`, `Recall = 0.4952`), cu **`+5,6` puncte macro-F1** peste cel mai bun baseline (`0.6673`, regresie logistică pe pixeli) și `+6,6` puncte peste regresia logistică pe densitate (`0.6571`), în principal datorită creșterii recall-ului pe clasa pozitivă (`49,5%` vs. `35–38%`).
   - În **regresie**, `reg_base` obține **`MSE = 0.8087`**, **`MAE = 0.7233`**, **`R² = 0.4437`** și **`MAE = 43.5242` generații**, depășind net cel mai bun baseline (`Baseline 1 — regresie liniară pe densitate`: `MSE = 1.2087`, `R² = 0.1685`, `MAE = 48.0416` generații).
3. **Augmentările geometrice ale regulii Game of Life sunt mai eficiente decât mărirea capacității.** În ambele sarcini, configurațiile cu `32` de canale și augmentare prin rotații de 90° și translații circulare (`cls_low_lr`, `reg_base`) au obținut cel mai bun scor pe validare și au generalizat consistent pe test, în timp ce variantele mai largi fără augmentare (`cls_wide`, `reg_wide`, `64` canale) au oscilat mai mult sau s-au oprit prematur cu performanță mai slabă.
4. **Protocol experimental curat și fără scurgeri de date.** Split-ul `70% / 15% / 15%` (`27.998 / 6.000 / 6.000`) a fost izolat strict la nivel de `traj_id`, baseline-urile pe densitate au fost corectate în ambele pachete pentru a folosi fracția de celule vii a cadrului curent (`mean(X[sample_id])`), selecția modelelor s-a făcut exclusiv pe `val`, iar split-ul `test` a fost evaluat o singură dată per sarcină.

### Limite și direcții viitoare

- **Domeniu restrâns:** Experimentele acoperă un singur automat (`game_of_life`), o singură dimensiune a grilei (`16×16` toroidală), densități inițiale în `[0.15, 0.50]` și un singur prag de clasificare (`K = 20`); extrapolarea la grile mai mari, frontiere fixe sau alte automate din bibliotecă (`brians_brain`, `forest_fire`) nu a fost testată.
- **Un singur snapshot static:** Dintr-un singur cadru fără context temporal (de exemplu `2–4` generații consecutive), orientarea planoarelor și evoluția pe termen lung rămân parțial ambigue; aceasta explică atât falsurile negative din clasificare (`841` exemple cu prag fix `0,5`), cât și comprimarea predicțiilor de regresie spre `~0–115` generații pentru traiectorii reale care ajung la `200–700` de generații.
- **Un singur seed de antrenare și funcție de pierdere fixă:** Configurațiile neurale au fost rulate cu un singur seed (`seed = 0`), fără estimarea varianței între rulări; calibrarea pragului de clasificare pe `val` și funcții de pierdere mai puțin sensibile la comprimarea cozilor mari în regresie rămân direcții deschise pentru lucrări viitoare.

---

## 6. Logurile AI

Toate interacțiunile și deciziile de proiectare asistate de AI sunt documentate în [`../ai_logs/`](../ai_logs/).

### Livrabilul 3 (Analiză, set de date, documentație și experimente ML)

| Fișier | Rol / Autor | Rezumat |
|---|---|---|
| [`d3_A_analysis_log.md`](../ai_logs/d3_A_analysis_log.md) | Persoana A | Implementarea `cellab/analysis.py` (`first_repeat`, `when_stable` Q2, `enters_cycle` Q5) și a celor 19 teste din `tests/test_analysis.py`. |
| [`d3_A_dataset_log.md`](../ai_logs/d3_A_dataset_log.md) | Persoana A | Implementarea generatorului determinist `cellab/dataset.py`, a CLI-ului `scripts/generate_dataset.py`, a suitei `tests/test_dataset.py` (7 teste) și a mini-setului `data/gol16_mini/`. |
| [`d3_A_stats_log.md`](../ai_logs/d3_A_stats_log.md) | Persoana A | Scriptul `scripts/dataset_stats.py`, generarea graficelor exploratorii `data_*.png` (300 DPI) și benchmark-ul de scalabilitate (`timing_table.md`). |
| [`d3_A_docs_log.md`](../ai_logs/d3_A_docs_log.md) | Persoana A | Documentația setului `data/gol16_v1/` în `data/README.md` și adăugarea secțiunii Deliverable 3 în `README.md`. |
| [`d3_A_report_log.md`](../ai_logs/d3_A_report_log.md) | Persoana A | Redactarea secțiunilor 1 și 2 din `reports/D3_raport.md` pe baza statisticilor reale din `meta.json` și `timing_table.md`. |
| [`d3_B_classification_log.md`](../ai_logs/d3_B_classification_log.md) | Persoana B | Implementarea pachetului `cellab/nn_cls/` (`data.py`, `model.py`, `baselines.py`, `train.py`, `evaluate.py`) și a testelor `tests/test_nn_cls.py` (5 teste). |
| [`d3_B_experiments_log.md`](../ai_logs/d3_B_experiments_log.md) | Persoana B | Corectarea baseline-ului de densitate, rularea configurațiilor de clasificare pe `data/gol16_v1/`, evaluarea unică pe test (`cls_low_lr`), generarea figurilor și redactarea secțiunii 3. |
| [`d3_C_regresie.md`](../ai_logs/d3_C_regresie.md) | Persoana C | Implementarea pachetului `cellab/nn_reg/` și a `tests/test_nn_reg.py` (5 teste), corectarea baseline-ului de densitate, experimentele pe `data/gol16_v1/`, evaluarea pe test (`reg_base`), figurile de regresie și `reports/sections/C_regresie.md`. |

### Livrabilele 1 și 2 (Fundația arhitecturală și motorul de simulare)

| Fișier | Componentă | Rezumat |
|---|---|---|
| [`model_prompt_log.md`](../ai_logs/model_prompt_log.md) | Modelul de date | Specificația Pydantic v2 (`Automaton`, `Rule`, `Condition`) din `cellab/model.py`, fără hardcodări de automate sau stări. |
| [`library_initial_world.md`](../ai_logs/library_initial_world.md) | Bibliotecă & parser | Biblioteca JSON (`game_of_life`, `brians_brain`, `forest_fire`), `cellab/library.py`, `cellab/world.py` și verificarea parser-ului offline cu Ollama (`qwen2.5:7b`). |
| [`2026-10-31_member3_experiment_storage_cli.md`](../ai_logs/2026-10-31_member3_experiment_storage_cli.md) | Experimente & CLI | Salvarea/reluarea reproductibilă a stării RNG (`cellab/experiment.py`, `cellab/storage.py`) și comenzile CLI din `cellab/cli.py`. |
| [`engine_count_neighbors_log.md`](../ai_logs/engine_count_neighbors_log.md) | Motor (`count_neighbors`) | Numărarea vectorizată a vecinilor prin `scipy.signal.convolve2d` pentru Moore, Von Neumann și 1-D (`toroidal` / `fixed`). |
| [`engine_step_log.md`](../ai_logs/engine_step_log.md) | Motor (`step`) | Evaluarea vectorizată a regulilor cu măști booleene și prioritate la prima regulă potrivită (`changed_mask`). |
| [`engine_run_log.md`](../ai_logs/engine_run_log.md) | Motor (`run`) | Bucla reproductibilă de simulare cu `np.random.Generator` și callback `on_step`. |
| [`engine_tests_log.md`](../ai_logs/engine_tests_log.md) | Teste motor | Suita de 29 de teste din `tests/test_engine.py` (oscilatori, still lifes, glidere, frontiere, reguli stochastice, 1-D). |
| [`engine_benchmark_log.md`](../ai_logs/engine_benchmark_log.md) | Benchmark motor | Scriptul `benchmark.py` pe grilă `200×200`, `1.000` de generații (`~4,08 s`, `~245 gen/s`). |
