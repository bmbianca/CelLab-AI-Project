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

> *Secțiune de completat în Ziua 7 cu rezultatele experimentale ale Persoanei B (`cellab.nn_cls`).*

---

## 4. Regresie

> *Secțiune de completat în Ziua 7 cu rezultatele experimentale ale Persoanei C (`cellab.nn_reg`, vezi și [`sections/C_regresie.md`](sections/C_regresie.md)).*

---

## 5. Concluzii și limite

> *Secțiune de completat în Ziua 7 după integrarea rezultatelor de clasificare și regresie.*

---

## 6. Logurile AI

> *Secțiune de completat în Ziua 7 cu sinteza și trimiterile către fișierele din [`../ai_logs/`](../ai_logs/).*
