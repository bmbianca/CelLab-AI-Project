# Setul de date `gol16_v1` — Game of Life 16×16 toroidal

## Întrebarea de cercetare și țintele de predicție

Setul de date `data/gol16_v1/` urmărește predicția evoluției pe termen lung pornind de la o singură generație observată într-un automat celular **Game of Life** pe o grilă **16×16 toroidală** cu vecinătate Moore (`game_of_life`). Datele răspund simultan la două întrebări din analiza atractorilor:

- **Q2 (stabilizare):** la ce generație `t_enter` intră simularea într-o stare stabilă (`period == 1`)?
- **Q5 (intrare în ciclu):** la ce generație `t_enter` intră simularea într-un ciclu periodic (`period >= 2`) și care este perioada acestuia?

Pentru fiecare cadru eșantionat la generația `t` (cu `0 <= t <= t_enter`), numărul de generații rămase până la intrarea în atractor este `steps_left = t_enter - t`. Acesta definește două ținte pentru experimentele de învățare automată:

- **Clasificare binară (`cellab.nn_cls`):** `label = 1` dacă `steps_left <= 20` (`K = 20`), altfel `label = 0`.
- **Regresie (`cellab.nn_reg`):** `y = log(1 + steps_left)` (`np.log1p(steps_left)`), evaluată atât în spațiul logaritmic, cât și convertită înapoi în generații.

## Structura fișierelor

Directorul `data/gol16_v1/` conține următoarele patru fișiere:

- `samples.npz` — arhivă NumPy comprimată ce conține cheia `X` (`dtype=np.uint8`, formă `(N, 16, 16)`, cu `N = 39998` în `gol16_v1`), codificată explicit cu `0 = DEAD` și `1 = ALIVE`. Rândul `X[i]` corespunde exact eșantionului `sample_id == i`.
- `labels.csv` — tabelul cu etichetele și metadatele fiecărui eșantion (câte un rând per cadru extras).
- `trajectories.csv` — tabelul rezumativ la nivel de traiectorie (câte un rând per simulare pornită).
- `meta.json` — metadatele complete ale generării (`automaton`, dimensiune, `K`, `T_max`, număr de snapshot-uri, distribuția pe split-uri, seed, timpi de execuție și versiuni de software).

### Coloanele din `labels.csv`

| Coloană | Tip | Descriere |
|---|---|---|
| `sample_id` | `int` | Identificatorul unic al eșantionului (`0 .. N - 1`), indicele rândului din `X` (`samples.npz`). |
| `traj_id` | `int` | Identificatorul traiectoriei sursă (`0 .. 9999`). |
| `density` | `float` | Densitatea reală de celule `ALIVE` în cadrul eșantionat la generația `t` (`mean(X[sample_id])`). |
| `t` | `int` | Indicele generației eșantionate (`0 <= t <= t_enter`). |
| `t_enter` | `int` | Prima generație la care traiectoria intră în atractor (stare stabilă sau ciclu). |
| `period` | `int` | Perioada atractorului (`1` pentru stare stabilă, `>= 2` pentru ciclu periodic). |
| `steps_left` | `int` | Numărul de generații rămase până la atractor (`t_enter - t`). |
| `label` | `int` | Eticheta binară pentru clasificare (`1` dacă `steps_left <= 20`, `0` altfel). |
| `split` | `str` | Partiția eșantionului (`train`, `val` sau `test`). |

### Coloanele din `trajectories.csv`

| Coloană | Tip | Descriere |
|---|---|---|
| `traj_id` | `int` | Identificatorul unic al traiectoriei (`0 .. 9999`). |
| `seed` | `int` | Seed-ul determinist al traiectoriei (`seed + traj_id`). |
| `density` | `float` | Densitatea inițială țintă eșantionată uniform din `[0.15, 0.50]` pentru generarea grilei inițiale. |
| `t_enter` | `int` | Generația la care simularea atinge prima stare repetată. |
| `period` | `int` | Perioada ciclului detectat (`t - t_enter` la prima repetare a hash-ului BLAKE2b). |
| `alive_final` | `int` | Numărul de celule `ALIVE` la generația `t_enter`. |

## Metodologia de împărțire (Train / Val / Test)

Împărțirea în **70% `train` / 15% `val` / 15% `test`** este efectuată **strict la nivel de `traj_id`**: lista de identificatori unici de traiectorie este amestecată determinist folosind `seed = 0`, iar toate snapshot-urile (`<= 4`) extrase din aceeași traiectorie primesc același `split`. Astfel, seturile de antrenare, validare și testare sunt complet disjuncte la nivel de traiectorie și nu există scurgeri de date (*data leakage*).

În `data/gol16_v1/`:
- `train`: **27.998** exemple (**7.000** traiectorii)
- `val`: **6.000** exemple (**1.500** traiectorii)
- `test`: **6.000** exemple (**1.500** traiectorii)

## Regenerare și statistici măsurate (`meta.json`)

Pentru a regenera identic setul de date `data/gol16_v1/` din rădăcina proiectului:

```powershell
python scripts/generate_dataset.py --n 10000 --size 16 --tmax 1000 --k 20 --snapshots 4 --seed 0 --out data/gol16_v1
```

Rezultate înregistrate în `data/gol16_v1/meta.json`:
- **Traiectorii simulate:** `10.000` (`skipped_trajectories = 0`)
- **Număr total de exemple (`num_samples`):** `39.998`
- **Proporția clasei pozitive (`label == 1`):** `27,68%` (`positive_ratio = 0.2767888394419721`)
- **Timp total de generare (`generation_time_s`):** `85,41 s` (`85.4125 s`, `8,54 ms / traiectorie`)
- **Versiuni înregistrate:** Python `3.14.0`, NumPy `2.5.4` (`2026-12-08T17:53:32.830302+02:00`)
