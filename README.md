# CelLab - Cellular Automata Laboratory

## Installation

Use Python 3.12 from the repository root:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m pytest -q
```

## Command-line interface

Run commands from the repository root with `python -m cellab` (or
`py -3.12 -m cellab` on Windows):

```powershell
py -3.12 -m cellab list
py -3.12 -m cellab show forest_fire
```

Start a random Forest Fire experiment. The seed is printed and saved, and the
same `numpy.random.Generator` is used for random initial-world generation and
the simulation. Omit `--seed` to generate, print, and save a new seed:

```powershell
py -3.12 -m cellab run forest_fire `
  --size 30x60 `
  --init random `
  --density TREE=0.6,FIRE=0.01 `
  --seed 42 `
  --generations 100 `
  --store `
  --show every:10 `
  --save runs\forest_fire
```

The initial world can instead be selected from a template or read from a text
file. Text files use the symbols defined by the automaton, one row per line:

```powershell
py -3.12 -m cellab run game_of_life `
  --init template --template glider --size 30x60 `
  --generations 100 --seed 42 --save runs\life

py -3.12 -m cellab run forest_fire `
  --init text --world initial_world.txt `
  --generations 100 --seed 42 --save runs\forest_fire_text
```

NumPy `.npy` initial worlds are also accepted with `--init file --world
initial_world.npy`. A custom automaton can be selected with `--file`:

```powershell
py -3.12 -m cellab run --file automaton.json `
  --init random --size 30x60 --generations 100 --save runs\custom
```

Resume an experiment, inspect its counts and repeated hashes, or display the
rules for a library automaton:

```powershell
py -3.12 -m cellab resume runs\forest_fire --generations 50 --show every:10
py -3.12 -m cellab info runs\forest_fire
```

Use `--animate` to redraw two-dimensional worlds in the terminal. One-row
worlds are displayed one generation per line as a space-time diagram.

### Deliverable 4: natural-language parsing

<!-- partea c: comenzi cli, corpus nl, benchmark si documentatie livrabil 4 -->

The CLI accepts an English description directly or from a UTF-8 text file:

```powershell
py -3.12 -m cellab parse "Each cell is dead or alive. A dead cell becomes alive if exactly 3 neighbors are alive."
py -3.12 -m cellab parse --input description.txt --mode strict_nlp --out automaton.json --trace
```

The supported parser modes are `strict_nlp`, `hybrid`, and `llm_chain`.
Competition mode uses `strict_nlp` and no network or offline-agent calls.

An existing `run` command can parse and execute a description in one step:

```powershell
py -3.12 -m cellab run --describe "Each cell is off or on. A cell..." `
  --mode strict_nlp --generations 100 --seed 42 --save runs\described --trace
```

Evaluate the NL corpus and dynamic equivalence:

```powershell
py -3.12 scripts\evaluate_nlp.py --corpus data\nl_corpus\corpus.json --mode strict_nlp --generations 10 --out reports\D4_nlp_benchmark.json
```

## Saved experiment format

Each saved experiment directory contains:

- `automaton.json` — the complete automaton definition, independent of the
  library after saving.
- `config.json` — initialization parameters, seed, current generation,
  history-storage setting, and NumPy bit-generator state.
- `history.npz` — compressed initial/current worlds, per-generation BLAKE2b
  hashes and state counts, and (when `--store` is enabled) every generation.

The seed and generator state are restored by `resume`; a stochastic run thus
continues reproducibly after saving and loading. With history storage disabled,
the checkpoint and per-generation summaries remain available, but intermediate
world arrays are not stored.

## Member 3 workflow check

The self-check exercises the CLI's save/resume/info workflow and verifies that
50 generations, save/reload, and 50 more match an uninterrupted 100-generation
run:

```powershell
py -3.12 -m cellab.member3_demo experiments\member3_demo
```

It uses a clearly labeled placeholder step, so it checks Member 3's workflow,
not cellular-automaton rules.

## Simulation engine integration

The `run` and `resume` commands use `cellab.engine.step(world, automaton, rng)`,
which is the simulation-engine contract owned separately from Member 3's
experiment, storage, and CLI code. Until that module is present, `list`, `show`,
and `info` work, while simulation commands report that the engine is
unavailable. The experiment runner also accepts a compatible step function
directly for isolated storage and recovery tests.

## Deliverable 3

Extinderea proiectului pentru analiza automatelor celulare și predicția timpului de intrare în atractor (`t_enter`, `steps_left`) pe setul de date Game of Life 16×16 toroidal (detalii despre schemă și distribuții în [`data/README.md`](data/README.md)).

### Generarea setului de date (Persoana A)

Regenerarea mini-setului de test (500 de traiectorii) și a setului complet `data/gol16_v1/` (10.000 de traiectorii, ~40.000 de exemple):

```powershell
python scripts/generate_dataset.py --n 500 --size 16 --tmax 1000 --k 20 --snapshots 4 --seed 0 --out data/gol16_mini
python scripts/generate_dataset.py --n 10000 --size 16 --tmax 1000 --k 20 --snapshots 4 --seed 0 --out data/gol16_v1
```

### Statistici pe date și benchmark de performanță (Persoana A)

Generarea celor 4 grafice exploratorii (300 DPI) și a tabelului de timp (`N = 1000, 5000, 10000`) în `reports/figures/`:

```powershell
python scripts/dataset_stats.py --data data/gol16_v1 --figures-dir reports/figures
```

Pentru a genera doar graficele, fără rularea benchmark-urilor de scalabilitate:

```powershell
python scripts/dataset_stats.py --data data/gol16_v1 --figures-dir reports/figures --skip-benchmark
```

### Experimentul de clasificare — `steps_left <= 20` (Persoana B)

Antrenarea configurațiilor pe validare și evaluarea finală pe test (`cellab.nn_cls`, conform [`reports/sections/B_clasificare.md`](reports/sections/B_clasificare.md)):

```powershell
python -m cellab.nn_cls.train --data data/gol16_v1 --out runs/cls_base --seed 0 --channels 32 --lr 0.001 --augment
python -m cellab.nn_cls.train --data data/gol16_v1 --out runs/cls_low_lr --seed 0 --channels 32 --lr 0.0003 --augment
python -m cellab.nn_cls.train --data data/gol16_v1 --out runs/cls_wide --seed 0 --channels 64 --lr 0.001

python -m cellab.nn_cls.evaluate --data data/gol16_v1 --split val --checkpoint runs/cls_base/best.pt --out runs/cls_base/validation
python -m cellab.nn_cls.evaluate --data data/gol16_v1 --split val --checkpoint runs/cls_low_lr/best.pt --out runs/cls_low_lr/validation
python -m cellab.nn_cls.evaluate --data data/gol16_v1 --split val --checkpoint runs/cls_wide/best.pt --out runs/cls_wide/validation
```

Evaluarea finală pe setul de test (o singură dată, cu checkpoint-ul `runs/cls_low_lr/best.pt` ales pe validare):

```powershell
python -m cellab.nn_cls.evaluate --data data/gol16_v1 --split test --checkpoint runs/cls_low_lr/best.pt --out runs/cls_test
```

Rezultate selectate pe `data/gol16_v1/` (detalii și grafice în [`reports/D3_raport.md`](reports/D3_raport.md#3-clasificare), [`reports/sections/B_clasificare.md`](reports/sections/B_clasificare.md), [`reports/figures/cls_curves.png`](reports/figures/cls_curves.png) și [`reports/figures/cls_confusion.png`](reports/figures/cls_confusion.png)):

- **Selecție pe validare (macro-F1):** `cls_low_lr` (`--channels 32 --lr 0.0003 --augment`, epoca `21`, oprit la `31`) a obținut **`macro-F1 = 0.7354`**, față de `cls_base` (`0.7278`, epoca `9`), `cls_wide` (`0.7286`, epoca `9`) și cel mai bun baseline pe validare (`0.6739`, regresie logistică pe pixeli).
- **Evaluare pe test (`cls_low_lr`):** **`macro-F1 = 0.7231`**, **`F1 = 0.5779`**, **`Recall = 0.4952`**, **`Precision = 0.6939`**, **`Accuracy = 0.7992`** — depășind toate baseline-urile (`Baseline 0 — majoritară`: `0.4194`; `Baseline 1 — aleator stratificat`: `0.4966`; `Baseline 2 — densitate`: `0.6571`; `Baseline 3 — pixeli`: `0.6673`).

### Experimentul de regresie — `log(1 + steps_left)` (Persoana C)

Antrenarea configurațiilor pe validare și evaluarea finală pe test (`cellab.nn_reg`, conform [`reports/sections/C_regresie.md`](reports/sections/C_regresie.md)):

```powershell
python -m cellab.nn_reg.train --data data/gol16_v1 --out runs/reg_base --seed 0 --channels 32 --lr 0.001 --augment
python -m cellab.nn_reg.train --data data/gol16_v1 --out runs/reg_low_lr --seed 0 --channels 32 --lr 0.0003 --augment
python -m cellab.nn_reg.train --data data/gol16_v1 --out runs/reg_wide --seed 0 --channels 64 --lr 0.001

python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split val --checkpoint runs/reg_base/best.pt --out runs/reg_base/validation
python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split val --checkpoint runs/reg_low_lr/best.pt --out runs/reg_low_lr/validation
python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split val --checkpoint runs/reg_wide/best.pt --out runs/reg_wide/validation
```

Evaluarea finală pe setul de test (o singură dată, cu checkpoint-ul `runs/reg_base/best.pt` ales pe validare):

```powershell
python -m cellab.nn_reg.evaluate --data data/gol16_v1 --split test --checkpoint runs/reg_base/best.pt --out runs/reg_test
```

Rezultate selectate pe `data/gol16_v1/` (detalii și grafice în [`reports/D3_raport.md`](reports/D3_raport.md#4-regresie), [`reports/sections/C_regresie.md`](reports/sections/C_regresie.md), [`reports/figures/reg_curves.png`](reports/figures/reg_curves.png) și [`reports/figures/reg_scatter.png`](reports/figures/reg_scatter.png)):

- **Selecție pe validare (MSE):** `reg_base` (`--channels 32 --lr 0.001 --augment`, epoca `33`) a obținut **`MSE = 0.779021`** (`MAE = 0.7099`, `R² = 0.4552`, `MAE = 41.3088` generații), față de `reg_low_lr` (`0.788314`, epoca `33`) și `reg_wide` (`0.829241`, epoca `11`).
- **Evaluare pe test (`reg_base`):** **`MSE = 0.8087`**, **`MAE = 0.7233`**, **`R² = 0.4437`**, **`MAE = 43.5242` generații** — depășind toate baseline-urile (`Baseline 0 — media`: `MSE = 1.4538`, `R² = -0.0001`; `Baseline 1 — densitate`: `MSE = 1.2087`, `R² = 0.1685`; `Baseline 2 — Ridge pixeli`: `MSE = 1.2139`, `R² = 0.1649`).

