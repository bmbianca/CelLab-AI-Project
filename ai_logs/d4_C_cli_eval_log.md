# d4 - log persoana c (gabriela)

## implementare

- extins `cellab/cli.py` cu `parse` si `run --describe`.
- adaugat `--input`, `--mode`, `--out` si `--trace` pentru observabilitate.
- creat corpul nl din `data/nl_corpus/corpus.json` cu 21 intrari.
- creat `scripts/evaluate_nlp.py` pentru validare json, rejectare si simulare.
- adaugat teste end-to-end pentru comanda `parse` si structura corpusului.
- documentata partea d4 in readme si raport.

## verificare

Se ruleaza:

```powershell
python -m pytest tests/test_cli_parse.py tests/test_nlp_chain.py -q
python scripts/evaluate_nlp.py --mode strict_nlp
```
