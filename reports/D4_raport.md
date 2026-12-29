# livrabil 4 - raport

## partea c - gabriela

### comenzi cli

comanda `parse` converteste o descriere in limba engleza intr-un obiect
`Automaton` validat si poate exporta JSON v2 prin `--out`. `--input` permite
citirea din fisier, iar `--trace` afiseaza fazele NLP si jurnalul chain.

comanda `run --describe` trimite descrierea prin acelasi lant de parsare,
apoi ruleaza automatul cu mecanismele existente de initializare, seed,
istoric si salvare.

### corpusul nl

fisierul `data/nl_corpus/corpus.json` contine 21 de intrari, impartite pe
automate din biblioteca, parafrazari, exemple noi din curs, automate
inventate si descrieri invalide.

### benchmark

scriptul `scripts/evaluate_nlp.py` verifica validarea pydantic, rejectarea
intr-unilor invalide si echivalenta dinamica pe 10 generatii pentru intrarile
care au un automat asteptat. Rezultatul se poate exporta JSON pentru logare
si raportare.

in ramura verificata, raportul initial din
`reports/D4_nlp_benchmark.json` arata 5/21 cazuri trecute: toate cele 5
descrieri invalide sunt respinse corect. Celelalte intrari depind de
integrarea parserului spaCy al Persoanei A; fara `cellab/nlp/rule_parser.py`,
modul strict NLP nu poate valida descrieri definite.
