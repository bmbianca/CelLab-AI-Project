"""teste pentru comenzile cli din livrabilul 4."""

import json
from pathlib import Path

import pytest

from cellab.cli import main
from cellab.nlp.base import ParseResult


GOOD = {
    "name": "CLI Invented",
    "states": ["RED", "BLUE"],
    "default_state": "RED",
    "neighborhood": "von neumann",
    "boundary": "fixed",
    "rules": [
        {"from": "RED", "to": "BLUE", "if": {"count": "BLUE", "op": ">=", "value": 3}}
    ],
}


@pytest.fixture
def fake_parse(monkeypatch):
    """inlocuieste parserul real cu un rezultat valid pentru testele cli."""
    def parse_description(text, mode="strict_nlp"):
        """returneaza automatul de test fara acces la un serviciu extern."""
        from cellab.model import Automaton
        return ParseResult(
            automaton=Automaton.model_validate(GOOD),
            raw_dict=GOOD,
            source_handler="TestParser",
            elapsed_ms=1.25,
        )

    monkeypatch.setattr("cellab.nlp.parse_description", parse_description)


def test_parse_description_prints_json(capsys, fake_parse):
    """verifica afisarea json pentru o descriere directa."""
    assert main(["parse", "Invented RED and BLUE cells"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["name"] == "CLI Invented"


def test_parse_input_and_out(tmp_path, capsys, fake_parse):
    """verifica citirea din fisier, exportul json si afisarea trace."""
    description = tmp_path / "description.txt"
    description.write_text("A RED and BLUE automaton", encoding="utf-8")
    output = tmp_path / "nested" / "automaton.json"

    assert main([
        "parse",
        "--input", str(description),
        "--mode", "hybrid",
        "--out", str(output),
        "--trace",
    ]) == 0

    assert json.loads(output.read_text(encoding="utf-8"))["states"] == ["RED", "BLUE"]
    text = capsys.readouterr().out
    assert "Automaton written to:" in text
    assert "Parser source: TestParser" in text
    assert "Elapsed:" in text


def test_parse_requires_description(capsys):
    """verifica ca comanda parse rejecta apelul fara descriere."""
    with pytest.raises(SystemExit):
        main(["parse"])


def test_corpus_has_20_to_25_entries():
    """verifica dimensiunea ceruta a corpusului natural-language."""
    corpus = json.loads(
        (Path(__file__).resolve().parents[1] / "data/nl_corpus/corpus.json").read_text(
            encoding="utf-8"
        )
    )
    assert 20 <= len(corpus["entries"]) <= 25
