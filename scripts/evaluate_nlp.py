"""evaluare benchmark pentru parsarea limbajului natural."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from cellab.engine import run
from cellab.model import Automaton, load_automaton_file
from cellab.nlp import build_chain, NaturalLanguageParseError
from cellab.world import random_world


def _load_expected(entry: dict[str, Any], repo_root: Path) -> Automaton | None:
    """incarca automatul asteptat din fisier sau din dictionarul din corpus."""
    expected_file = entry.get("expected_file")
    if expected_file:
        path = repo_root / expected_file
        return load_automaton_file(path)
    expected = entry.get("expected")
    if isinstance(expected, dict):
        return Automaton.model_validate(expected)
    return None


def _initial_world(automaton: Automaton, seed: int) -> np.ndarray:
    """construeste o lume initiala determinista pentru testele dinamice."""
    shape = (1, 21) if automaton.neighborhood == "left-center-right" else (12, 12)
    density: dict[str, float] = {}
    if len(automaton.states) > 1:
        probability = 0.35 / (len(automaton.states) - 1)
        for state in automaton.states:
            if state != automaton.default_state:
                density[state] = probability
    return random_world(shape, automaton, density, seed)


def _mapping_grid(world: np.ndarray, source: Automaton, target: Automaton) -> np.ndarray:
    """mapeaza stari comune intre doua automate cu lista diferita de stari."""
    mapped = np.full(world.shape, target.states.index(target.default_state), dtype=np.int8)
    for index, state in enumerate(source.states):
        if state in target.states:
            mapped[world == index] = target.states.index(state)
    return mapped


def evaluate_entry(
    entry: dict[str, Any],
    repo_root: Path,
    mode: str,
    generations: int,
    seed: int,
) -> dict[str, Any]:
    """evalueaza o intrare: parsare, validare si echivalenta dinamica."""
    description = entry.get("description") or entry.get("text", "")
    valid = bool(entry.get("valid", True))
    try:
        result = build_chain(mode).parse(description)
        parsed = result.automaton
        json_valid = True
        error = None
    except NaturalLanguageParseError as exc:
        parsed = None
        json_valid = False
        error = str(exc)

    dynamic_match = False
    if valid and parsed is not None:
        expected = _load_expected(entry, repo_root)
        if expected is not None:
            if parsed.states == expected.states:
                initial = _initial_world(expected, seed)
                actual = run(initial.copy(), parsed, generations, seed)
                wanted = run(initial.copy(), expected, generations, seed)
                dynamic_match = bool(np.array_equal(actual, wanted))
            else:
                initial_expected = _initial_world(expected, seed)
                initial_parsed = _mapping_grid(initial_expected, expected, parsed)
                actual = run(initial_parsed, parsed, generations, seed)
                wanted = run(initial_expected, expected, generations, seed)
                mapped_actual = np.full(wanted.shape, -1, dtype=np.int8)
                for index, state in enumerate(parsed.states):
                    if state in expected.states:
                        mapped_actual[actual == index] = expected.states.index(state)
                dynamic_match = bool(np.array_equal(mapped_actual, wanted))

    rejection_correct = (not valid) and (not json_valid)
    json_correct = json_valid == valid
    passed = rejection_correct or (valid and json_valid and json_correct)
    if valid and parsed is not None and passed:
        passed = dynamic_match if _load_expected(entry, repo_root) is not None else True

    return {
        "id": entry.get("id", "?"),
        "category": entry.get("category", "uncategorized"),
        "valid": valid,
        "json_valid": json_valid,
        "dynamic_match": dynamic_match,
        "passed": passed,
        "error": error,
    }


def evaluate_corpus(
    corpus_path: str | Path,
    mode: str = "strict_nlp",
    generations: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """citeste corpusul si returneaza rezultatele pentru toate intrarile."""
    corpus_path = Path(corpus_path)
    repo_root = corpus_path.resolve().parents[2]
    payload = json.loads(corpus_path.read_text(encoding="utf-8"))
    entries = payload["entries"] if isinstance(payload, dict) else payload
    return [
        evaluate_entry(entry, repo_root, mode, generations, seed)
        for entry in entries
    ]


def _print_table(rows: list[dict[str, Any]]) -> None:
    """afiseaza un tabel text cu rezultatele evaluarii."""
    print("ID | category | expected | JSON | dynamic | result")
    print("---|---|---|---|---|---")
    for row in rows:
        print(
            f"{row['id']} | {row['category']} | "
            f"{'valid' if row['valid'] else 'invalid'} | "
            f"{'yes' if row['json_valid'] else 'no'} | "
            f"{'yes' if row['dynamic_match'] else '-'} | "
            f"{'PASS' if row['passed'] else 'FAIL'}"
        )
    passed = sum(row["passed"] for row in rows)
    print(f"\nPassed: {passed}/{len(rows)}")


def main(argv: list[str] | None = None) -> int:
    """configureaza argumentele si lanseaza benchmark-ul din linia de comanda."""
    parser = argparse.ArgumentParser(description="Benchmark the CelLab NL parser")
    parser.add_argument("--corpus", default="data/nl_corpus/corpus.json")
    parser.add_argument("--mode", choices=("strict_nlp", "hybrid", "llm_chain"), default="strict_nlp")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", help="optional JSON benchmark report")
    args = parser.parse_args(argv)

    rows = evaluate_corpus(args.corpus, args.mode, args.generations, args.seed)
    _print_table(rows)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "_comment": "rezultatele benchmarkului natural-language pentru livrabilul 4",
            "results": rows,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Report written to: {out}")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
