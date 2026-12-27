"""Chain of Responsibility over the parsers.

This module only chooses the order of the links. Passing a failed request on
is done by ``ParserHandler.parse``.
"""

from __future__ import annotations

import time

from cellab.nlp.api_llm import CloudAPIParser
from cellab.nlp.base import (
    AttemptRecord,
    NaturalLanguageParseError,
    ParseResult,
    ParserHandler,
    ParserMode,
)
from cellab.nlp.local_llm import LocalOllamaParser


class _UnavailableParser(ParserHandler):
    """Stands in for the rule parser when it cannot be imported."""

    name = "RuleBasedNLPParser"

    def __init__(self, reason: str) -> None:
        super().__init__()
        self.reason = reason

    def _try_parse(self, text: str, log: list[AttemptRecord]) -> ParseResult:
        message = f"rule parser unavailable: {self.reason}"
        log.append(AttemptRecord(self.name, 1, False, error_message=message))
        raise NaturalLanguageParseError(message, attempts_log=log)


def _rule_parser() -> ParserHandler:
    # Imported here so the LLM modes work even without spaCy installed.
    try:
        from cellab.nlp.rule_parser import RuleBasedNLPParser
        return RuleBasedNLPParser()
    except (ImportError, OSError) as error:  # OSError: spaCy model missing
        return _UnavailableParser(str(error))


def build_chain(mode: ParserMode) -> ParserHandler:
    """Return the first handler of the chain for *mode*."""
    if mode == "strict_nlp":
        handlers = [_rule_parser()]
    elif mode == "hybrid":
        handlers = [_rule_parser(), LocalOllamaParser(), CloudAPIParser()]
    elif mode == "llm_chain":
        handlers = [CloudAPIParser(), LocalOllamaParser(), _rule_parser()]
    else:
        raise ValueError(f"Unknown parser mode: {mode!r}")

    for current, following in zip(handlers, handlers[1:]):
        current.set_next(following)
    return handlers[0]


def parse_description(text: str, mode: ParserMode = "hybrid") -> ParseResult:
    """Entry point used by the CLI."""
    start = time.perf_counter()
    result = build_chain(mode).parse(text)
    result.elapsed_ms = (time.perf_counter() - start) * 1000  # whole chain
    return result
