"""
CelLab – Shared NLP parsing contract (Deliverable 4).

Defines the decoupled data structures, error type, and Chain of Responsibility
base handler shared across:

* Person A — deterministic ``spaCy`` rule-based NLP parser;
* Person B — local Ollama and cloud API LLM handlers with retry, exponential
  back-off, and Chain of Responsibility orchestration;
* Person C — CLI commands and evaluation harness.

No concrete NLP library, HTTP client, LLM provider, or automaton-specific logic
lives in this module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from cellab.model import Automaton

__all__ = [
    "ParserMode",
    "NLPTrace",
    "AttemptRecord",
    "ParseResult",
    "NaturalLanguageParseError",
    "ParserHandler",
]

ParserMode = Literal["strict_nlp", "hybrid", "llm_chain"]


# ────────────────────────────────────────────────────────────────────
# Trace & observability records
# ────────────────────────────────────────────────────────────────────

@dataclass
class NLPTrace:
    """Record of the 4 classical NLP pipeline stages (Course 10).

    Used by CLI ``--trace`` output and future GUI inspection panels.
    """

    sentences: list[str] = field(default_factory=list)
    tokens: list[list[str]] = field(default_factory=list)
    lemmas: list[list[tuple[str, str, str]]] = field(default_factory=list)
    extracted_facts: list[str] = field(default_factory=list)


@dataclass
class AttemptRecord:
    """Observability record for retry, back-off, and chain transitions."""

    handler_name: str
    attempt: int
    success: bool
    wait_seconds: float = 0.0
    error_message: str | None = None


@dataclass
class ParseResult:
    """Unified output returned by any parser handler or chain."""

    automaton: Automaton
    raw_dict: dict[str, Any]
    source_handler: str
    elapsed_ms: float
    nlp_trace: NLPTrace | None = None
    attempts_log: list[AttemptRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ────────────────────────────────────────────────────────────────────
# Exceptions
# ────────────────────────────────────────────────────────────────────

class NaturalLanguageParseError(ValueError):
    """Raised when natural-language parsing fails or violates validation.

    Parameters
    ----------
    message : str
        Human-readable explanation of the failure.
    attempts_log : list[AttemptRecord] | None, optional
        History of handler attempts made before failing.
    is_semantic_invalid : bool, optional
        ``True`` when the description was understood linguistically but
        violates mathematical or Pydantic domain constraints (e.g. requiring
        12 Moore neighbors when max is 8).  In Chain of Responsibility,
        semantic errors stop fallback immediately so invalid descriptions
        are rejected deterministically.  ``False`` indicates a parser could
        not interpret the phrasing or was unavailable, allowing delegation
        to the next handler.
    """

    def __init__(
        self,
        message: str,
        attempts_log: list[AttemptRecord] | None = None,
        is_semantic_invalid: bool = False,
    ) -> None:
        super().__init__(message)
        self.attempts_log: list[AttemptRecord] = (
            list(attempts_log) if attempts_log is not None else []
        )
        self.is_semantic_invalid: bool = bool(is_semantic_invalid)


# ────────────────────────────────────────────────────────────────────
# Chain of Responsibility base handler
# ────────────────────────────────────────────────────────────────────

class ParserHandler(ABC):
    """Abstract base handler for the Chain of Responsibility parser pipeline."""

    name: str = "BaseParser"

    def __init__(self, next_handler: ParserHandler | None = None) -> None:
        self._next: ParserHandler | None = next_handler

    def set_next(self, handler: ParserHandler) -> ParserHandler:
        """Link *handler* as the next fallback and return it for fluent chaining."""
        self._next = handler
        return handler

    def parse(
        self,
        text: str,
        attempts_log: list[AttemptRecord] | None = None,
    ) -> ParseResult:
        """Parse *text*, delegating to ``_next`` on non-semantic failures.

        Validates that *text* is a non-empty string, executes
        :meth:`_try_parse`, propagates ``is_semantic_invalid=True`` errors
        immediately, and otherwise falls back along the handler chain while
        preserving the complete :class:`AttemptRecord` history.
        """
        log: list[AttemptRecord] = attempts_log if attempts_log is not None else []

        if not isinstance(text, str) or not text.strip():
            raise NaturalLanguageParseError(
                "Natural-language description must be a non-empty string.",
                attempts_log=log,
                is_semantic_invalid=False,
            )

        try:
            result = self._try_parse(text, log)
        except NaturalLanguageParseError as exc:
            if exc.attempts_log:
                seen_ids = {id(record) for record in log}
                for record in exc.attempts_log:
                    if id(record) not in seen_ids:
                        log.append(record)
                        seen_ids.add(id(record))
            exc.attempts_log = list(log)

            if exc.is_semantic_invalid:
                raise

            if self._next is not None:
                return self._next.parse(text, attempts_log=log)

            tried_handlers = list(
                dict.fromkeys(record.handler_name for record in log)
            )
            if len(tried_handlers) > 1:
                summary = (
                    f"All parser handlers failed ({', '.join(tried_handlers)}). "
                    f"Last error: {exc}"
                )
            else:
                summary = str(exc)

            raise NaturalLanguageParseError(
                summary,
                attempts_log=log,
                is_semantic_invalid=False,
            ) from exc

        if not result.attempts_log and log:
            result.attempts_log = list(log)

        return result

    @abstractmethod
    def _try_parse(
        self,
        text: str,
        log: list[AttemptRecord],
    ) -> ParseResult:
        """Attempt to parse *text* into a validated :class:`ParseResult`.

        Subclasses append :class:`AttemptRecord` entries to *log* for each
        attempt and raise :class:`NaturalLanguageParseError` on failure.
        """
