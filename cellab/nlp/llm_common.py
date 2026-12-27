"""Code shared by the local (Ollama) and cloud (API) parsers."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from abc import abstractmethod
from typing import Any, Callable, get_args

from pydantic import ValidationError

from cellab.model import Automaton, BoundaryType, NeighborhoodType, OperatorType
from cellab.nlp.base import (
    AttemptRecord,
    NaturalLanguageParseError,
    ParseResult,
    ParserHandler,
)
from cellab.nlp.resilience import (
    FatalLLMError,
    TransientLLMError,
    call_with_retry,
)

_TRANSIENT_STATUS = {429, 500, 502, 503, 504}


def _choices(literal: Any) -> str:
    return ", ".join(f'"{value}"' for value in get_args(literal))


# Generic on purpose: it describes the JSON format, never a known automaton.
SYSTEM_PROMPT = f"""You convert an English description of a cellular automaton into JSON.
Answer with one JSON object and nothing else.

Keys:
- "name": short text
- "states": list of state names, upper case
- "default_state": one of the states
- "neighborhood": one of {_choices(NeighborhoodType)}
- "boundary": one of {_choices(BoundaryType)}
- "rules": ordered list; for each cell the FIRST matching rule wins and a cell
  matching no rule keeps its state

Each rule has "from" and "to" and may have:
- "if": one condition or a list of conditions that must ALL hold. A condition is
  {{"count": STATE, "op": OP, "value": N}}, where N counts neighbors in STATE and
  OP is one of {_choices(OperatorType)}. For "in", N is a list of integers.
- "probability": number between 0 and 1
- "pattern": [left, center, right] state names, only for "left-center-right"

Alternative causes joined by "or" are ALWAYS separate rules with the same
"from" and "to". A probability belongs only to the cause it is written next to.
Something that happens spontaneously or at random needs no "if".
For instance "X turns into Y when it has 2 neighbors in Z, or by chance with
probability 0.3" gives two rules:
{{"from": "X", "to": "Y", "if": {{"count": "Z", "op": "==", "value": 2}}}}
{{"from": "X", "to": "Y", "probability": 0.3}}

Example (made-up automaton):
Description: Cells are SOFT or HARD. A soft cell hardens when more than 2 of its
4 orthogonal neighbors are hard. The grid has walls.
JSON: {{"name": "Hardening", "states": ["SOFT", "HARD"], "default_state": "SOFT",
"neighborhood": "von neumann", "boundary": "fixed", "rules": [{{"from": "SOFT",
"to": "HARD", "if": {{"count": "HARD", "op": ">", "value": 2}}}}]}}
"""


def build_user_prompt(text: str, feedback: str | None) -> str:
    prompt = f"Description:\n{text}"
    if feedback:
        prompt += (
            "\n\nYour previous answer was rejected with this error:\n"
            f"{feedback}\nReturn the corrected JSON object."
        )
    return prompt


def _retry_after(headers: Any) -> float | None:
    """Read the Retry-After header when it is given in seconds."""
    try:
        return float(headers.get("Retry-After"))
    except (AttributeError, TypeError, ValueError):
        return None


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    """POST *payload* and return the decoded JSON reply.

    Every failure is turned into a transient or a fatal LLM error.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "cellab",
            **headers,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        message = f"HTTP {error.code} {error.reason}"
        if error.code in _TRANSIENT_STATUS:
            raise TransientLLMError(
                message, retry_after=_retry_after(error.headers)
            ) from error
        raise FatalLLMError(message) from error
    except TimeoutError as error:
        raise TransientLLMError(f"timeout after {timeout} s") from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise TransientLLMError(f"timeout after {timeout} s") from error
        raise FatalLLMError(f"cannot reach {url}: {error.reason}") from error
    except OSError as error:
        raise TransientLLMError(f"connection lost: {error}") from error

    try:
        return json.loads(body)
    except ValueError as error:
        raise TransientLLMError("the server reply is not JSON") from error


def validate_answer(answer: str) -> tuple[Automaton, dict[str, Any]]:
    """Turn the model's text answer into a validated automaton."""
    try:
        data = json.loads(answer)
    except (TypeError, ValueError) as error:
        raise TransientLLMError(
            f"invalid or truncated JSON: {error}",
            feedback=f"The answer is not valid JSON: {error}",
        ) from error
    try:
        automaton = Automaton.model_validate(data)
    except ValidationError as error:
        raise TransientLLMError(
            f"Pydantic validation failed: {error}", feedback=str(error)
        ) from error
    return automaton, data


class LLMParser(ParserHandler):
    """A parser that asks a language model, with retry and self-correction."""

    def __init__(
        self,
        next_handler: ParserHandler | None = None,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(next_handler)
        self._sleep_fn = sleep_fn

    @abstractmethod
    def _ask(self, user_prompt: str) -> str:
        """Send the prompts to the model and return its raw text answer."""

    def _try_parse(self, text: str, log: list[AttemptRecord]) -> ParseResult:
        start = time.perf_counter()
        try:
            automaton, data = call_with_retry(
                lambda feedback: validate_answer(
                    self._ask(build_user_prompt(text, feedback))
                ),
                self.name,
                log,
                sleep_fn=self._sleep_fn,
            )
        except (TransientLLMError, FatalLLMError) as error:
            # Not "semantic invalid": a bad model answer does not prove the
            # description is wrong, so the next link still gets a chance.
            raise NaturalLanguageParseError(
                f"{self.name}: {error}", attempts_log=log
            ) from error
        return ParseResult(
            automaton=automaton,
            raw_dict=data,
            source_handler=self.name,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            attempts_log=log,
        )
