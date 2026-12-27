"""Retry with exponential back-off and jitter.

Two kinds of errors:

* ``TransientLLMError`` - trying again may help (429, 5xx, timeout, bad JSON);
* ``FatalLLMError`` - trying again cannot help (missing key, 401/403,
  Ollama not running), so we give up at once.
"""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

from cellab.nlp.base import AttemptRecord

T = TypeVar("T")

MAX_RETRIES = 3  # retries after the first attempt
BASE_DELAY = 1.0
MAX_DELAY = 8.0
MAX_JITTER = 0.25
MAX_RETRY_AFTER = 60.0


class TransientLLMError(Exception):
    """A failure worth retrying.

    ``retry_after`` comes from the HTTP header of the same name.
    ``feedback`` is sent back to the model on the next attempt so that it can
    correct its own answer.
    """

    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
        feedback: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.feedback = feedback


class FatalLLMError(Exception):
    """A failure that retrying cannot fix."""


def backoff_delay(
    attempt: int,
    base_delay: float = BASE_DELAY,
    max_delay: float = MAX_DELAY,
    jitter: float = 0.0,
) -> float:
    """``min(max_delay, base_delay * 2 ** attempt) + jitter`` (attempt from 0)."""
    return min(max_delay, base_delay * (2 ** attempt)) + jitter


def call_with_retry(
    call: Callable[[str | None], T],
    handler_name: str,
    log: list[AttemptRecord],
    *,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_DELAY,
    max_delay: float = MAX_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[], float] = lambda: random.uniform(0.0, MAX_JITTER),
) -> T:
    """Run ``call(feedback)`` until it succeeds or the retries run out.

    Every attempt is written to *log*; ``wait_seconds`` is the pause taken
    after that attempt. The last error is raised again.
    """
    feedback: str | None = None

    for attempt in range(max_retries + 1):
        record = AttemptRecord(handler_name, attempt + 1, success=False)
        log.append(record)
        try:
            result = call(feedback)
        except FatalLLMError as error:
            record.error_message = str(error)
            raise
        except TransientLLMError as error:
            record.error_message = str(error)
            if attempt == max_retries:
                raise
            # Keep the last correction hint even if a network error follows it.
            feedback = error.feedback or feedback
            delay = backoff_delay(attempt, base_delay, max_delay, jitter_fn())
            if error.retry_after is not None:
                delay = max(delay, min(error.retry_after, MAX_RETRY_AFTER))
            record.wait_seconds = delay
            sleep_fn(delay)
        else:
            record.success = True
            return result

    raise ValueError("max_retries must be >= 0")
