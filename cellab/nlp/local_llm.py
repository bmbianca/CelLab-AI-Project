"""Parser that uses a local model served by Ollama."""

from __future__ import annotations

from typing import Any

from cellab.nlp.base import ParserHandler
from cellab.nlp.llm_common import SYSTEM_PROMPT, LLMParser, post_json
from cellab.nlp.resilience import TransientLLMError

DEFAULT_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:7b"


class LocalOllamaParser(LLMParser):
    name = "LocalOllamaParser"

    def __init__(
        self,
        next_handler: ParserHandler | None = None,
        *,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 120.0,  # the first call also loads the model
        **kwargs: Any,
    ) -> None:
        super().__init__(next_handler, **kwargs)
        self.url = url
        self.model = model
        self.timeout = timeout

    def _ask(self, user_prompt: str) -> str:
        reply = post_json(
            self.url,
            {
                "model": self.model,
                "system": SYSTEM_PROMPT,
                "prompt": user_prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0},
            },
            {},
            self.timeout,
        )
        try:
            return reply["response"]
        except (KeyError, TypeError) as error:
            raise TransientLLMError("Ollama reply has no 'response'") from error
