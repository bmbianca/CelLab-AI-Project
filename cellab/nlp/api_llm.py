"""Parser that uses a cloud model through a chat-completions API.

Configured only through environment variables, so no key ends up in Git:
``CELLAB_LLM_API_KEY``, ``CELLAB_LLM_BASE_URL``, ``CELLAB_LLM_MODEL``.
"""

from __future__ import annotations

import os
from typing import Any

from cellab.nlp.base import ParserHandler
from cellab.nlp.llm_common import SYSTEM_PROMPT, LLMParser, post_json
from cellab.nlp.resilience import FatalLLMError, TransientLLMError

_VARIABLES = ("CELLAB_LLM_API_KEY", "CELLAB_LLM_BASE_URL", "CELLAB_LLM_MODEL")


class CloudAPIParser(LLMParser):
    name = "CloudAPIParser"

    def __init__(
        self,
        next_handler: ParserHandler | None = None,
        *,
        timeout: float = 30.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(next_handler, **kwargs)
        self.timeout = timeout

    def _ask(self, user_prompt: str) -> str:
        missing = [name for name in _VARIABLES if not os.environ.get(name)]
        if missing:
            raise FatalLLMError(f"not configured, set {', '.join(missing)}")
        key, base_url, model = (os.environ[name] for name in _VARIABLES)

        reply = post_json(
            base_url.rstrip("/") + "/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
            },
            {"Authorization": f"Bearer {key}"},
            self.timeout,
        )
        try:
            return reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise TransientLLMError("API reply has no message content") from error
