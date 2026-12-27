"""Retry, back-off and Chain of Responsibility, tested offline with fake HTTP."""

import email.message
import io
import json
import urllib.error
import urllib.request

import pytest

from cellab.nlp import NaturalLanguageParseError, ParserHandler, build_chain
from cellab.nlp.api_llm import CloudAPIParser
from cellab.nlp.local_llm import LocalOllamaParser
from cellab.nlp.resilience import backoff_delay

GOOD = {
    "name": "Invented",
    "states": ["RED", "BLUE"],
    "default_state": "RED",
    "neighborhood": "von neumann",
    "boundary": "fixed",
    "rules": [
        {"from": "RED", "to": "BLUE", "if": {"count": "BLUE", "op": ">=", "value": 3}}
    ],
}


def ollama_reply(answer):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return {"response": text}


def api_reply(answer):
    return {"choices": [{"message": {"content": json.dumps(answer)}}]}


def http_error(code, retry_after=None):
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError("http://test", code, "error", headers, None)


@pytest.fixture
def fake_http(monkeypatch):
    """Queue replies (dicts) or exceptions; record the requests sent."""
    queue, requests = [], []

    def urlopen(request, timeout):
        requests.append((request, json.loads(request.data)))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return io.BytesIO(json.dumps(item).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    for name in ("API_KEY", "BASE_URL", "MODEL"):
        monkeypatch.delenv(f"CELLAB_LLM_{name}", raising=False)
    return queue, requests


@pytest.fixture
def api_env(monkeypatch):
    monkeypatch.setenv("CELLAB_LLM_API_KEY", "test-key")
    monkeypatch.setenv("CELLAB_LLM_BASE_URL", "http://test/v1/")
    monkeypatch.setenv("CELLAB_LLM_MODEL", "test-model")


def test_backoff_doubles_and_is_capped():
    assert [backoff_delay(i) for i in range(5)] == [1, 2, 4, 8, 8]
    assert backoff_delay(0, jitter=0.2) == pytest.approx(1.2)


def test_retry_on_429_waits_longer_each_time(fake_http):
    queue, _ = fake_http
    queue += [http_error(429), http_error(503), ollama_reply(GOOD)]
    waits = []

    result = LocalOllamaParser(sleep_fn=waits.append).parse("text")

    assert result.source_handler == "LocalOllamaParser"
    assert [entry.success for entry in result.attempts_log] == [False, False, True]
    assert 1.0 <= waits[0] <= 1.25 and 2.0 <= waits[1] <= 2.25


def test_retry_after_header_is_respected(fake_http):
    queue, _ = fake_http
    queue += [http_error(429, retry_after=7), ollama_reply(GOOD)]
    waits = []

    LocalOllamaParser(sleep_fn=waits.append).parse("text")

    assert waits == [7]


@pytest.mark.parametrize(
    "bad_answer", ['{"name": "cut', {**GOOD, "default_state": "PINK"}]
)
def test_validation_error_is_sent_back_to_the_model(fake_http, bad_answer):
    queue, requests = fake_http
    queue += [ollama_reply(bad_answer), ollama_reply(GOOD)]

    result = LocalOllamaParser(sleep_fn=lambda _: None).parse("text")

    assert result.automaton.default_state == "RED"
    assert "rejected" not in requests[0][1]["prompt"]
    assert "rejected" in requests[1][1]["prompt"]


@pytest.mark.parametrize(
    "failure",
    [
        http_error(401),
        http_error(403),
        urllib.error.URLError(ConnectionRefusedError("refused")),
    ],
)
def test_fatal_error_moves_to_next_link_without_waiting(fake_http, api_env, failure):
    queue, requests = fake_http
    queue += [failure, api_reply(GOOD)]
    waits = []
    head = LocalOllamaParser(sleep_fn=waits.append)
    head.set_next(CloudAPIParser(sleep_fn=waits.append))

    result = head.parse("text")

    assert result.source_handler == "CloudAPIParser"
    assert len(requests) == 2 and waits == []
    assert requests[1][0].full_url == "http://test/v1/chat/completions"
    assert requests[1][0].get_header("Authorization") == "Bearer test-key"


def test_link_is_abandoned_after_all_retries(fake_http):
    queue, _ = fake_http
    queue += [TimeoutError()] * 4 + [ollama_reply(GOOD)]
    waits = []
    head = LocalOllamaParser(sleep_fn=waits.append)
    head.set_next(LocalOllamaParser(sleep_fn=waits.append))

    result = head.parse("text")

    assert [entry.attempt for entry in result.attempts_log] == [1, 2, 3, 4, 1]
    assert len(waits) == 3


def test_missing_api_key_sends_nothing_and_reports_why(fake_http):
    _, requests = fake_http

    with pytest.raises(NaturalLanguageParseError, match="CELLAB_LLM_API_KEY") as info:
        CloudAPIParser().parse("text")

    assert requests == []
    assert len(info.value.attempts_log) == 1


def test_empty_description_is_rejected():
    with pytest.raises(NaturalLanguageParseError):
        LocalOllamaParser().parse("   ")


class _SemanticError(ParserHandler):
    name = "RuleBasedNLPParser"

    def _try_parse(self, text, log):
        raise NaturalLanguageParseError("12 neighbors", is_semantic_invalid=True)


def test_semantic_error_stops_the_chain(fake_http):
    _, requests = fake_http
    head = _SemanticError(LocalOllamaParser())

    with pytest.raises(NaturalLanguageParseError, match="12 neighbors"):
        head.parse("text")

    assert requests == []


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("strict_nlp", ["RuleBasedNLPParser"]),
        ("hybrid", ["RuleBasedNLPParser", "LocalOllamaParser", "CloudAPIParser"]),
        ("llm_chain", ["CloudAPIParser", "LocalOllamaParser", "RuleBasedNLPParser"]),
    ],
)
def test_order_of_links_in_each_mode(mode, expected):
    node, names = build_chain(mode), []
    while node is not None:
        names.append(node.name)
        node = node._next
    assert names == expected
