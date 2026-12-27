# AI Log — Deliverable 4 (Person B): LLM Parsers, Retry & Chain of Responsibility

**Date**: 2026-12-27 – 2026-12-28  
**Model**: Claude Sonnet 5.6  
**Author**: Claude Code (AI Coding Assistant)

---

## Prompt Summary

Implement Person B's part of Deliverable 4: parsing an English description of a cellular automaton with a local LLM (Ollama) and a cloud LLM API,
with retry, exponential back-off and self-correction, linked through a Chain of Responsibility.
The result must be validated by `Automaton.model_validate`, no automaton-specific logic may be hardcoded,
no API key may reach Git, and the code must follow the shared contract written by Person A (`cellab/nlp/base.py`).

### Key Requirements Given

| # | Requirement | Status |
|---|-------------|--------|
| 1 | Exponential back-off with jitter, `Retry-After` support, injectable `sleep_fn` | ✅ Implemented |
| 2 | Separate transient errors (429, 500–504, timeout, bad JSON, validation error) from fatal ones (401/403, missing key, Ollama not running) | ✅ Implemented |
| 3 | Self-correction: send the validation error back to the model on the next attempt | ✅ Implemented |
| 4 | Local parser using Ollama (`qwen2.5:7b`, JSON mode, temperature 0) | ✅ Implemented |
| 5 | Cloud parser using a `/chat/completions` API, configured only by environment variables | ✅ Implemented and tried with the Gemini API |
| 6 | Chain with three modes: `strict_nlp`, `hybrid`, `llm_chain` | ✅ Implemented |
| 7 | Offline tests with mocked HTTP | ✅ Implemented |
| 8 | Adapt to Person A's contract (`parse()`, `is_semantic_invalid`) | ✅ Implemented |
| 9 | Integrate with `RuleBasedNLPParser` | ⏳ Pending: `rule_parser.py` not yet available |

### Signatures

```python
class TransientLLMError(Exception): ...
class FatalLLMError(Exception): ...

def backoff_delay(attempt, base_delay=1.0, max_delay=8.0, jitter=0.0) -> float: ...
def call_with_retry(call, handler_name, log, *, max_retries=3, ..., sleep_fn=time.sleep): ...

class LLMParser(ParserHandler): ...
class LocalOllamaParser(LLMParser): ...
class CloudAPIParser(LLMParser): ...

def build_chain(mode: ParserMode) -> ParserHandler: ...
def parse_description(text: str, mode: ParserMode = "hybrid") -> ParseResult: ...
```

### Design Decisions

1. **Shared LLM code in one place.**  
   `llm_common.py` (not listed in the guide) holds the prompt, the HTTP request, the validation and the retry call. The two parsers only differ in how they ask the model.
2. **Generic system prompt.**  
   It describes the JSON v2 format with a made-up example, never a known automaton.
3. **LLM failures are not semantic errors.**  
   A rejected model answer does not prove that the description is wrong, so it is raised with `is_semantic_invalid=False` and the next link is tried.
4. **The chain reuses the contract.**  
   `chain.py` only sets the order of the links; the fallback itself is done by `ParserHandler.parse`. An earlier `run_chain` function was removed.
5. **Missing rule parser does not break the LLM modes.**  
   A stand-in link records the reason and passes the request on. In `strict_nlp` it returns a clear error.

### Problems Found and Fixed

- On a real Ollama run, "a neighbour is burning **or** spontaneously with probability 0.01" was merged into one rule (valid JSON, wrong meaning).
A general instruction about "or" and probabilities was added to the prompt; the repeated run was correct.

### Verification

- `.\.venv\Scripts\python.exe -m pytest -q`: **`129 passed`**.
- Real Ollama runs (`qwen2.5:7b`): self-correction repaired an answer rejected by Pydantic; roughly 20–100 s per description.
- Real cloud API runs (Gemini, manual, by Person B): `gemini-3.8-flash` returned HTTP 503, which was treated as a transient error and reported after the retries; `gemini-3.5-flash` succeeded.

### Files Created / Modified

| File | Purpose |
|------|---------|
| `cellab/nlp/resilience.py` | Retry, back-off, error types |
| `cellab/nlp/llm_common.py` | Prompt, HTTP request, validation, self-correction |
| `cellab/nlp/local_llm.py` | Ollama parser |
| `cellab/nlp/api_llm.py` | Cloud API parser |
| `cellab/nlp/chain.py` | Chain for the three modes |
| `cellab/nlp/__init__.py` | Added `build_chain`, `parse_description` to the exports |
| `.env.example` | Names of the environment variables |
| `tests/test_nlp_chain.py` | Offline tests with mocked HTTP |
| `ai_logs/d4_B_llm_chain_log.md` | This log file |
