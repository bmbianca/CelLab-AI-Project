# AI Log — Deliverable 4 (Person A): Shared NLP Contract (`cellab/nlp/base.py`)

**Date**: 2026-12-27T23:26:51+02:00  
**Model**: Gemini  
**Author**: Antigravity (AI Coding Assistant)

---

## Prompt Summary

Implemented Step 1 of Person A's Deliverable 4 work: the shared, decoupled NLP parsing contract in `cellab/nlp/base.py`, public package re-exports in `cellab/nlp/__init__.py`, and the `spacy>=3.7,<4` dependency in `requirements.txt`, without modifying any Deliverable 2 or Deliverable 3 modules (`cellab/model.py`, `cellab/engine.py`, `cellab/analysis.py`, `cellab/cli.py`, etc.) and without adding concrete `spaCy` or LLM handler implementations yet.

### Key Requirements Given

| # | Requirement | Status |
|---|-------------|--------|
| 1 | Do not modify `model.py`, `engine.py`, `analysis.py`, `cli.py`, or any D2/D3 module | ✅ Verified |
| 2 | Define `ParserMode = Literal["strict_nlp", "hybrid", "llm_chain"]` | ✅ Implemented |
| 3 | Define `NLPTrace` dataclass capturing the 4 classical NLP pipeline stages (Course 10) | ✅ Implemented |
| 4 | Define `AttemptRecord` dataclass for retry, back-off, and Chain of Responsibility observability | ✅ Implemented |
| 5 | Define `ParseResult` dataclass as unified output for any parser or chain | ✅ Implemented |
| 6 | Define `NaturalLanguageParseError(ValueError)` with `attempts_log` and `is_semantic_invalid` | ✅ Implemented |
| 7 | Define `ParserHandler(ABC)` with fluent `set_next`, `parse` template method, and abstract `_try_parse` | ✅ Implemented |
| 8 | Re-export all public types and `ParserMode` from `cellab/nlp/__init__.py` via `__all__` | ✅ Implemented |
| 9 | Append `spacy>=3.7,<4` to `requirements.txt` preserving all existing entries | ✅ Implemented |
| 10 | Verify zero regressions across the existing pytest suite | ✅ Verified |

### Signatures

```python
ParserMode = Literal["strict_nlp", "hybrid", "llm_chain"]

@dataclass
class NLPTrace:
    sentences: list[str] = field(default_factory=list)
    tokens: list[list[str]] = field(default_factory=list)
    lemmas: list[list[tuple[str, str, str]]] = field(default_factory=list)
    extracted_facts: list[str] = field(default_factory=list)

@dataclass
class AttemptRecord:
    handler_name: str
    attempt: int
    success: bool
    wait_seconds: float = 0.0
    error_message: str | None = None

@dataclass
class ParseResult:
    automaton: Automaton
    raw_dict: dict[str, Any]
    source_handler: str
    elapsed_ms: float
    nlp_trace: NLPTrace | None = None
    attempts_log: list[AttemptRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

class NaturalLanguageParseError(ValueError):
    def __init__(
        self,
        message: str,
        attempts_log: list[AttemptRecord] | None = None,
        is_semantic_invalid: bool = False,
    ) -> None: ...

class ParserHandler(ABC):
    name: str = "BaseParser"
    def __init__(self, next_handler: ParserHandler | None = None) -> None: ...
    def set_next(self, handler: ParserHandler) -> ParserHandler: ...
    def parse(
        self,
        text: str,
        attempts_log: list[AttemptRecord] | None = None,
    ) -> ParseResult: ...
    @abstractmethod
    def _try_parse(
        self,
        text: str,
        log: list[AttemptRecord],
    ) -> ParseResult: ...
```

### Design Decisions

1. **Decoupled interface contract with zero runtime coupling.**  
   `cellab/nlp/base.py` imports only Python stdlib modules (`abc`, `dataclasses`, `typing`) and `cellab.model.Automaton`. It contains no `spaCy` import, no HTTP/LLM dependency, and no automaton-specific names, enabling Person A, Person B, and Person C to implement their modules in parallel.
2. **Semantic-error short-circuiting in Chain of Responsibility.**  
   `NaturalLanguageParseError.is_semantic_invalid` separates linguistically understood but mathematically/Pydantic-invalid descriptions (`True`, e.g. 12 Moore neighbors) from unparseable phrasing or unavailable handlers (`False`). In `ParserHandler.parse`, `is_semantic_invalid=True` re-raises immediately instead of falling through to `self._next`, guaranteeing invalid descriptions are deterministically rejected.
3. **Attempt history preservation across handlers.**  
   `ParserHandler.parse` passes a shared `log` list by reference through the chain and reconciles `exc.attempts_log` records by object identity (`id(record)`). This avoids duplicating records appended directly to `log`, avoids losing records supplied only via `exc.attempts_log`, and never collapses two distinct `AttemptRecord` instances with identical fields.
4. **Fluent chaining and non-empty input validation.**  
   `set_next(handler)` returns `handler` so chains compose cleanly as `h1.set_next(h2).set_next(h3)`. Empty or whitespace-only input fails immediately with `NaturalLanguageParseError(..., is_semantic_invalid=False)`. When all handlers fail without a semantic error, the final exception aggregates the ordered list of tried handler names together with the full `attempts_log`.
5. **Positional and keyword compatibility on `NaturalLanguageParseError`.**  
   `is_semantic_invalid` is accepted both positionally and by keyword (no keyword-only marker), ensuring smooth interoperability across all downstream handlers and tests.

### Verification

- Inline contract verification via `.\.venv\Scripts\python.exe -c "..."` exercising empty/whitespace input rejection, fluent chaining (`h1.set_next(h2) is h2`), non-semantic fallback with preserved `attempts_log`, immediate short-circuiting on `is_semantic_invalid=True`, aggregated error on end-of-chain failure, and constructor chaining with omitted `exc.attempts_log`: **`ALL CONTRACT CHECKS PASSED`**.
- `.\.venv\Scripts\python.exe -m pytest -q`: **`114 passed in 36.28s`** (zero regressions).

### Files Created / Modified

| File | Purpose |
|------|---------|
| `cellab/nlp/base.py` | Shared NLP contract (`ParserMode`, `NLPTrace`, `AttemptRecord`, `ParseResult`, `NaturalLanguageParseError`, `ParserHandler`) |
| `cellab/nlp/__init__.py` | Public package re-exports via `__all__` |
| `requirements.txt` | Appended `spacy>=3.7,<4` without altering existing dependencies |
| `ai_logs/d4_A_contract_log.md` | This log file |
