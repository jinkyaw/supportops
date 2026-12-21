"""Answer service: grounded prompt -> validate the model's JSON -> one repair -> fallback.

    question ──► retrieve() ──► chunks (OUR source of truth: sent_ids)
                                   │
                                   ▼
              llm.complete(prompt with chunks + JSON instructions)
                                   │
                                   ▼
        ModelAnswer.model_validate_json(raw, context={"sent_ids": ...})
           │ ok                                   │ ValidationError
           ▼                                      ▼
        AskResponse (snippets filled         log error TYPES only, then
        from OUR chunk text)                 repair once: same prompt + the errors
                                                │ ok   -> AskResponse
                                                │ fail -> fallback, needs_escalation=True

Two models on purpose:
- ModelAnswer: what the LLM may say. Citations are chunk IDs only: copying
  text costs output tokens and the model can misquote it.
- AskResponse: what the API promises clients. Snippets are looked up by our
  code from the chunks we actually sent, so they can't be invented.
"""

# --- Imports -----------------------------------------------------------------
# `import x` loads a module; you then write x.something (e.g. json.dumps).
import json  # turn Python lists/dicts into JSON text (used for the log line)
import logging  # Python's built-in logger (like console.warn, but configurable)

# `from x import a, b` pulls specific names in, so you can write `Field` instead
# of `pydantic.Field`. The parentheses only let the list span several lines.
from pydantic import (
    BaseModel,  # base class: subclass it to describe a data shape (like zod)
    ConfigDict,  # settings for a model, e.g. extra="forbid"
    Field,  # attach rules to a field, e.g. Field(ge=0.0, le=1.0)
    ValidationError,  # the exception pydantic raises when data doesn't fit
    ValidationInfo,  # extra info passed to a validator, incl. .context
    field_validator,  # decorator: run our own check on one field
)

from supportops_api.llm.types import (  # the interface every LLM client fits
    LLMClient,
    LLMResult,
)
from supportops_api.retrieval import Chunk  # one source chunk: (id, text)

# One logger per module; __name__ is this module's name ("supportops_api.answer"),
# so log lines show where they came from.
logger = logging.getLogger(__name__)

# --- Constants (UPPER_CASE = "don't change at runtime", a Python convention) --
# Caps output tokens: bounds cost and latency per request.
MAX_ANSWER_TOKENS = 512
# 1 first try + 1 repair. A second repair rarely fixes what the first couldn't,
# and every attempt adds ~1-3 s of user-facing latency and more tokens.
MAX_ATTEMPTS = 2


# --- What the MODEL must return ---------------------------------------------
# `class X(BaseModel):` = X is a pydantic model. Each line `name: type` below
# declares a field; pydantic checks the type when data is validated.
class ModelAnswer(BaseModel):
    """The JSON the model must return. Validated before anything reaches a user."""

    # extra="forbid": an unexpected key means the model didn't follow the
    # format; treat it as invalid (and repair) instead of silently dropping it.
    model_config = ConfigDict(extra="forbid")

    # `str` = text. Field(min_length=1) = empty string "" is rejected.
    answer: str = Field(min_length=1)
    # `list[str]` = a list of strings, e.g. ["demo_refund#1"]. Only the IDs:
    # the validator below checks each one.
    citations: list[str]
    # `float` = a decimal number. ge = "greater or equal", le = "less or equal",
    # so it must be in [0, 1]. The provider's structured-output mode doesn't
    # enforce numeric bounds, so this is the only guard against confidence = 7.5.
    confidence: float = Field(ge=0.0, le=1.0)
    # `bool` = true/false.
    needs_escalation: bool

    # A decorator (the @ lines) wraps the function below it.
    # @field_validator("citations"): pydantic calls this after it has checked
    #   that `citations` is a list[str], and uses what it returns as the value.
    # @classmethod: the function gets the class (`cls`), not an instance
    #   (`self`), because there's no object yet while validating. Pydantic
    #   requires this order: @field_validator on top, @classmethod below.
    @field_validator("citations")
    @classmethod
    def citations_must_be_sent_chunks(
        cls, ids: list[str], info: ValidationInfo
    ) -> list[str]:  # `-> list[str]` = type hint for what it returns
        """Every cited ID must be a chunk we sent. Shape is checked by the field
        type; this checks MEANING (the model can't cite a page it never got).

        `info.context` is the doorway for data the JSON doesn't contain: the
        caller passes {"sent_ids": {...}} into model_validate_json.
        """
        # info.context is whatever the caller passed as context=..., or None.
        # `(x or {})` = use x, or an empty dict if x is None, so .get() is safe.
        # .get("sent_ids") = the value for that key, or None if it's missing.
        sent_ids = (info.context or {}).get("sent_ids")
        # `is None` (not `== None`) is the Python way to check for None.
        if sent_ids is None:
            # Fail closed: validating without the source of truth would accept
            # any citation, which is exactly the bug this validator exists for.
            # Raising ValueError inside a validator = pydantic turns it into a
            # ValidationError for the caller.
            raise ValueError("sent_ids missing from validation context")

        # Lesson 0's missing_ids: loop keeps the order, `seen` drops repeats,
        # the set makes each membership check O(1).
        unknown: list[str] = []  # IDs the model cited but we never sent
        seen: set[str] = set()  # IDs already added to `unknown` (set() = empty set)
        for cid in ids:  # walk the cited IDs in the model's order
            # `not in` on a set is a fast lookup (hash), not a scan.
            if cid not in sent_ids and cid not in seen:
                unknown.append(cid)  # list.append adds to the end
                seen.add(cid)  # set.add remembers it
        if unknown:  # an empty list is "falsy": this runs only if it has items
            # f"...{x}..." is an f-string: {x} is replaced by x's value.
            raise ValueError(f"unknown citation ids: {unknown}")

        # Deduplicate while keeping order: dict keys are unique and keep
        # insertion order, so dict.fromkeys(["a", "b", "a"]) -> {"a", "b"};
        # list(...) turns the keys back into ["a", "b"].
        return list(dict.fromkeys(ids))


# --- What the API returns to CLIENTS ------------------------------------------
class Citation(BaseModel):
    """A source shown to the client. snippet comes from OUR chunk store."""

    source_id: str  # e.g. "demo_refund#1"
    snippet: str  # the chunk's real text, looked up by our code


class AskResponse(BaseModel):
    """Response contract for every answer (unchanged shape for clients)."""

    answer: str
    citations: list[Citation]  # a list of Citation objects (nested model)
    confidence: float = Field(ge=0.0, le=1.0)
    needs_escalation: bool


# `def name(...) -> Type:` defines a function; `-> AskResponse` is the return type.
def fallback_response() -> AskResponse:
    """Honest degradation: no answer, zero confidence, a human follows up."""
    # Build the model with keyword arguments (name=value); pydantic validates them.
    return AskResponse(
        answer="Sorry, I can't answer right now. A support agent will follow up.",
        citations=[],
        confidence=0.0,
        needs_escalation=True,  # Python booleans are True/False (capitalised)
    )


# --- Prompts ------------------------------------------------------------------
# Strings next to each other inside ( ) are joined into one string.
# "\n" is a newline. Single quotes '...' let us put " inside without escaping.
SYSTEM_PROMPT = (
    "You are a customer-support assistant. Answer only from the provided sources. "
    "If the sources don't answer the question, say so and set needs_escalation to true.\n"
    "Reply with ONLY a JSON object, no prose and no code fences, with exactly these keys:\n"
    '{"answer": string, "citations": [source ids you used], '
    '"confidence": number between 0 and 1, "needs_escalation": boolean}'
)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """Question + sources, each tagged with its ID so the model can cite it."""
    # `f"..." for c in chunks` is a generator: one line per chunk, e.g.
    # "[demo_refund#1] Refunds are accepted within 30 days of purchase."
    # "\n".join(...) glues those lines together with newlines between them.
    sources = "\n".join(f"[{c.id}] {c.text}" for c in chunks)
    return f"Sources:\n{sources}\n\nQuestion: {question}"


def build_repair_prompt(
    original_prompt: str, bad_reply: str, error: ValidationError
) -> str:
    """Same task, plus what was wrong. Sending the model its own reply back is
    fine (it's not a log). Errors use loc + msg only, not `input`."""
    # error.errors() = a list of dicts, one per problem, e.g.
    #   {"loc": ("confidence",), "msg": "Input should be less than or equal to 1",
    #    "type": "less_than_equal", "input": 7.5}
    # loc is a tuple path; ".".join(...) turns ("citations",) into "citations".
    # `or '(root)'`: bad JSON has an empty loc, so show "(root)" instead of "".
    problems = "\n".join(
        f"- {'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
        for e in error.errors()
    )
    # Parenthesised f-strings are joined into one prompt string.
    return (
        f"{original_prompt}\n\n"
        f"Your previous reply was:\n{bad_reply}\n\n"
        f"It failed validation:\n{problems}\n"
        "Reply again with ONLY the corrected JSON object."
    )


# A leading underscore (_error_summary) = "private to this module" by convention.
def _error_summary(error: ValidationError) -> str:
    """Loggable summary: field paths and error types only. Never `input` or
    `msg`: both can contain the model's text, which can echo user PII."""
    # List comprehension [expr for e in items]: builds a new list in one line.
    # Result e.g. [["confidence", "less_than_equal"], ["citations", "value_error"]]
    # json.dumps turns it into a JSON string for the log line.
    return json.dumps(
        [[".".join(str(p) for p in e["loc"]), e["type"]] for e in error.errors()]
    )


# --- The flow -------------------------------------------------------------------
# `async def` = a coroutine: it can `await` slow I/O (the LLM call) and the
# server handles other requests meanwhile. Callers must `await` it too.
async def answer_question(
    llm: LLMClient, question: str, chunks: list[Chunk], calls: list[LLMResult]
) -> AskResponse:
    """Ask the model, validate, repair once, fall back. Raises only LLMError
    (the route turns that into the same fallback)."""
    # Dict comprehension {key: value for ...}: chunk ID -> chunk, for lookups,
    # e.g. {"demo_refund#1": Chunk(...), ...}.
    by_id = {c.id: c for c in chunks}
    # set(by_id) = the dict's keys as a set: the IDs WE sent. This is our
    # source of truth, created by our code, never by the model.
    context = {"sent_ids": set(by_id)}
    first_prompt = build_prompt(question, chunks)  # kept for the repair prompt
    prompt = first_prompt  # the prompt for the current attempt

    # range(1, 3) yields 1, 2 (the end is excluded), so attempt is 1 then 2.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        # `await` pauses here until the model replies (retries happen inside
        # the client). Keyword arguments (system=..., ...) avoid mixing them up.
        result = await llm.complete(
            system=SYSTEM_PROMPT, prompt=prompt, max_tokens=MAX_ANSWER_TOKENS
        )
        # Record every call we paid for, including ones that fail validation.
        calls.append(result)
        try:
            # Parse the JSON text AND validate it in one step. context= passes
            # sent_ids through to citations_must_be_sent_chunks (info.context).
            parsed = ModelAnswer.model_validate_json(result.text, context=context)
        except ValidationError as err:  # `as err` names the caught exception
            # One except covers both bad JSON (type "json_invalid") and bad
            # content (out of range, unknown citation, missing key).
            # logger.warning("... %d ... %s", a, b): the logger fills %d (int)
            # and %s (string) itself, and only if the line is actually logged.
            logger.warning(
                "answer_validation_failed attempt=%d model=%s errors=%s",
                attempt,
                result.model,
                _error_summary(err),  # field + type only: no user text
            )
            if attempt == MAX_ATTEMPTS:  # that was the repair: give up safely
                return fallback_response()
            # Next attempt: same task + the model's bad reply + what was wrong.
            prompt = build_repair_prompt(first_prompt, result.text, err)
            continue  # jump to the next loop iteration (attempt 2)

        # Only reached when validation passed (the except block didn't run).
        return AskResponse(
            answer=parsed.answer,
            # List comprehension: one Citation per cited ID. The snippet comes
            # from OUR chunk (by_id[cid].text), so the model can't invent it.
            # by_id[cid] is safe: the validator already proved cid was sent.
            citations=[
                Citation(source_id=cid, snippet=by_id[cid].text)
                for cid in parsed.citations
            ],
            confidence=parsed.confidence,
            needs_escalation=parsed.needs_escalation,
        )

    # Unreachable: the loop returns on success and on the last failure. It's
    # here so type checkers see the function can never end without a return.
    raise AssertionError("unreachable")
