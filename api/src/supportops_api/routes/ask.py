from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

router = APIRouter(prefix="/v1", tags=["ask"])

# Bounded input: caps prompt tokens (cost + latency) and limits abuse.
Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class AskRequest(BaseModel):
    # Reject unknown fields, e.g. a client-sent tenant_id (ADR-0002).
    model_config = ConfigDict(extra="forbid")

    question: Question


class Citation(BaseModel):
    # Placeholder shape; finalised with the answer schema on Wed 16 Dec.
    source_id: str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)
    needs_escalation: bool


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    # Stub until the LLM client lands (Tue 15 Dec). It answers nothing, so it
    # says so honestly: zero confidence and escalate to a human.
    return AskResponse(
        answer="SupportOps is not connected to a model yet.",
        citations=[],
        confidence=0.0,
        needs_escalation=True,
    )
