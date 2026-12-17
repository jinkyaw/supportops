"""Retrieval stub: returns fixed demo chunks until real retrieval lands (week 3).

Why a stub now: the answer validator needs to know which chunk IDs WE sent the
model. That list must come from our side, never from the model ("the student
can't tell you which pages you handed them"). This stub gives the validator a
real source of truth today; week 3 swaps the body for hybrid search
(BM25 + pgvector, filtered by tenant) without changing the signature.
"""

# dataclass: auto-writes __init__ etc. for a class that just holds data.
from dataclasses import dataclass


# frozen=True: fields can't be changed after creation (immutable, safe to share).
# Chunk("demo_refund#1", "Refunds...") creates one; c.id and c.text read it.
@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document. id format: "<doc>#<section>"."""

    id: str  # e.g. "demo_refund#1"
    text: str  # the chunk's content


# Demo help-centre content. Not tenant-scoped yet: real retrieval must filter
# by tenant_id on every query (CLAUDE.md engineering default).
# tuple[Chunk, ...] = a tuple (an immutable list) of any number of Chunks.
DEMO_CHUNKS: tuple[Chunk, ...] = (
    Chunk("demo_refund#1", "Refunds are accepted within 30 days of purchase."),
    Chunk("demo_renewal#1", "Auto-renewals can be refunded within 14 days of renewal."),
    Chunk("demo_shipping#1", "Standard shipping takes 3-5 business days."),
    Chunk("demo_password#1", "Reset your password from Settings > Security > Reset."),
)


def retrieve(question: str) -> list[Chunk]:
    """Return the chunks to ground the answer in. Stub: always all demo chunks."""
    # list(...) copies the tuple into a new list, so a caller can't change ours.
    # `question` is unused until real retrieval arrives.
    return list(DEMO_CHUNKS)
