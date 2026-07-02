"""Retrieval-Augmented Generation: builds a grounded prompt from retrieved
chunks (+ optional recent chat history) and asks the local Ollama chat
model to answer strictly from that context."""

from app.config import settings
from app.services import ollama_service
from app.services.retrieval_service import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "provided context extracted from the user's own documents. "
    "Rules:\n"
    "1. Base your answer strictly on the given context. Do not use outside knowledge.\n"
    "2. If the context does not contain enough information to answer the "
    "question, clearly say: \"The provided documents do not contain enough "
    "information to answer this question.\"\n"
    "3. Never fabricate facts, sources, or details that are not in the context.\n"
    "4. When you use information from the context, keep your answer concise and factual.\n"
)


def compute_confidence(retrieved: list[RetrievedChunk]) -> str:
    """Confidence is derived from how similar the best-matching chunks are
    to the query. This is a heuristic, not a calibrated probability:
      - High:   top match is a strong semantic match
      - Medium: top match is a moderate match
      - Low:    weak or no matches at all
    """
    if not retrieved:
        return "Low"

    top_score = retrieved[0].similarity_score
    if top_score >= settings.HIGH_CONFIDENCE_THRESHOLD:
        return "High"
    if top_score >= settings.MEDIUM_CONFIDENCE_THRESHOLD:
        return "Medium"
    return "Low"


def build_context_block(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block the model can cite."""
    if not retrieved:
        return "(no relevant context was found in the document store)"

    sections = []
    for i, item in enumerate(retrieved, start=1):
        sections.append(
            f"[Source {i}: {item.document.filename}, chunk #{item.chunk.chunk_index}]\n"
            f"{item.chunk.content}"
        )
    return "\n\n".join(sections)


def generate_answer(
    question: str,
    retrieved: list[RetrievedChunk],
    history: list[dict[str, str]] | None = None,
) -> str:
    """Build the grounded prompt and call the local Ollama chat model.

    `history` is a list of {"role": "user"|"assistant", "content": str}
    from earlier turns in the same conversation, most-recent-last.
    """
    context_block = build_context_block(retrieved)

    user_turn = (
        f"Context from documents:\n{'-' * 40}\n{context_block}\n{'-' * 40}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above. If it's insufficient, say so explicitly."
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_turn})

    return ollama_service.chat_completion(messages)
