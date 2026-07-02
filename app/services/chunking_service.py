"""A simple recursive character text splitter.

Strategy: try to split on the "biggest" separator first (paragraph breaks),
and only fall back to smaller separators (lines, sentences, words, raw
characters) for pieces that are still too large. This keeps chunks aligned
to natural text boundaries whenever possible while guaranteeing every chunk
respects the target size. Adjacent chunks overlap so context is not lost
at chunk boundaries, and chunk order is always preserved.
"""

from app.config import settings

# Ordered from "largest" semantic unit to "smallest".
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_on_separator(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    return text.split(separator)


def _merge_pieces(pieces: list[str], separator: str, chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack small pieces into chunks up to `chunk_size`, carrying
    `overlap` characters of trailing context into the next chunk."""
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        candidate = current + separator + piece if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            # Start the next chunk with the overlapping tail of the previous one.
            tail = current[-overlap:] if overlap > 0 else ""
            current = (tail + separator + piece) if tail else piece
        else:
            # A single piece is already too large; it will be recursively
            # split by the caller, so just emit it as-is for now.
            current = piece

    if current:
        chunks.append(current)

    return chunks


def _recursive_split(text: str, chunk_size: int, overlap: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        # Base case: hard-cut by character count with overlap.
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap if end - overlap > start else end
        return chunks

    separator, *rest = separators
    pieces = _split_on_separator(text, separator)
    merged = _merge_pieces(pieces, separator, chunk_size, overlap)

    # Any merged piece still too large gets recursively split with the next
    # (smaller) separator in the list.
    result: list[str] = []
    for piece in merged:
        if len(piece) > chunk_size:
            result.extend(_recursive_split(piece, chunk_size, overlap, rest))
        elif piece.strip():
            result.append(piece)
    return result


def split_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split `text` into ordered, overlapping chunks.

    Args:
        text: Raw extracted document text.
        chunk_size: Max characters per chunk (defaults to settings.CHUNK_SIZE, ~800 tokens / 3000 chars).
        chunk_overlap: Overlap characters between consecutive chunks (defaults to settings.CHUNK_OVERLAP, ~150 tokens / 500 chars).

    Returns:
        Ordered list of text chunks (index in the list == chunk order).
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    normalized = text.strip()
    if not normalized:
        return []

    return _recursive_split(normalized, chunk_size, chunk_overlap, _SEPARATORS)
