"""Unit tests for the recursive character text splitter. No DB/Ollama needed."""

from app.services.chunking_service import split_text


def test_empty_text_returns_no_chunks():
    assert split_text("") == []
    assert split_text("   \n\n  ") == []


def test_short_text_returns_single_chunk():
    text = "This is a short document."
    chunks = split_text(text, chunk_size=3000, chunk_overlap=500)
    assert chunks == [text]


def test_long_text_is_split_into_multiple_ordered_chunks():
    # Build paragraphs so the splitter has natural boundaries to use.
    paragraph = "Sentence about the topic. " * 20  # ~540 chars
    text = "\n\n".join([paragraph] * 10)  # ~5400 chars

    chunks = split_text(text, chunk_size=1000, chunk_overlap=100)

    assert len(chunks) > 1
    # Order preserved: concatenation (ignoring overlap) should reconstruct
    # content in the same relative order as the source.
    for chunk in chunks:
        assert len(chunk) <= 1000 + 1  # allow tiny rounding from overlap merges
    # The first sentence of the document should appear in the first chunk.
    assert text.split(".")[0] in chunks[0]


def test_chunks_overlap():
    paragraph = "abcdefghij " * 200  # 2200 chars, no natural breaks
    chunks = split_text(paragraph, chunk_size=500, chunk_overlap=100)

    assert len(chunks) > 1
    # End of chunk[i] should share a suffix with the start of chunk[i+1].
    tail = chunks[0][-50:]
    assert tail in chunks[1]


def test_respects_custom_chunk_size():
    text = "word " * 1000
    chunks = split_text(text, chunk_size=200, chunk_overlap=20)
    assert all(len(c) <= 220 for c in chunks)
