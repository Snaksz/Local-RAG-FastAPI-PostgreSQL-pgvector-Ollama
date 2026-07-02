"""Tests for plain-text extraction (no external dependencies needed)."""

from pathlib import Path

import pytest

from app.utils.file_loader import UnsupportedFileTypeError, extract_text

DATA_DIR = Path(__file__).parent / "data"


def test_extract_txt():
    text = extract_text(str(DATA_DIR / "sample.txt"), ".txt")
    assert "RAG" in text


def test_extract_markdown():
    text = extract_text(str(DATA_DIR / "sample.md"), ".md")
    assert "Retrieval" in text


def test_unsupported_extension_raises():
    with pytest.raises(UnsupportedFileTypeError):
        extract_text(str(DATA_DIR / "sample.txt"), ".exe")
