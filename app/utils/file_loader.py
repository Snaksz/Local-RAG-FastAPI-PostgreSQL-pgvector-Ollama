"""Text extraction for uploaded documents (PDF, TXT, Markdown, optional DOCX)."""

from pathlib import Path

from pypdf import PdfReader


class UnsupportedFileTypeError(ValueError):
    """Raised when a file extension has no registered extractor."""


def _extract_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _extract_plain_text(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8", errors="ignore")


def _extract_docx(file_path: str) -> str:
    try:
        import docx  # python-docx; optional dependency
    except ImportError as exc:
        raise UnsupportedFileTypeError(
            "python-docx is not installed; install it to support .docx uploads."
        ) from exc

    document = docx.Document(file_path)
    return "\n\n".join(p.text for p in document.paragraphs)


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".txt": _extract_plain_text,
    ".md": _extract_plain_text,
    ".docx": _extract_docx,
}


def extract_text(file_path: str, file_ext: str) -> str:
    """Dispatch to the correct extractor based on file extension."""
    extractor = _EXTRACTORS.get(file_ext.lower())
    if extractor is None:
        raise UnsupportedFileTypeError(f"No text extractor registered for '{file_ext}'.")
    return extractor(file_path)
