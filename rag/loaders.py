"""Load documents (.txt, .md, .pdf) into pages of plain text."""

import io
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class Page:
    """One page of text from a document. Text files are a single page."""

    source: str        # file name, shown when citing sources
    page: int | None   # page number for PDFs, None for text files
    text: str


def load_file(path):
    """Load a document from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return load_bytes(path.name, path.read_bytes())


def load_bytes(name, data):
    """Load a document from raw bytes (used for files uploaded in the web app)."""
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{extension}'. Supported: {supported}")

    if extension == ".pdf":
        pages = _load_pdf(name, data)
    else:
        text = data.decode("utf-8", errors="replace")
        pages = [Page(source=name, page=None, text=text)]

    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise ValueError(
            f"No text found in '{name}'. If it is a scanned PDF, it needs OCR first."
        )
    return pages


def _load_pdf(name, data):
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = pdf_page.extract_text() or ""
        pages.append(Page(source=name, page=number, text=text))
    return pages
