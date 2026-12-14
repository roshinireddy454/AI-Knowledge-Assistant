from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.core.exceptions import DocumentLoadError

# Each loader returns a list of (text, page_number) pairs.
# page_number is None for formats without a real page concept (txt, md, docx).
PageList = list[tuple[str, int | None]]


def load_pdf(path: Path) -> PageList:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Could not read PDF '{path.name}': {exc}") from exc

    pages: PageList = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((text, index + 1))
    return pages


def load_docx(path: Path) -> PageList:
    try:
        document = DocxDocument(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Could not read DOCX '{path.name}': {exc}") from exc

    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    return [(text, None)]


def load_text(path: Path) -> PageList:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        raise DocumentLoadError(f"Could not read file '{path.name}': {exc}") from exc
    return [(text, None)]


_LOADERS = {
    "pdf": load_pdf,
    "docx": load_docx,
    "txt": load_text,
    "md": load_text,
}


def load_document(path: Path, file_type: str) -> PageList:
    loader = _LOADERS.get(file_type)
    if loader is None:
        raise DocumentLoadError(f"No loader registered for file type '.{file_type}'")
    return loader(path)
