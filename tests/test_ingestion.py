import io

import pytest
from docx import Document as DocxDocument
from reportlab.pdfgen import canvas

from app.core.config import Settings
from app.core.exceptions import (
    DocumentLoadError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from app.services.ingestion_service import ingest_document


def make_real_pdf_bytes(lines: list[str]) -> bytes:
    """Generate an actual, valid, extractable-text PDF for testing — a hand-crafted
    minimal PDF is too easy to get subtly wrong; reportlab guarantees a real file."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    y = 750
    for line in lines:
        pdf.drawString(72, y, line)
        y -= 20
    pdf.save()
    return buffer.getvalue()


def make_real_docx_bytes(paragraphs: list[str]) -> bytes:
    document = DocxDocument()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_settings(tmp_path, **overrides) -> Settings:
    defaults = dict(
        documents_directory=str(tmp_path),
        allowed_file_types="txt,pdf,docx,md",
        max_upload_size_mb=1,
        chunk_size=50,
        chunk_overlap=10,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_ingest_plain_text_creates_chunks(tmp_path):
    settings = make_settings(tmp_path)
    text = "This is a sentence about the leave policy. " * 20

    result = ingest_document(text.encode("utf-8"), "leave_policy.txt", settings)

    assert result.file_type == "txt"
    assert result.filename == "leave_policy.txt"
    assert len(result.chunks) > 1

    chunk_ids = {chunk.metadata.chunk_id for chunk in result.chunks}
    assert len(chunk_ids) == len(result.chunks)
    assert all(chunk.metadata.document_id == result.document_id for chunk in result.chunks)


def test_unsupported_file_type_raises(tmp_path):
    settings = make_settings(tmp_path)
    with pytest.raises(UnsupportedFileTypeError):
        ingest_document(b"not really an executable", "virus.exe", settings)


def test_oversized_file_raises(tmp_path):
    settings = make_settings(tmp_path, max_upload_size_mb=1)
    big_content = b"x" * (2 * 1024 * 1024)  # 2 MB, over the 1 MB limit
    with pytest.raises(FileTooLargeError):
        ingest_document(big_content, "big.txt", settings)


def test_empty_document_raises(tmp_path):
    settings = make_settings(tmp_path)
    with pytest.raises(EmptyDocumentError):
        ingest_document(b"   \n\n   ", "empty.txt", settings)


def test_corrupted_pdf_raises_document_load_error(tmp_path):
    settings = make_settings(tmp_path)
    with pytest.raises(DocumentLoadError):
        ingest_document(b"this is not a real pdf file", "fake.pdf", settings)


def test_ingest_real_pdf_extracts_text_and_tracks_page_number(tmp_path):
    settings = make_settings(tmp_path, chunk_size=500, chunk_overlap=50)
    pdf_bytes = make_real_pdf_bytes(
        [
            "Employee Leave Policy",
            "Employees are entitled to 18 days of paid leave per year.",
            "Leave requests must be submitted two weeks in advance.",
        ]
    )

    result = ingest_document(pdf_bytes, "leave_policy.pdf", settings)

    assert result.file_type == "pdf"
    assert len(result.chunks) >= 1
    assert result.chunks[0].metadata.page_number == 1  # PDFs are the one format with real pages

    combined_text = " ".join(chunk.content for chunk in result.chunks)
    assert "18 days" in combined_text


def test_ingest_real_docx_extracts_text(tmp_path):
    settings = make_settings(tmp_path, chunk_size=500, chunk_overlap=50)
    docx_bytes = make_real_docx_bytes(
        [
            "Employee Leave Policy",
            "Employees are entitled to 18 days of paid leave per year.",
        ]
    )

    result = ingest_document(docx_bytes, "leave_policy.docx", settings)

    assert result.file_type == "docx"
    assert result.chunks[0].metadata.page_number is None  # DOCX has no reliable page concept

    combined_text = " ".join(chunk.content for chunk in result.chunks)
    assert "18 days" in combined_text
