from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import EmptyDocumentError
from app.core.logging import get_logger
from app.models.domain import ChunkMetadata, DocumentChunk, IngestedDocument
from app.rag.chunker import split_text
from app.rag.embeddings import get_embedding_function
from app.rag.loaders import load_document
from app.rag.vector_store import VectorStore, get_vector_store
from app.utils.file_utils import sanitize_filename, validate_file
from app.utils.text_utils import clean_text

logger = get_logger(__name__)


class Embedder(Protocol):
    """Anything with this shape can be used for indexing — real or fake, for tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def ingest_document(
    file_bytes: bytes,
    original_filename: str,
    settings: Settings,
) -> IngestedDocument:
    """Validate, load, clean, chunk, and enrich a single uploaded file.

    Does not touch embeddings or ChromaDB — that happens in the retrieval/
    embedding phase, which consumes the chunks this returns.
    """
    filename = sanitize_filename(original_filename)
    allowed_types = [t.strip().lower() for t in settings.allowed_file_types.split(",")]

    file_type = validate_file(
        filename=filename,
        size_bytes=len(file_bytes),
        allowed_types=allowed_types,
        max_size_mb=settings.max_upload_size_mb,
    )

    document_id = uuid4().hex
    upload_timestamp = datetime.now(timezone.utc)

    documents_dir = Path(settings.documents_directory)
    documents_dir.mkdir(parents=True, exist_ok=True)
    stored_path = documents_dir / f"{document_id}_{filename}"
    stored_path.write_bytes(file_bytes)

    logger.info("ingestion started | document_id=%s filename=%s", document_id, filename)

    pages = load_document(stored_path, file_type)

    chunks: list[DocumentChunk] = []
    for page_text, page_number in pages:
        cleaned = clean_text(page_text)
        if not cleaned:
            continue
        for piece in split_text(cleaned, settings.chunk_size, settings.chunk_overlap):
            chunks.append(
                DocumentChunk(
                    content=piece,
                    metadata=ChunkMetadata(
                        document_id=document_id,
                        filename=filename,
                        file_type=file_type,
                        chunk_id=uuid4().hex,
                        page_number=page_number,
                        source=str(stored_path),
                        upload_timestamp=upload_timestamp,
                    ),
                )
            )

    if not chunks:
        raise EmptyDocumentError(f"No extractable text found in '{filename}'")

    logger.info(
        "ingestion finished | document_id=%s filename=%s chunks=%d",
        document_id,
        filename,
        len(chunks),
    )

    return IngestedDocument(
        document_id=document_id,
        filename=filename,
        file_type=file_type,
        upload_timestamp=upload_timestamp,
        chunks=chunks,
    )


def index_document(
    document: IngestedDocument,
    settings: Settings,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
) -> int:
    """Embed an ingested document's chunks and store them in ChromaDB.

    `embedder`/`vector_store` are injectable so tests can pass a fake embedder
    instead of making a real network call to the embeddings API.
    """
    embedder = embedder or get_embedding_function(settings)
    vector_store = vector_store or get_vector_store(settings)

    texts = [chunk.content for chunk in document.chunks]
    vectors = embedder.embed_documents(texts)

    vector_store.add_chunks(
        ids=[chunk.metadata.chunk_id for chunk in document.chunks],
        embeddings=vectors,
        documents=texts,
        metadatas=[chunk.metadata for chunk in document.chunks],
    )

    logger.info(
        "indexing finished | document_id=%s chunks=%d",
        document.document_id,
        len(document.chunks),
    )
    return len(document.chunks)
