from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.api.dependencies import get_embedder_singleton, get_vector_store_singleton
from app.core.config import Settings, get_settings
from app.core.exceptions import DocumentNotFoundError, UnsupportedFileTypeError
from app.core.rate_limit import limiter
from app.models.responses import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
)
from app.services.ingestion_service import index_document, ingest_document

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentUploadResponse)
@limiter.limit(get_settings().rate_limit_upload)
async def upload_document(
    request: Request,  # required by @limiter.limit to identify the caller by IP
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    embedder=Depends(get_embedder_singleton),
    vector_store=Depends(get_vector_store_singleton),
) -> DocumentUploadResponse:
    if not file.filename:
        raise UnsupportedFileTypeError("Uploaded file must have a filename")

    file_bytes = await file.read()
    document = ingest_document(file_bytes, file.filename, settings)
    index_document(document, settings, embedder=embedder, vector_store=vector_store)

    return DocumentUploadResponse(
        document_id=document.document_id,
        filename=document.filename,
        status="indexed",
        chunk_count=len(document.chunks),
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(vector_store=Depends(get_vector_store_singleton)) -> DocumentListResponse:
    documents = vector_store.list_documents()
    return DocumentListResponse(
        documents=[
            DocumentSummary(
                document_id=doc["document_id"],
                filename=doc.get("filename"),
                file_type=doc.get("file_type"),
                chunk_count=doc["chunk_count"],
            )
            for doc in documents
        ]
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: str,
    vector_store=Depends(get_vector_store_singleton),
) -> DocumentDeleteResponse:
    deleted_chunks = vector_store.delete_document(document_id)
    if deleted_chunks == 0:
        raise DocumentNotFoundError(f"No document found with id '{document_id}'")
    return DocumentDeleteResponse(document_id=document_id, deleted_chunks=deleted_chunks)
