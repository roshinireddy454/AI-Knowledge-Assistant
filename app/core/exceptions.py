class AppError(Exception):
    """Base class for application errors that map to a safe, user-facing response."""


class UnsupportedFileTypeError(AppError):
    """Raised when an uploaded file's extension isn't in the allowed list."""


class FileTooLargeError(AppError):
    """Raised when an uploaded file exceeds the configured size limit."""


class EmptyDocumentError(AppError):
    """Raised when a document contains no extractable text after cleaning."""


class DocumentLoadError(AppError):
    """Raised when a file can't be parsed by its format-specific loader."""


class EmptyQuestionError(AppError):
    """Raised when a chat question is empty or whitespace-only."""


class DocumentNotFoundError(AppError):
    """Raised when a document_id doesn't match anything in the vector store."""


class ConversationNotFoundError(AppError):
    """Raised when a conversation_id doesn't match anything in memory."""


# Every AppError not listed here maps to 400. Unlisted, non-AppError exceptions
# (a ChromaDB failure, an LLM API error, etc.) never reach this map at all —
# they're caught by the generic handler in main.py and turned into a safe 500.
_STATUS_CODES: dict[type[AppError], int] = {
    UnsupportedFileTypeError: 400,
    FileTooLargeError: 400,
    EmptyDocumentError: 422,
    DocumentLoadError: 422,
    EmptyQuestionError: 422,
    DocumentNotFoundError: 404,
    ConversationNotFoundError: 404,
}


def status_code_for(error: AppError) -> int:
    return _STATUS_CODES.get(type(error), 400)
