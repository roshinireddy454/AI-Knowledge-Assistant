from pathlib import Path

from app.core.exceptions import FileTooLargeError, UnsupportedFileTypeError


def get_file_extension(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def sanitize_filename(filename: str) -> str:
    """Strip any directory components so a crafted filename can't escape the upload folder."""
    return Path(filename).name


def validate_file(
    filename: str,
    size_bytes: int,
    allowed_types: list[str],
    max_size_mb: int,
) -> str:
    """Validate type and size, returning the normalized file type (e.g. 'pdf')."""
    file_type = get_file_extension(filename)
    if file_type not in allowed_types:
        raise UnsupportedFileTypeError(
            f"'.{file_type}' is not supported. Allowed types: {', '.join(allowed_types)}"
        )

    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileTooLargeError(
            f"File is {size_bytes / (1024 * 1024):.1f} MB, which exceeds the {max_size_mb} MB limit"
        )

    return file_type
