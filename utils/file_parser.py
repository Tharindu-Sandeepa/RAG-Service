import csv
import io
import logging
import os

logger = logging.getLogger(__name__)

# Mapping of file extensions to mime types
EXTENSION_MIME_MAP = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".csv": "text/csv",
}


def get_mime_type(file_path: str) -> str:
    """Determine mime type from file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    return EXTENSION_MIME_MAP.get(ext, "application/octet-stream")


def parse_file(file_path: str, mime_type: str) -> str:
    """
    Extract all text from a file. Returns a single string.
    Dispatch to the correct parser based on mime_type or file extension.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf" or "pdf" in mime_type:
        return _parse_pdf(file_path)
    elif ext == ".docx" or "wordprocessingml" in mime_type:
        return _parse_docx(file_path)
    elif ext == ".csv" or "csv" in mime_type:
        return _parse_csv(file_path)
    elif ext == ".txt" or "text/plain" in mime_type:
        return _parse_txt(file_path)
    else:
        logger.warning("Unsupported file type: %s (mime: %s)", ext, mime_type)
        return ""


def _parse_pdf(file_path: str) -> str:
    """
    Use PyMuPDF (fitz). Extract text from all pages.
    Join page texts with double newline.
    Handle encrypted/corrupt PDFs gracefully (return empty string + log warning).
    """
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        pages: list[str] = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                pages.append(text.strip())
        doc.close()
        return "\n\n".join(pages)
    except Exception as e:
        logger.warning("Failed to parse PDF %s: %s", file_path, e)
        return ""


def _parse_docx(file_path: str) -> str:
    """
    Use python-docx. Extract text from all paragraphs.
    Join with newline.
    """
    try:
        from docx import Document

        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    except Exception as e:
        logger.warning("Failed to parse DOCX %s: %s", file_path, e)
        return ""


def _parse_txt(file_path: str) -> str:
    """
    Read the file with UTF-8 encoding, fallback to latin-1 if UnicodeDecodeError.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        logger.info("UTF-8 decode failed for %s, falling back to latin-1", file_path)
        with open(file_path, "r", encoding="latin-1") as f:
            return f.read()
    except Exception as e:
        logger.warning("Failed to parse TXT %s: %s", file_path, e)
        return ""


def _parse_csv(file_path: str) -> str:
    """
    Use Python's csv module. Convert each row to a readable string.
    Format: "Column1: value1 | Column2: value2 | ..."
    Join rows with newline.
    """
    try:
        rows: list[str] = []
        with open(file_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return ""
            for row in reader:
                parts = [f"{col}: {val}" for col, val in row.items() if val]
                if parts:
                    rows.append(" | ".join(parts))
        return "\n".join(rows)
    except UnicodeDecodeError:
        # Retry with latin-1
        rows = []
        with open(file_path, "r", encoding="latin-1", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return ""
            for row in reader:
                parts = [f"{col}: {val}" for col, val in row.items() if val]
                if parts:
                    rows.append(" | ".join(parts))
        return "\n".join(rows)
    except Exception as e:
        logger.warning("Failed to parse CSV %s: %s", file_path, e)
        return ""
