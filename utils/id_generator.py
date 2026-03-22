import uuid


def generate_rag_id() -> str:
    """Generate a unique RAG ID. Format: rag_<12 hex chars>"""
    return f"rag_{uuid.uuid4().hex[:12]}"


def generate_file_id() -> str:
    """Generate a unique file record ID. Format: file_<12 hex chars>"""
    return f"file_{uuid.uuid4().hex[:12]}"
