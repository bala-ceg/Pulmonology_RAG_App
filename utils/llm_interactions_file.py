"""Single append-only writer for logs/llm_interactions.log.

Both structured service-usage events and legacy human-readable interaction
records are retained in this file. Records are appended in one OS write so
separate Flask workers do not share competing rotation handlers.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

_WRITE_LOCK = threading.Lock()


def _log_path() -> Path:
    configured = os.getenv("LLM_INTERACTIONS_LOG_FILE")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / "logs" / "llm_interactions.log"


def append_llm_interaction_entry(entry: str) -> None:
    """Append one complete record; raise on failure for caller-side reporting."""
    path = _log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = entry.encode("utf-8")
    with _WRITE_LOCK:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o640)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
