"""Single append-only writer for logs/llm_interactions.log.

Both structured service-usage events and legacy human-readable interaction
records are retained in this file. A process lock plus an OS file lock keeps
complete records from interleaving across threads and Flask worker processes.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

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
    payload = memoryview(entry.encode("utf-8"))

    with _WRITE_LOCK:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o640)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            while payload:
                written = os.write(fd, payload)
                if written <= 0:
                    raise OSError("Could not complete append to interaction log")
                payload = payload[written:]
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
