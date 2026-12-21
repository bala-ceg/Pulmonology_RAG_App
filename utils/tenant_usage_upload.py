"""Upload each tenant usage event to Azure Blob Storage, filed by month.

Blob path:
    pces/documents/tenant-usage/<YYYY>/<MON>/<tenant_id>-<doctor_id>-<YYYY-MM-DD-HH-MM-SS>.txt

e.g. pces/documents/tenant-usage/2026/DEC/754965bb-...-7beb0d81-...-2026-12-21-10-15-30.txt

One file per login session: the timestamp (UTC) is the login time
(record["session_started_at"], stamped at login and carried by the middleware), and
every event of that session is appended to it as one JSON line (append blob).
A session that crosses a month boundary stays in the month it started. Uploads run on one background
worker thread and never affect the request; events still queued when the
process exits are lost (the DB row and local log line remain).
"""
from __future__ import annotations

import json
import logging
import queue
import threading
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("tenant_usage_upload")

TENANT_USAGE_PREFIX = "pces/documents/tenant-usage"

_client_lock = threading.Lock()
_container_client = None

# One worker thread drains a bounded queue, so a slow or down Azure cannot pile
# up threads. When the queue is full the event is dropped (DB and log keep it).
_QUEUE_MAX = 1000
_queue: "queue.Queue[dict[str, Any]]" = queue.Queue(maxsize=_QUEUE_MAX)
_worker_lock = threading.Lock()
_worker: threading.Thread | None = None


def _get_container_client():
    """Lazily build one container client from the env connection string."""
    global _container_client
    with _client_lock:
        if _container_client is None:
            from azure.storage.blob import BlobServiceClient
            from config import Config

            conn = Config.AZURE_STORAGE_CONNECTION_STRING
            container = Config.AZURE_STORAGE_CONTAINER_NAME or "contoso"
            if not conn:
                raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING is not configured")
            _container_client = BlobServiceClient.from_connection_string(
                conn
            ).get_container_client(container)
        return _container_client


def start_usage_session(flask_session, tenant_id: str, party_id: str) -> None:
    """Stamp a new tenant-usage file for this login (call right after login).

    Every later usage event of this login is appended to the file named by this
    time, so the stamp must be set once at login, not per request.
    """
    flask_session["pces_usage_session"] = {
        "key": f"{tenant_id}:{party_id}",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }


def tenant_usage_blob_path(tenant_id: str, doctor_id: str, started_at: datetime) -> str:
    started_at = started_at.astimezone(timezone.utc)
    month_folder = f"{started_at:%Y}/{started_at.strftime('%b').upper()}"
    stamp = started_at.strftime("%Y-%m-%d-%H-%M-%S")
    return f"{TENANT_USAGE_PREFIX}/{month_folder}/{tenant_id}-{doctor_id}-{stamp}.txt"


def _upload(record: dict[str, Any]) -> None:
    try:
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError
        from azure.storage.blob import ContentSettings

        # One file per login session: name it by the session's login time.
        started = datetime.fromisoformat(record.get("session_started_at") or record["@timestamp"])
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        path = tenant_usage_blob_path(record["tenant_id"], record["doctor_id"], started)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"

        blob = _get_container_client().get_blob_client(path)
        try:
            # IfMissing: create only when absent, never reset an existing file.
            blob.create_append_blob(
                content_settings=ContentSettings(content_type="text/plain; charset=utf-8"),
                match_condition=MatchConditions.IfMissing,
            )
        except (ResourceExistsError, ResourceModifiedError):
            pass  # same tenant/doctor/second: append to the existing file
        blob.append_block(line.encode("utf-8"))
        logger.info("Uploaded tenant usage event to %s", path)
    except Exception:
        logger.exception(
            "Tenant usage upload failed request_id=%s route=%s",
            record.get("request_id"),
            record.get("route"),
        )


def _worker_loop() -> None:
    while True:
        record = _queue.get()
        try:
            _upload(record)
        finally:
            _queue.task_done()


def _ensure_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(
                target=_worker_loop, name="tenant-usage-upload", daemon=True
            )
            _worker.start()


def upload_tenant_usage_event(record: dict[str, Any]) -> None:
    """Queue one usage event for upload; skipped without tenant_id and doctor_id,
    or when Azure storage is not configured (e.g. local dev)."""
    if not record.get("tenant_id") or not record.get("doctor_id"):
        return
    from config import Config
    if not Config.AZURE_STORAGE_CONNECTION_STRING:
        return
    _ensure_worker()
    try:
        _queue.put_nowait(dict(record))
    except queue.Full:
        logger.warning(
            "Tenant usage upload queue full; dropped request_id=%s", record.get("request_id")
        )
