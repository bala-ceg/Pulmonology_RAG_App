"""
Observability utilities for the Medical RAG App.

Provides:
1. ECS-format JSON logging (file only → Filebeat → Elasticsearch/Kibana)
2. Clean human-readable logging to stdout (INFO level)
3. /health endpoint with app + DB status
4. Flask before/after_request middleware for request logging

Log architecture:
  stdout  → human-readable  "2026-05-20 00:27:02 [INFO] routes.query: ..."
  LOG_FILE → ECS JSON        {"@timestamp":..., "log.level":"info", ...}

Usage:
    # Call once, early — before any other imports:
    from utils.observability import setup_logging
    setup_logging()

    # Call once after Flask app is created:
    from utils.observability import init_observability
    init_observability(app)

Environment variables:
    LOG_LEVEL  — DEBUG / INFO / WARNING / ERROR, default INFO
    LOG_FILE   — path to write ECS JSON logs (e.g. ./logs/pces.log)
                 If not set, ECS JSON is skipped (stdout only).

To ship logs to Kibana, start the ELK stack:
    docker compose -f docker-compose.elk.yml up -d
Then open http://localhost:5601 → Discover → 'pces-rag-logs-*'.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from flask import Flask, request, jsonify, g, session

# ---------------------------------------------------------------------------
# ANSI strip helper (werkzeug injects colour codes into messages)
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


# ---------------------------------------------------------------------------
# suppress_stdout — silences C-level stdout (e.g. modelscope LOAD REPORT)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def suppress_stdout():
    """
    Context manager that redirects fd 1 (stdout) AND fd 2 (stderr) to /dev/null.
    Used around SentenceTransformer / rlhf_reranker model loads to suppress
    the 'BertModel LOAD REPORT' and tqdm progress bars that write directly to fds.
    """
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        old_stdout = os.dup(1)
        old_stderr = os.dup(2)
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
        try:
            yield
        finally:
            os.dup2(old_stdout, 1)
            os.dup2(old_stderr, 2)
            os.close(old_stdout)
            os.close(old_stderr)
    except Exception:
        yield  # fallback: no suppression if fd ops fail


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


# ---------------------------------------------------------------------------
# ECS JSON Formatter  (file handler only — Kibana)
# ---------------------------------------------------------------------------

class ECSFormatter(logging.Formatter):
    """Formats log records as Elastic Common Schema JSON for Filebeat ingestion."""

    SERVICE_NAME = os.getenv("SERVICE_NAME", "pces-rag-app")
    SERVICE_VERSION = os.getenv("SERVICE_VERSION", "1.0.0")
    ENVIRONMENT = os.getenv("FLASK_ENV", "production")

    def format(self, record: logging.LogRecord) -> str:  # type: ignore[override]
        doc: dict[str, Any] = {
            "@timestamp": datetime.now(timezone.utc).isoformat(),
            "log.level": record.levelname.lower(),
            "message": _strip_ansi(record.getMessage()),
            "service.name": self.SERVICE_NAME,
            "service.version": self.SERVICE_VERSION,
            "environment": self.ENVIRONMENT,
            "log.logger": record.name,
            "log.origin": {
                "file.name": record.pathname,
                "function": record.funcName,
                "line": record.lineno,
            },
        }
        if record.exc_info:
            doc["error"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else "Exception",
                "message": str(record.exc_info[1]),
                "stack_trace": self.formatException(record.exc_info),
            }
        for key, val in record.__dict__.items():
            if key.startswith("ecs_"):
                doc[key[4:]] = val
        return json.dumps(doc, default=str)


# ---------------------------------------------------------------------------
# Human-readable formatter  (stdout — terminal)
# ---------------------------------------------------------------------------

_CONSOLE_FMT = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ---------------------------------------------------------------------------
# Third-party loggers to silence (set to WARNING to reduce noise)
# ---------------------------------------------------------------------------

_SILENT_LOGGERS = [
    "werkzeug",          # HTTP request lines — our observability handles them
    "arxiv",             # Paper fetch internals
    "urllib3",           # HTTP client internals
    "httpx",
    "httpcore",
    "sentence_transformers",  # BERT/SBERT model load reports
    "transformers",
    "huggingface_hub",
    "pinecone",
    "openai._base_client",
    "langchain_core",
    "chromadb",
    "filelock",
]


# ---------------------------------------------------------------------------
# Public setup — call ONCE early in main.py before any other imports
# ---------------------------------------------------------------------------

_logging_configured = False


def setup_logging() -> None:
    """
    Configure root logger with:
      - stdout  → human-readable INFO handler
      - LOG_FILE → ECS JSON INFO handler (if LOG_FILE env var is set)

    Silences noisy third-party libraries.
    Call this once, early — before importing routes/services.
    """
    global _logging_configured
    if _logging_configured:
        return
    _logging_configured = True

    level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)

    root = logging.getLogger()
    # Remove any handlers added by basicConfig or early library imports
    root.handlers.clear()
    root.setLevel(level)

    # ── Terminal: clean human-readable ─────────────────────────────────────
    import sys
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(_CONSOLE_FMT)
    console.setLevel(level)
    root.addHandler(console)

    # ── File: ECS JSON for Kibana ───────────────────────────────────────────
    log_file = os.getenv("LOG_FILE", "")
    if log_file:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        except Exception:
            pass
        fh = logging.FileHandler(log_file)
        fh.setFormatter(ECSFormatter())
        fh.setLevel(level)
        root.addHandler(fh)

    # ── Silence third-party noise ───────────────────────────────────────────
    for name in _SILENT_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    # ── Suppress tqdm progress bars (BERT/SBERT model loading) ─────────────
    os.environ.setdefault("TQDM_DISABLE", "1")
    # Suppress modelscope/ms_swift BertModel LOAD REPORT printouts
    os.environ.setdefault("MODELSCOPE_VERBOSITY", "error")


# ---------------------------------------------------------------------------
# Health check helper
# ---------------------------------------------------------------------------

def _db_status() -> dict[str, Any]:
    """Lightweight PostgreSQL ping."""
    try:
        import psycopg  # type: ignore[import]
        conn_str = (
            f"host={os.getenv('DB_HOST', 'localhost')} "
            f"port={os.getenv('DB_PORT', '5432')} "
            f"dbname={os.getenv('DB_NAME', 'pces_base')} "
            f"user={os.getenv('DB_USER', '')} "
            f"password={os.getenv('DB_PASSWORD', '')} "
            "connect_timeout=2"
        )
        with psycopg.connect(conn_str) as conn:
            conn.execute("SELECT 1")
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "degraded", "error": str(exc)}


# ---------------------------------------------------------------------------
# Flask integration
# ---------------------------------------------------------------------------

def init_observability(app: Flask) -> None:
    """
    Attach HTTP middleware and /health endpoint to the Flask app.
    Call setup_logging() separately (early) before this.
    """
    # Ensure logging is set up even if called standalone
    setup_logging()

    logger = logging.getLogger("observability")

    # Both usage events and legacy prompt/response records use one append-only
    # writer. This avoids competing RotatingFileHandler/direct-append writers.
    from utils.llm_interactions_file import append_llm_interaction_entry


    # route -> inventory service/action/type. The action is stored as a
    # slug so service_name always follows {service_name}-{cmd-button-name}.
    usage_routes = {
        "/data": ("main-chat", "generate", ["LLM"]),
        "/plain_english": ("main-chat", "plain-english", ["LLM"]),
        "/transcribe": ("main-chat-audio-input", "start-stop-recording", ["Data transaction"]),
        "/transcribe_patient_notes": ("record-patient-notes", "start-stop-recording", ["Data transaction"]),
        "/generate_summary": ("clinical-summary", "generate-summary", ["LLM"]),
        "/transcribe_doctor_patient_conversation": ("doctor-patient-conversation", "start-stop-recording", ["Data transaction"]),
        "/translate_audio": ("multilingual-conversation", "start-conversation", ["LLM"]),
        "/generate_chat_pdf": ("main-chat-save-file", "save-pdf", ["Data transaction", "Data storage"]),
        "/generate_patient_pdf": ("record-patient-notes-save-file", "save-pdf", ["Data transaction", "Data storage"]),
        "/generate_conversation_pdf": ("doctor-patient-conversation-save-file", "save-pdf", ["Data transaction", "Data storage"]),
        "/upload_adhoc_pdf": ("document-upload-adhoc-rag", "upload-files", ["Data transaction", "Data storage"]),
    }

    def _usage_action(path: str):
        if path.startswith("/api/patient/") and path.endswith("/ai_summary"):
            return "ehr-ai-patient-clinical-summary", "load-on-patient-selected", ["LLM"]
        return usage_routes.get(path)

    def _identity_value(*keys: str) -> str:
        try:
            identity = session.get("pces_identity") or {}
            for key in keys:
                value = identity.get(key) or session.get(key)
                if value:
                    return str(value).strip()
        except Exception:
            pass
        return ""

    def _identity_uuid(*keys: str) -> str | None:
        value = _identity_value(*keys)
        if not value:
            return None
        try:
            return str(uuid.UUID(value))
        except (ValueError, TypeError, AttributeError):
            return None

    def _request_patient_uuid() -> str | None:
        """Patient for this request: /api/patient/<id>/... path, else patient_id
        (or patientId) in the JSON body or form."""
        try:
            path_match = re.match(r"^/api/patient/([^/]+)/", request.path)
            body = request.get_json(silent=True) or {}
            if not isinstance(body, dict):
                body = {}
            value = (path_match.group(1) if path_match else None) \
                or body.get("patient_id") or body.get("patientId") \
                or request.form.get("patient_id")
            return str(uuid.UUID(str(value).strip())) if value else None
        except Exception:
            # Never let body parsing (e.g. RequestEntityTooLarge) break the response.
            return None

    # tenant_id -> ORGANIZATION party_id (hospital); stable, so cache per process.
    _tenant_hospital_cache: dict[str, str] = {}

    def _resolve_hospital_id(cursor, tenant_id: str) -> str | None:
        cached = _tenant_hospital_cache.get(tenant_id)
        if cached:
            return cached
        from routes.disciplines import _resolve_tenant_hospital_party
        resolved = _resolve_tenant_hospital_party(cursor, tenant_id) or {}
        hospital_id = resolved.get("hospital_id") or None
        if hospital_id:  # cache hits only, so a later tenant mapping is picked up
            _tenant_hospital_cache[tenant_id] = hospital_id
        return hospital_id

    def _usage_session_started_at(tenant_id: str | None, doctor_id: str | None,
                                  event_time: str) -> str | None:
        """Start time of the current login session's usage file.

        Normally stamped at login (utils.tenant_usage_upload.start_usage_session)
        so every event of that login goes to one file. Sessions without a
        marker (e.g. logged in before this change) are stamped on their first
        tracked event. Resets when the tenant/doctor changes or after logout.
        """
        try:
            if not tenant_id or not doctor_id:
                session.pop("pces_usage_session", None)
                return None
            key = f"{tenant_id}:{doctor_id}"
            marker = session.get("pces_usage_session") or {}
            if marker.get("key") != key or not marker.get("started_at"):
                marker = {"key": key, "started_at": event_time}
                session["pces_usage_session"] = marker
            return marker["started_at"]
        except Exception:
            return None

    def _persist_service_usage_event(record: dict[str, Any]) -> None:
        """Persist an application service event in the shared p_usage_event table.

        LLM token rows continue to be written by interaction_log_service.py.
        Service rows use usage_type='Service', quantity=1 and unit='event';
        event_type carries the business classification (for example,
        Data transaction or Data storage).
        """
        tenant_id = record.get("tenant_id")
        doctor_id = record.get("doctor_id")
        if not tenant_id or not doctor_id:
            logger.warning(
                "Skipping service usage insert: valid tenant_id and doctor_id are required "
                "request_id=%s route=%s",
                record.get("request_id"),
                record.get("route"),
            )
            return

        try:
            import psycopg
            from config import Config

            kwargs = {
                "host": Config.PG_TOOL_HOST,
                "port": Config.PG_TOOL_PORT or "5432",
                "dbname": Config.PG_TOOL_NAME,
                "user": Config.PG_TOOL_USER,
                "password": Config.PG_TOOL_PASSWORD,
                "connect_timeout": 10,
                "options": "-c search_path=ehr_ccm_schema,public",
            }
            if not all(kwargs.get(key) for key in ("host", "dbname", "user", "password")):
                raise RuntimeError("EHR/CCM PG_TOOL database connection is not configured")

            request_id = str(uuid.UUID(str(record.get("request_id"))))
            occurred_at = datetime.fromisoformat(record["@timestamp"])
            if occurred_at.tzinfo is None:
                occurred_at = occurred_at.replace(tzinfo=timezone.utc)

            # The table has a unique (tenant_id, idempotency_key) constraint.
            # Use a stable key so a retried middleware write cannot duplicate
            # the same request-level service event.
            idempotency_key = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"pces:p_usage_event:service:{tenant_id}:{request_id}",
                )
            )
            metadata = {
                "source": "application_service",
                "service_name": record.get("service_name"),
                "service_area": record.get("service_area"),
                "cmd_button_name": record.get("cmd_button_name"),
            }

            with psycopg.connect(**kwargs) as conn:
                with conn.cursor() as cursor:
                    # hospital_id and patient_id are FKs to p_party: resolve the
                    # hospital from the tenant, and drop an unknown patient id.
                    if not record.get("hospital_id"):
                        try:
                            record["hospital_id"] = _resolve_hospital_id(cursor, tenant_id)
                        except Exception:
                            logger.exception("Unable to resolve hospital for tenant_id=%s", tenant_id)
                            conn.rollback()
                            record["hospital_id"] = None
                    if record.get("patient_id"):
                        cursor.execute(
                            "SELECT 1 FROM ehr_ccm_schema.p_party WHERE party_id = %s",
                            (record["patient_id"],),
                        )
                        if cursor.fetchone() is None:
                            record["patient_id"] = None
                    cursor.execute(
                        """
                        INSERT INTO ehr_ccm_schema.p_usage_event (
                            usage_event_id, tenant_id, doctor_id,
                            occurred_at, recorded_at, usage_type,
                            quantity, unit, provider, model_name,
                            request_id, idempotency_key, metadata,
                            hospital_id, patient_id,
                            service_name, service_area, cmd_button_name,
                            event_type, http_method, route, status_code,
                            duration_ms
                        ) VALUES (
                            %s, %s, %s, %s, NOW(), %s,
                            %s, %s, %s, %s,
                            %s, %s, %s::jsonb,
                            %s, %s,
                            %s, %s, %s, %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
                        """,
                        (
                            str(uuid.uuid4()),
                            tenant_id,
                            doctor_id,
                            occurred_at,
                            "Service",
                            1,
                            "event",
                            None,
                            None,
                            request_id,
                            idempotency_key,
                            json.dumps(metadata),
                            record.get("hospital_id") or None,
                            record.get("patient_id") or None,
                            record["service_name"],
                            record.get("service_area"),
                            record.get("cmd_button_name"),
                            record.get("type") or [],
                            record.get("http_method"),
                            record.get("route"),
                            record.get("status_code"),
                            record.get("duration_ms"),
                        ),
                    )
                conn.commit()
        except Exception:
            logger.exception(
                "Failed to persist service usage event request_id=%s route=%s",
                record.get("request_id"),
                record.get("route"),
            )

    # ── before_request: stamp start time + request ID ──────────────────────
    @app.before_request
    def _before() -> None:
        g._obs_start = time.perf_counter()
        g._obs_request_id = str(uuid.uuid4())

    # ── after_request: single structured log per request ───────────────────
    @app.after_request
    def _after(response):  # type: ignore[return]
        duration_ms = (time.perf_counter() - getattr(g, "_obs_start", time.perf_counter())) * 1000
        method = request.method
        status = response.status_code
        path = request.path

        # Skip favicon / Chrome devtools noise
        if path in ("/favicon.ico",) or path.startswith("/.well-known/"):
            return response

        if not _identity_value("tenant_id"):
            # Logged out: the next login starts a new tenant-usage file.
            try:
                session.pop("pces_usage_session", None)
            except Exception:
                pass

        usage_action = _usage_action(path)
        if usage_action:
            service_area, cmd_button_name, classifications = usage_action
            # Required format: {service_name}-{cmd-button-name}.
            # service_area identifies the UI service/screen, while the action
            # slug identifies the command/button that initiated the operation.
            base_service_name = re.sub(r"[^a-z0-9]+", "-", service_area.lower()).strip("-")
            service_name = f"{base_service_name}-{cmd_button_name}"
            usage_record = {
                "@timestamp": datetime.now(timezone.utc).isoformat(),
                # hospital_id is a FK to p_party (ORGANIZATION), not the tenant UUID.
                "hospital_id": None,  # resolved from tenant_id at insert time
                "tenant_id": _identity_uuid("tenant_id"),
                # Login stores the signed-in provider as pces_identity["party_id"].
                "doctor_id": _identity_uuid("doctor_id", "p_doctor_id", "party_id"),
                "patient_id": _identity_uuid("patient_id", "p_patient_id") or _request_patient_uuid(),
                "service_name": service_name,
                "service_area": service_area,
                "cmd_button_name": cmd_button_name,
                "type": classifications,
                "http_method": method,
                "route": path,
                "status_code": status,
                "duration_ms": round(duration_ms, 2),
                "request_id": getattr(g, "_obs_request_id", ""),
            }
            usage_record["session_started_at"] = _usage_session_started_at(
                usage_record["tenant_id"], usage_record["doctor_id"], usage_record["@timestamp"]
            )

            # The LLM interaction pipeline attaches its PII-masked legacy
            # details to Flask g during this same request. Embed them in this
            # service-usage event so one JSON record contains both views.
            interaction_details = getattr(g, "_llm_interaction_details", None)
            if interaction_details:
                usage_record["interaction_details"] = interaction_details
            # Persist first so the JSON file record carries the resolved
            # hospital_id / patient_id that were written to PostgreSQL.
            _persist_service_usage_event(usage_record)
            try:
                append_llm_interaction_entry(
                    json.dumps(usage_record, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            except Exception:
                logger.exception("Failed to write usage event to llm_interactions.log")
            # Copy the same event to Azure under tenant-usage/<YYYY>/<MON>/.
            try:
                from utils.tenant_usage_upload import upload_tenant_usage_event
                upload_tenant_usage_event(usage_record)
            except Exception:
                logger.exception("Failed to queue tenant usage upload")

        level = logging.WARNING if status >= 400 else logging.INFO
        logger.log(
            level,
            "%s %s → %d  (%.0fms)",
            method, path, status, duration_ms,
            extra={
                "ecs_http.request.method": method,
                "ecs_url.path": path,
                "ecs_http.response.status_code": status,
                "ecs_event.duration": int(duration_ms * 1e6),
                "ecs_transaction.id": getattr(g, "_obs_request_id", ""),
            },
        )
        return response

    # ── /health endpoint ────────────────────────────────────────────────────
    @app.route("/health", methods=["GET"])
    def health():
        db = _db_status()
        status = "ok" if db["status"] == "ok" else "degraded"
        payload = {
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": ECSFormatter.SERVICE_NAME,
            "version": ECSFormatter.SERVICE_VERSION,
            "components": {"database": db},
        }
        return jsonify(payload), (200 if status == "ok" else 207)

    logger.info("Observability initialised (ELK logging enabled)")


