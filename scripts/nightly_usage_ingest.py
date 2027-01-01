"""Nightly batch: read tenant usage log files from Azure and insert them into EHR tables.

Source: the per-session files under pces/documents/tenant-usage/<YYYY>/<MON>/
(one JSON usage event per line, written by utils/tenant_usage_upload.py).

For each event whose @timestamp falls on the target day (UTC):
  - service row  -> ehr_ccm_schema.p_usage_event (usage_type='Service')
  - LLM tokens   -> ehr_ccm_schema.p_usage_event (InPutTokens / OutputTokens),
                    when the event carries interaction_details with token counts

Both inserts use the same idempotency keys as the live path
(ON CONFLICT (tenant_id, idempotency_key) DO NOTHING), so rows the app already
wrote are skipped and re-running a day is safe.

Usage:
    python scripts/nightly_usage_ingest.py                  # yesterday (UTC)
    python scripts/nightly_usage_ingest.py --date 2026-12-24
    python scripts/nightly_usage_ingest.py --dry-run

Cron (02:15 UTC daily), from the app folder:
    15 2 * * * cd /path/to/Pulmonology_RAG_App && python scripts/nightly_usage_ingest.py >> logs/nightly_usage_ingest.log 2>&1
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("nightly_usage_ingest")


def month_prefixes(day: date) -> list[str]:
    """Folders to scan: the day's month, plus the previous month for sessions
    that started there and carried on into this day (files stay in the month
    their session started; the last_modified filter skips idle ones)."""
    from utils.tenant_usage_upload import TENANT_USAGE_PREFIX

    months = [day.replace(day=1) - timedelta(days=1), day]
    return [f"{TENANT_USAGE_PREFIX}/{m:%Y}/{m.strftime('%b').upper()}/" for m in months]


def events_for_day(text: str, day: date):
    """Yield the JSON events in one file whose @timestamp is on `day` (UTC)."""
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
            ts = datetime.fromisoformat(record["@timestamp"])
        except (ValueError, KeyError, TypeError):
            logger.warning("Skipping unreadable line %d", line_no)
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if ts.astimezone(timezone.utc).date() == day:
            yield record


def run(day: date, dry_run: bool = False) -> dict[str, int]:
    from utils.tenant_usage_upload import _get_container_client
    from utils.observability import persist_service_usage_event
    from services.interaction_log_service import _record_llm_usage_events

    container = _get_container_client()
    day_start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
    stats = {"files": 0, "events": 0, "llm_events": 0, "errors": 0}

    for prefix in month_prefixes(day):
        for blob in container.list_blobs(name_starts_with=prefix):
            # A file not touched since the day began holds nothing for that day.
            if blob.last_modified and blob.last_modified < day_start:
                continue
            stats["files"] += 1
            try:
                text = container.download_blob(blob.name).readall().decode("utf-8")
            except Exception:
                logger.exception("Unable to read %s", blob.name)
                stats["errors"] += 1
                continue

            for record in events_for_day(text, day):
                stats["events"] += 1
                details = record.get("interaction_details")
                has_tokens = isinstance(details, dict) and (
                    details.get("tokens_input") or details.get("tokens_output")
                )
                if has_tokens:
                    stats["llm_events"] += 1
                if dry_run:
                    continue
                try:
                    # Both return False on a failed insert (they log the error).
                    if persist_service_usage_event(dict(record)) is False:
                        stats["errors"] += 1
                    if has_tokens and _record_llm_usage_events(dict(details)) is False:
                        stats["errors"] += 1
                except Exception:
                    logger.exception("Insert failed request_id=%s", record.get("request_id"))
                    stats["errors"] += 1
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--date", help="UTC day to load, YYYY-MM-DD (default: yesterday)")
    parser.add_argument("--dry-run", action="store_true", help="read and count only, no inserts")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    day = (date.fromisoformat(args.date) if args.date
           else datetime.now(timezone.utc).date() - timedelta(days=1))

    logger.info("Loading usage events for %s%s", day, " (dry run)" if args.dry_run else "")
    stats = run(day, args.dry_run)
    logger.info("Done %s: %s", day, stats)
    return 1 if stats["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
