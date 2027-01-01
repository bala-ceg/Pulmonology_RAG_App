"""Tests for scripts/nightly_usage_ingest.py (Azure and DB replaced by fakes)."""
import json
import sys
import types
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import nightly_usage_ingest as ingest  # noqa: E402


def _line(ts, **extra):
    return json.dumps({"@timestamp": ts, "request_id": extra.pop("rid", "r"), **extra})


class _Blob:
    def __init__(self, name, modified):
        self.name, self.last_modified = name, modified


class _Download:
    def __init__(self, text):
        self._text = text

    def readall(self):
        return self._text.encode("utf-8")


class _Container:
    def __init__(self, files):
        self.files = files  # name -> (last_modified, text)
        self.prefixes = []

    def list_blobs(self, name_starts_with):
        self.prefixes.append(name_starts_with)
        return [_Blob(n, m) for n, (m, _) in self.files.items() if n.startswith(name_starts_with)]

    def download_blob(self, name):
        return _Download(self.files[name][1])


def _install_fakes(monkeypatch, container, service_calls, llm_calls):
    upload = types.ModuleType("utils.tenant_usage_upload")
    upload.TENANT_USAGE_PREFIX = "pces/documents/tenant-usage"
    upload._get_container_client = lambda: container
    obs = types.ModuleType("utils.observability")
    obs.persist_service_usage_event = service_calls.append
    ils = types.ModuleType("services.interaction_log_service")
    ils._record_llm_usage_events = llm_calls.append
    monkeypatch.setitem(sys.modules, "utils.tenant_usage_upload", upload)
    monkeypatch.setitem(sys.modules, "utils.observability", obs)
    monkeypatch.setitem(sys.modules, "services.interaction_log_service", ils)


def test_month_prefixes_always_include_previous_month(monkeypatch):
    _install_fakes(monkeypatch, None, [], [])
    assert ingest.month_prefixes(date(2026, 12, 24)) == [
        "pces/documents/tenant-usage/2026/NOV/",
        "pces/documents/tenant-usage/2026/DEC/",
    ]
    assert ingest.month_prefixes(date(2027, 1, 1)) == [
        "pces/documents/tenant-usage/2026/DEC/",
        "pces/documents/tenant-usage/2027/JAN/",
    ]


def test_events_for_day_keeps_only_that_utc_day_and_skips_bad_lines():
    text = "\n".join([
        _line("2026-12-23T23:59:59+00:00", rid="before"),
        _line("2026-12-24T00:00:00+00:00", rid="in1"),
        "not json",
        _line("2026-12-24T05:00:00+05:30", rid="in2"),  # 23:30 UTC on the 23rd
        _line("2026-12-24T23:59:59", rid="in3"),  # naive -> UTC
        _line("2026-12-25T00:00:00+00:00", rid="after"),
    ])
    rids = [r["request_id"] for r in ingest.events_for_day(text, date(2026, 12, 24))]
    assert rids == ["in1", "in3"]


def test_run_inserts_service_and_llm_rows_and_skips_old_files(monkeypatch):
    day = date(2026, 12, 24)
    recent = datetime(2026, 12, 24, 10, tzinfo=timezone.utc)
    old = datetime(2026, 12, 20, tzinfo=timezone.utc)
    container = _Container({
        "pces/documents/tenant-usage/2026/DEC/a.txt": (recent, "\n".join([
            _line("2026-12-24T09:00:00+00:00", rid="svc"),
            _line("2026-12-24T09:05:00+00:00", rid="llm",
                  interaction_details={"tokens_input": 10, "tokens_output": 0}),
            _line("2026-12-25T01:00:00+00:00", rid="next-day"),
        ])),
        "pces/documents/tenant-usage/2026/DEC/old.txt": (old, _line("2026-12-24T09:00:00+00:00", rid="x")),
    })
    service, llm = [], []
    _install_fakes(monkeypatch, container, service, llm)

    stats = ingest.run(day)

    assert [r["request_id"] for r in service] == ["svc", "llm"]
    assert llm == [{"tokens_input": 10, "tokens_output": 0}]
    assert stats == {"files": 1, "events": 2, "llm_events": 1, "errors": 0}


def test_dry_run_inserts_nothing(monkeypatch):
    recent = datetime(2026, 12, 24, 10, tzinfo=timezone.utc)
    container = _Container({
        "pces/documents/tenant-usage/2026/DEC/a.txt": (recent, _line("2026-12-24T09:00:00+00:00")),
    })
    service, llm = [], []
    _install_fakes(monkeypatch, container, service, llm)

    stats = ingest.run(date(2026, 12, 24), dry_run=True)

    assert service == [] and llm == []
    assert stats["events"] == 1


def test_failed_inserts_are_counted_as_errors(monkeypatch):
    recent = datetime(2026, 12, 24, 10, tzinfo=timezone.utc)
    container = _Container({
        "pces/documents/tenant-usage/2026/DEC/a.txt": (recent, _line(
            "2026-12-24T09:00:00+00:00", interaction_details={"tokens_input": 5})),
    })
    _install_fakes(monkeypatch, container, [], [])
    sys.modules["utils.observability"].persist_service_usage_event = lambda r: False
    sys.modules["services.interaction_log_service"]._record_llm_usage_events = lambda d: False

    stats = ingest.run(date(2026, 12, 24))

    assert stats["errors"] == 2
