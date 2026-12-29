"""Office Admin Tenant screen: list shows mapped tenants; Insert maps the creator."""
from __future__ import annotations

from contextlib import contextmanager

from flask import Flask

from routes import disciplines


class _RecordingCursor:
    def __init__(self, fetchone_rows=None, fetchall_rows=None):
        self._fetchone_rows = list(fetchone_rows or [])
        self._fetchall_rows = list(fetchall_rows or [])
        self.calls: list[tuple[str, tuple]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        self.calls.append((" ".join(str(query).split()), tuple(params or ())))

    def fetchone(self):
        return self._fetchone_rows.pop(0) if self._fetchone_rows else None

    def fetchall(self):
        return list(self._fetchall_rows)


class _Conn:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor


def _client(monkeypatch, cursor, identity):
    @contextmanager
    def fake_conn():
        yield _Conn(cursor)

    monkeypatch.setattr(disciplines, "_ehr_conn", fake_conn)
    app = Flask(__name__)
    app.register_blueprint(disciplines.disciplines_bp)
    app.config.update(TESTING=True, SECRET_KEY="test-only-session-key")
    client = app.test_client()
    if identity is not None:
        with client.session_transaction() as sess:
            sess["pces_identity"] = identity
    return client


def test_tenant_list_includes_tenants_mapped_to_admin(monkeypatch):
    cursor = _RecordingCursor(fetchall_rows=[
        ("t-1", "AIIMS_KOLKATA", "AIIMS Kolkata", "ACTIVE", None, None, "x", None, 1),
        ("t-2", "AIIMS_KGP", "AIIMS Kolkata at Kharagpur", "ACTIVE", None, None, "x", None, 1),
    ])
    client = _client(monkeypatch, cursor, {"tenant_id": "t-1", "party_id": "admin-1"})

    response = client.get("/api/tenants?name=AIIMS")

    assert response.status_code == 200
    assert [t["tenant_name"] for t in response.get_json()] == [
        "AIIMS Kolkata", "AIIMS Kolkata at Kharagpur",
    ]
    sql, params = cursor.calls[0]
    assert "p_party_tenant" in sql
    assert params == ("t-1", "admin-1", "%AIIMS%")


def test_create_tenant_maps_creating_admin(monkeypatch):
    # fetchone: duplicate-code check -> None, INSERT ... RETURNING -> new id
    cursor = _RecordingCursor(fetchone_rows=[None, ("new-tenant",)])
    client = _client(monkeypatch, cursor, {"tenant_id": "t-1", "party_id": "admin-1"})

    response = client.post("/api/tenants", json={
        "tenant_name": "AIIMS Kolkata at Kharagpur", "tenant_code": "AIIMS_KGP",
    })

    assert response.status_code == 201
    mapping = [c for c in cursor.calls if "INSERT INTO ehr_ccm_schema.p_party_tenant" in c[0]]
    assert len(mapping) == 1
    _, params = mapping[0]
    assert params[1] == "admin-1"


def test_create_tenant_requires_login(monkeypatch):
    cursor = _RecordingCursor()
    client = _client(monkeypatch, cursor, None)

    response = client.post("/api/tenants", json={"tenant_name": "X", "tenant_code": "X"})

    assert response.status_code == 401
    assert cursor.calls == []
