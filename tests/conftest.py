import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="session")
def client(tmp_path_factory, monkeypatch_session):
    """One API instance for the whole test run (the model takes a few seconds to load),
    using a throw-away copy of the database so test feedback never mixes with real feedback."""
    for f in ("ihuza_model.joblib", "metadata.json", "ihuza.db"):
        if not (ARTIFACTS / f).exists():
            pytest.skip(f"artifacts/{f} missing: run scripts/train_model.py and scripts/build_db.py")
    tmp_db = tmp_path_factory.mktemp("db") / "ihuza_test.db"
    shutil.copy(ARTIFACTS / "ihuza.db", tmp_db)
    monkeypatch_session.setenv("IHUZA_DB", str(tmp_db))
    from api.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def monkeypatch_session():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="session")
def open_tender(client):
    """An already-awarded 2026 tender from the database."""
    import sqlite3
    from api.main import state
    con = sqlite3.connect(state["db"])
    ocid, buyer_id = con.execute(
        "SELECT ocid, buyer_id FROM open_tenders WHERE winner_ids != '' "
        "AND LENGTH(text) > 100 LIMIT 1").fetchone()
    con.close()
    return {"ocid": ocid, "buyer_id": buyer_id}


@pytest.fixture(scope="session")
def known_supplier(client):
    return client.get("/suppliers", params={"limit": 1}).json()[0]
