"""Tests for the v3 scorer (v2 blended with a logistic regression, ihuza/blend.py) and its
rollback to v2. Skipped when src/artifacts/blend.joblib has not been built."""
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from ihuza.blend import FEATS, LAM, Blend, _scale01

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
needs_blend = pytest.mark.skipif(not (ARTIFACTS / "blend.joblib").exists(),
                                 reason="src/artifacts/blend.joblib missing: run "
                                        "python -m ihuza.pipeline.train_blend")


@pytest.fixture(scope="module")
def model(client):
    from ihuza.api.main import state
    return state["model"]


@pytest.fixture(scope="module")
def v2_model():
    m = joblib.load(ARTIFACTS / "ihuza_model.joblib")
    m.blend = None
    return m


def test_scale01_hides_filtered_suppliers():
    M = np.array([[2.0, 4.0, 8.0]])
    keep = np.array([[True, True, False]])
    out = _scale01(M, keep)
    assert out.tolist() == [[0.5, 1.0, 0.0]]


@needs_blend
def test_api_serves_v3(client, model):
    assert isinstance(model.blend, Blend)
    v = client.get("/version").json()
    assert v["model_version"] == "ihuza-v3"
    meta = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    assert v["test_2025"] == meta["test"]["results"][meta["deployed_row"]]["all"]


@needs_blend
def test_blend_matches_metadata(model):
    meta = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))["blend"]
    assert model.blend.lam == LAM == meta["lr_share"]
    assert meta["features"] == FEATS
    p = model.prof
    assert model.blend.bm25_suppliers.shape[0] == len(p.supplier_ids)
    assert model.blend.bm25_tenders.shape[0] == len(p.tender_ids)
    assert model.blend.bm25_suppliers.shape[1] == len(p.vectorizer.vocabulary_)


@needs_blend
def test_v3_beat_v2_on_the_test_years():
    """The figures v3 was deployed on: better than v2 on 2025 and 2026 (intervals above 0),
    wrong-trade rate on short requests within 1 point of v2."""
    b = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))["blend"]
    assert b["test_2025"]["full"]["v3_minus_v2"]["Hit@5"][1] > 0
    assert b["test_2025"]["short"]["v3_minus_v2"]["Hit@5"][1] > 0
    assert b["check_2026"]["v3_minus_v2"]["MRR"][1] > 0
    s = b["test_2025"]["short"]
    assert s["v3"]["all"]["off_category@5"] <= s["v2"]["all"]["off_category@5"] + 0.01


@needs_blend
@pytest.mark.parametrize("text", ["laptops and printers", "maize flour and beans",
                                  "diesel fuel for vehicles", "office furniture"])
def test_v3_and_v2_agree_on_obvious_requests(model, v2_model, text):
    """The blend re-orders v2's suggestions; for clear requests most firms stay the same."""
    a = {r["supplier_id"] for r in model.rank_suppliers(text, k=5, expand=True)}
    b = {r["supplier_id"] for r in v2_model.rank_suppliers(text, k=5, expand=True)}
    assert len(a) == 5 and len(a & b) >= 3, (a, b)


@needs_blend
def test_v3_scores_are_ordered_and_bounded(model):
    res = model.rank_suppliers("supply of medical gloves and syringes", k=5, expand=True)
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)
    assert all(-1 <= s <= 1 for s in scores)


@needs_blend
def test_emerging_view_still_uses_v2(model, v2_model):
    text = "school uniforms and shoes"
    a = [r["supplier_id"] for r in model.rank_suppliers(text, k=5, mode="new_suppliers")]
    b = [r["supplier_id"] for r in v2_model.rank_suppliers(text, k=5, mode="new_suppliers")]
    assert a == b


def test_rollback_to_v2(monkeypatch, tmp_path):
    """IHUZA_SCORER=v2 serves v2 alone, with v2's version and figures."""
    import shutil

    from fastapi.testclient import TestClient
    shutil.copy(ARTIFACTS / "ihuza.db", tmp_path / "db.db")
    monkeypatch.setenv("IHUZA_DB", str(tmp_path / "db.db"))
    monkeypatch.setenv("IHUZA_FEEDBACK_DB", str(tmp_path / "fb.db"))
    monkeypatch.setenv("IHUZA_SCORER", "v2")
    from ihuza.api.main import app, state
    saved = dict(state)
    try:
        with TestClient(app) as c:
            assert state["model"].blend is None
            v = c.get("/version").json()
            meta = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
            expected = meta.get("rollback", meta)
            assert v["model_version"] == expected["model_version"]
            row = expected.get("deployed_row", list(meta["test"]["results"])[-1])
            assert v["test_2025"] == meta["test"]["results"][row]["all"]
            r = c.post("/match/tender", json={"text": "laptops and printers"})
            assert r.status_code == 200
    finally:
        state.clear()
        state.update(saved)
