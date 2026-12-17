"""Demo-readiness scenarios: cold start, evidence, privacy, multilingual input, admin access.
Run:  python -m pytest -q src/tests/test_scenarios.py      (uses a temporary copy of the database)
"""
import re
import sqlite3

import pytest
from conftest import ADMIN

FOOD = "Supply of maize flour, beans and cooking oil"


def biz(client, products, **kw):
    return client.post("/match/business", json={"products": products, **kw})


# ---------------------------------------------------------------- 1-7 product scenarios
@pytest.mark.parametrize("text, expect", [
    (FOOD, r"maize|flour|beans|food"),
    ("Supply of laptops, desktop computers and printers", r"laptop|computer|printer|ict|it equipment"),
    ("Medical consumables, gloves, syringes and reagents", r"medic|glove|syring|reagent|drug|labor"),
    ("Supply of fuel diesel and petrol for vehicles", r"fuel|diesel|petrol"),
    ("Cement, iron sheets and construction materials", r"cement|iron|sheet|construct|material"),
    ("Fertilizer, improved seeds and agricultural inputs", r"fertili|seed|agric"),
    ("Production of 10,000 seedlings of Eucalyptus maidenii", r"seedling|tree|eucalyptus|agroforest"),
])
def test_supplier_suggestions_are_on_topic(client, text, expect):
    r = client.post("/match/tender", json={"text": text, "k": 5})
    assert r.status_code == 200, r.text
    sug = r.json()["suggestions"]
    assert sug
    # each suggestion shows real related past tenders or says plainly there are none
    for s in sug:
        assert s["related_tenders"] is not None
        if s["related_tenders"]:
            assert s["evidence"] and re.search(expect, " ".join(e["title"].lower()
                                                               for e in s["evidence"])), s
            assert s["related_wins"] <= s["related_tenders"]
        assert "%" not in s["reason"]                   # no uncalibrated percentages


@pytest.mark.parametrize("text, expect", [
    (FOOD, r"maize|flour|beans|cooking|food"),
    ("We sell laptops and printers", r"laptop|printer|computer"),
    ("Production of tree seedlings", r"seedling|tree"),
])
def test_business_description_returns_evidenced_buyers(client, text, expect):
    r = biz(client, text)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 1 <= len(body["suggestions"]) <= 5
    for s in body["suggestions"]:
        assert s["related_tenders"] >= 1                  # no buyer without evidence
        assert s["last_related"]["year"] >= 2018
        assert s["evidence"] and re.search(expect, " ".join(e["title"].lower()
                                                           for e in s["evidence"]))
        assert s["next_step"] and "umucyo" in s["next_step"].lower()
        assert s["past_wins"] is None                     # cold start: no history claimed


# ---------------------------------------------------------------- 8 Kinyarwanda / French
def test_kinyarwanda_request_matches_food_buyers(client):
    r = biz(client, "Ifu y'ibigori, ibishyimbo n'amavuta yo guteka")
    assert r.status_code == 200, r.text
    body = r.json()
    assert {"ibigori", "ibishyimbo", "amavuta"} <= set(body["translated_words"])
    titles = " ".join(e["title"].lower() for s in body["suggestions"] for e in s["evidence"])
    assert re.search(r"maize|flour|beans|food", titles)


def test_french_request_for_suppliers(client):
    r = client.post("/match/tender", json={"text": "Fourniture d'ordinateurs portables et "
                                                   "imprimantes"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "imprimantes" in body["translated_words"]
    assert any(re.search(r"computer|laptop|printer", " ".join(e["title"].lower()
                                                               for e in s["evidence"]))
               for s in body["suggestions"])


def test_lexicon_expand_keeps_original_words():
    from ihuza.lexicon import expand
    text, found = expand("Ifu y'ibigori")
    assert text.startswith("Ifu y'ibigori") and "maize" in text and "flour" in text
    assert found == ["ifu", "ibigori"]
    assert expand("supply of laptops") == ("supply of laptops", [])


# ---------------------------------------------------------------- 9-10 empty / meaningless
@pytest.mark.parametrize("payload", [{"products": ""}, {"products": "  "}, {}])
def test_business_empty_input_rejected(client, payload):
    assert client.post("/match/business", json=payload).status_code == 422


@pytest.mark.parametrize("text", ["asdkjh qwe zzz", "hello how are you"])
def test_business_meaningless_input_gives_clear_message(client, text):
    r = biz(client, text)
    assert r.status_code == 422
    assert "name the products" in r.json()["detail"]


# ---------------------------------------------------------------- 11 unused fields stated
def test_business_location_and_capacity_not_used_for_ranking(client):
    a = biz(client, FOOD).json()
    b = biz(client, FOOD, business_name="Test Co", district="Musanze", capacity="10 tonnes").json()
    assert [s["buyer_id"] for s in a["suggestions"]] == [s["buyer_id"] for s in b["suggestions"]]
    assert set(b["not_used"]) == {"business_name", "district", "capacity"}


def test_business_k_limits_and_validation(client):
    r = biz(client, FOOD, k=2)
    assert r.status_code == 200 and len(r.json()["suggestions"]) <= 2
    assert biz(client, FOOD, k=11).status_code == 422
    assert biz(client, FOOD, unknown="x").status_code == 422


# ---------------------------------------------------------------- 12 privacy
def test_individuals_are_not_searchable_or_named(client):
    from ihuza.api.main import state
    con = sqlite3.connect(state["db"])
    n_ind = con.execute("SELECT COUNT(*) FROM suppliers WHERE is_company = 0").fetchone()[0]
    names = {r[0] for r in con.execute("SELECT display_name FROM suppliers WHERE is_company = 0")}
    con.close()
    assert n_ind > 0 and names == {"Individual supplier (name withheld)"}
    rows = client.get("/suppliers", params={"q": "", "limit": 100}).json()
    assert all(r["is_company"] for r in rows)


def test_feedback_comments_and_monitoring_are_admin_only(client):
    client.post("/feedback", json={"kind": "business", "query_id": "biz:x", "suggested_id": "b",
                                   "rank": 1, "vote": 1, "comment": "private note"})
    public = client.get("/feedback/summary").json()
    assert public["recent_comments"] == []
    admin = client.get("/feedback/summary", headers=ADMIN).json()
    assert any(c["comment"] == "private note" for c in admin["recent_comments"])
    assert client.get("/feedback/export", headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert client.get("/monitoring", headers={"X-Admin-Token": "wrong"}).status_code == 403


def test_feedback_is_not_written_to_the_shipped_database(client):
    from ihuza.api.main import state
    assert state["fdb"] != state["db"]
    con = sqlite3.connect(state["db"])
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert "feedback" not in tables and "request_log" not in tables


def test_no_contact_fields_anywhere(client):
    r = biz(client, FOOD).json()
    blob = str(r).lower()
    assert "@" not in blob and "phone" not in blob and "email" not in blob


# ---------------------------------------------------------------- 13 tender status wording
def test_2026_tenders_carry_a_published_status(client):
    rows = client.get("/tenders/2026", params={"q": "", "limit": 50}).json()
    assert rows
    allowed = {"awarded", "open", "cancelled", "deadline passed, no award published",
               "no award published"}
    assert all(t["status"] in allowed for t in rows)
    assert all((t["status"] == "awarded") == t["awarded"] for t in rows)
    assert client.get("/tenders/open", params={"q": "fuel"}).status_code == 200   # old path


def test_status_rule():
    from ihuza.db import tender_status
    assert tender_status({"winner_ids": "x"}) == "awarded"
    assert tender_status({"tender_status": "active", "end_date": "2099-01-01"}) == "open"
    assert tender_status({"tender_status": "active", "end_date": "2020-01-01"}).startswith(
        "deadline passed")
    assert tender_status({"tender_status": "cancelled"}) == "cancelled"


# ---------------------------------------------------------------- 14 multiple winners
def test_tender_with_several_winners_lists_them(client):
    from ihuza.api.main import state
    con = sqlite3.connect(state["db"])
    row = con.execute("SELECT ocid, winner_ids FROM open_tenders WHERE winner_ids LIKE '%,%' "
                      "LIMIT 1").fetchone()
    con.close()
    if row is None:
        pytest.skip("no multi-winner 2026 tender in this database")
    body = client.post("/match/tender", json={"ocid": row[0], "k": 10}).json()
    assert len(body["actual_winners"]) == len(row[1].split(","))


# ---------------------------------------------------------------- 15 metrics single source
def test_version_is_the_single_metrics_source(client):
    import json
    from pathlib import Path
    v = client.get("/version").json()
    meta = json.loads((Path(__file__).resolve().parents[1] / "artifacts" /
                       "metadata.json").read_text(encoding="utf-8"))
    last = list(meta["test"]["results"])[-1]
    assert v["test_2025"] == meta["test"]["results"][last]["all"]
    assert v["data"]["n_suppliers"] == meta["n_suppliers"]
    assert "median_ms" in v["latency"]


# ---------------------------------------------------------------- 16 rate limit
def test_rate_limit(client, monkeypatch):
    from ihuza.api import main
    main._hits.clear()
    monkeypatch.setenv("IHUZA_RATE_LIMIT", "3")
    codes = [client.get("/health").status_code for _ in range(5)]
    main._hits.clear()
    assert codes[:3] == [200, 200, 200] and codes[-1] == 429


# ---------------------------------------------------------------- 17 descriptions honest
def test_descriptions_do_not_claim_what_firms_sell(client):
    from ihuza.api.main import state
    con = sqlite3.connect(state["db"])
    rows = [d for (d,) in con.execute("SELECT description FROM suppliers")]
    con.close()
    assert not [d for d in rows if d.lower().startswith("sells")]
    assert all("taken part in" in d for d in rows)
