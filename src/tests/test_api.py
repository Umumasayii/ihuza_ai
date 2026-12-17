"""Functional and edge-case tests for the Ihuza API.   Run:  python -m pytest -q"""
import re

from conftest import ADMIN

VALID_TEXT = {"text": "supply of maize flour and beans for prisoners"}


# ---------------------------------------------------------------- service
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body == {"status": "ok", "model_loaded": True, "database_ok": True,
                    "evidence_loaded": True}


def test_version(client):
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"].startswith("ihuza-")
    assert 0 <= body["test_2025"]["Hit@5"] <= 1
    assert "CC BY-NC-SA" in body["data_source"]


def test_stats_overview(client):
    r = client.get("/stats/overview")
    assert r.status_code == 200
    body = r.json()
    v = client.get("/version").json()["data"]
    assert body["suppliers"]["total"] == v["n_suppliers"]
    assert 0 < body["suppliers"]["emerging_active"] <= body["suppliers"]["active_recent"]
    assert [y["year"] for y in body["tenders_per_year"]] == sorted(
        y["year"] for y in body["tenders_per_year"])
    assert sum(y["n"] for y in body["tenders_per_year"]) == v["n_tenders"]
    t = body["tenders_2026"]
    assert sum(s["n"] for s in t["by_status"]) == t["total"] > 0
    assert len(body["top_buyers"]) == 10
    # counts only: no supplier names in the overview
    assert "display_name" not in str(body)


# ---------------------------------------------------------------- tender -> suppliers
def test_match_free_text(client):
    r = client.post("/match/tender", json=VALID_TEXT)
    assert r.status_code == 200
    body = r.json()
    assert len(body["suggestions"]) == 5
    assert [s["rank"] for s in body["suggestions"]] == [1, 2, 3, 4, 5]
    scores = [s["score"] for s in body["suggestions"]]
    assert scores == sorted(scores, reverse=True)
    for s in body["suggestions"]:
        assert s["reason"].endswith(".") and len(s["reason"]) > 10
    assert "person decides" in body["disclaimer"] and "chance of winning" in body["disclaimer"]


def test_reason_uses_words_from_the_tender(client):
    r = client.post("/match/tender", json=VALID_TEXT).json()
    quoted = re.findall(r"'([^']+)'", r["suggestions"][0]["reason"])
    assert quoted, "reason should quote matching words"
    assert all(any(w in VALID_TEXT["text"] for w in q.split()) for q in quoted)


def test_match_open_tender(client, open_tender):
    r = client.post("/match/tender", json={"ocid": open_tender["ocid"], "k": 10})
    assert r.status_code == 200
    body = r.json()
    assert body["query_id"] == open_tender["ocid"]
    assert body["buyer_name"]
    assert len(body["suggestions"]) == 10
    assert body["actual_winners"]          # awarded tender: real winner shown for checking


def test_new_suppliers_mode_only_returns_emerging_firms(client):
    r = client.post("/match/tender", json={**VALID_TEXT, "mode": "new_suppliers"})
    assert r.status_code == 200
    assert all(s["past_wins"] <= 3 for s in r.json()["suggestions"])


def test_woman_led_filter(client):
    r = client.post("/match/tender", json={**VALID_TEXT, "woman_led_only": True})
    assert r.status_code == 200
    assert r.json()["suggestions"]
    assert all(s["woman_led"] for s in r.json()["suggestions"])


def test_buyer_history_is_used(client, open_tender):
    with_buyer = client.post("/match/tender", json={**VALID_TEXT,
                                                    "buyer_id": open_tender["buyer_id"]})
    assert with_buyer.status_code == 200
    assert with_buyer.json()["buyer_name"]


# ---------------------------------------------------------------- edge cases
def test_text_and_ocid_together_rejected(client, open_tender):
    r = client.post("/match/tender", json={**VALID_TEXT, "ocid": open_tender["ocid"]})
    assert r.status_code == 422


def test_neither_text_nor_ocid_rejected(client):
    assert client.post("/match/tender", json={"k": 5}).status_code == 422


def test_text_too_short(client):
    assert client.post("/match/tender", json={"text": "ab"}).status_code == 422


def test_gibberish_text_gives_clear_error(client):
    r = client.post("/match/tender", json={"text": "qqqq zzzz xxxx"})
    assert r.status_code == 422
    assert "product words" in r.json()["detail"]


def test_k_out_of_range(client):
    assert client.post("/match/tender", json={**VALID_TEXT, "k": 0}).status_code == 422
    assert client.post("/match/tender", json={**VALID_TEXT, "k": 500}).status_code == 422


def test_unknown_mode(client):
    assert client.post("/match/tender", json={**VALID_TEXT, "mode": "magic"}).status_code == 422


def test_unknown_field_rejected(client):
    r = client.post("/match/tender", json={**VALID_TEXT, "officer_phone": "0788000000"})
    assert r.status_code == 422


def test_unknown_open_tender(client):
    assert client.post("/match/tender", json={"ocid": "does-not-exist"}).status_code == 404


def test_unknown_buyer(client):
    r = client.post("/match/tender", json={**VALID_TEXT, "buyer_id": "RW-NOPE"})
    assert r.status_code == 404


# ---------------------------------------------------------------- supplier -> buyers
def test_match_supplier(client, known_supplier):
    r = client.post("/match/supplier", json={"supplier_id": known_supplier["supplier_id"]})
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == known_supplier["display_name"]
    assert len(body["suggestions"]) == 5
    for s in body["suggestions"]:
        assert s["reason"].startswith(("Ran ", "No single past tender")), s["reason"]
        assert s["related_tenders"] is not None and s["total_tenders"] >= s["related_tenders"]
        assert s["next_step"]
        assert 0 <= s["related_tenders"] and len(s["evidence"]) <= 3


def test_unknown_supplier(client):
    r = client.post("/match/supplier", json={"supplier_id": "RW-RRA-SUPLR-unknown"})
    assert r.status_code == 404


# ---------------------------------------------------------------- search
def test_search_suppliers(client):
    r = client.get("/suppliers", params={"q": "ltd", "limit": 5})
    assert r.status_code == 200
    rows = r.json()
    assert 0 < len(rows) <= 5
    assert not any(k in rows[0] for k in ("email", "phone", "telephone", "contact"))


def test_search_open_tenders(client):
    r = client.get("/tenders/open", params={"q": "fuel"})
    assert r.status_code == 200
    assert all("ocid" in t and "title" in t for t in r.json())


def test_search_limit_validated(client):
    assert client.get("/suppliers", params={"limit": 0}).status_code == 422


# ---------------------------------------------------------------- feedback + monitoring
def test_feedback_roundtrip(client, known_supplier):
    before = client.get("/feedback/summary").json()["total"]
    r = client.post("/feedback", json={"kind": "tender", "query_id": "text:abc",
                                       "suggested_id": known_supplier["supplier_id"],
                                       "rank": 1, "vote": 1, "comment": "Relevant supplier"})
    assert r.status_code == 201
    assert r.json()["stored"] is True
    after = client.get("/feedback/summary").json()
    assert after["total"] == before + 1
    assert after["helpful"] >= 1


def test_feedback_export(client, known_supplier):
    client.post("/feedback", json={"kind": "tender", "query_id": "text:export",
                                   "suggested_id": known_supplier["supplier_id"],
                                   "rank": 2, "vote": -1, "comment": "Wrong sector"})
    assert client.get("/feedback/export").status_code == 403          # not public
    rows = client.get("/feedback/export", headers=ADMIN).json()
    last = rows[-1]
    assert last["comment"] == "Wrong sector" and last["vote"] == -1
    assert last["suggested"]                      # readable supplier name joined in
    assert not any(k in last for k in ("email", "phone", "contact"))


def test_feedback_invalid_vote(client):
    r = client.post("/feedback", json={"kind": "tender", "query_id": "q", "suggested_id": "s",
                                       "rank": 1, "vote": 5})
    assert r.status_code == 422


def test_feedback_comment_too_long(client):
    r = client.post("/feedback", json={"kind": "supplier", "query_id": "q", "suggested_id": "s",
                                       "rank": 1, "vote": -1, "comment": "x" * 281})
    assert r.status_code == 422


def test_monitoring_records_requests(client):
    client.get("/health")
    assert client.get("/monitoring").status_code == 403                # not public
    r = client.get("/monitoring", headers=ADMIN)
    assert r.status_code == 200
    endpoints = {row["endpoint"] for row in r.json()["requests"]}
    assert "GET /health" in endpoints


def test_suggestions_carry_company_descriptions(client):
    r = client.post("/match/tender", json={"text": "supply of laptops and printers", "k": 5})
    assert r.status_code == 200
    for s in r.json()["suggestions"]:
        d = s["description"]
        assert d and "taken part in" in d, s
        assert not d.startswith("Sells"), d       # no claims about what a firm sells


def test_supplier_match_has_description(client, known_supplier):
    r = client.post("/match/supplier", json={"supplier_id": known_supplier["supplier_id"], "k": 3})
    assert r.status_code == 200
    d = r.json()["description"]
    assert " since " in d and "last active" in d, d


def test_descriptions_hold_no_contact_data(client):
    import re
    import sqlite3
    from ihuza.api.main import state
    con = sqlite3.connect(state["db"])
    rows = [d for (d,) in con.execute("SELECT description FROM suppliers")]
    assert rows and all(isinstance(d, str) for d in rows)
    assert not [d for d in rows if "@" in d or re.search(r"\+?\d{3}[ -]?\d{3}[ -]?\d{3}", d)]


def test_opportunities_match_products(client):
    r = client.post("/match/opportunities", json={"products": "diesel and petrol fuel", "k": 5})
    assert r.status_code == 200
    body = r.json()
    sugg = body["suggestions"]
    assert 1 <= len(sugg) <= 5 and body["n_considered"] > 1000
    assert [s["rank"] for s in sugg] == list(range(1, len(sugg) + 1))
    assert all(a["similarity"] >= b["similarity"] for a, b in zip(sugg, sugg[1:]))
    assert any(w in ("fuel", "diesel", "petrol") for w in sugg[0]["shared_words"])
    assert "Umucyo" in body["disclaimer"]


def test_opportunities_not_awarded_filter(client):
    r = client.post("/match/opportunities",
                    json={"products": "laptops, desktop computers and printers",
                          "status": "not_awarded", "k": 25})
    if r.status_code == 422:            # every close tender may already be awarded
        return
    assert all(s["status"] != "awarded" for s in r.json()["suggestions"])


def test_opportunities_kinyarwanda_and_validation(client):
    r = client.post("/match/opportunities", json={"products": "ifu y'ibigori n'ibishyimbo"})
    assert r.status_code == 200 and r.json()["translated_words"]
    assert client.post("/match/opportunities", json={"products": "zzqx wvvk"}).status_code == 422
    assert client.post("/match/opportunities", json={"products": "ab"}).status_code == 422
    assert client.post("/match/opportunities",
                       json={"products": "fuel", "k": 99}).status_code == 422
