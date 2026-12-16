"""Ihuza_ai API: match Rwandan suppliers (SMEs) with public buyers.

    uvicorn api.main:app --reload        then open http://127.0.0.1:8000/docs

Endpoints
    GET  /health              service and model status
    GET  /version             model version, weights and test metrics
    GET  /suppliers?q=        search suppliers by name
    GET  /buyers?q=           search buyers by name
    GET  /tenders/open?q=     search unseen 2026 goods tenders
    POST /match/tender        tender (ocid or free text) -> top-k suppliers with reasons
    POST /match/supplier      supplier -> top-k buyers with reasons
    POST /feedback            officer marks a suggestion helpful / not helpful
    GET  /feedback/summary    feedback counts and recent comments
    GET  /monitoring          request counts and latency per endpoint

Suggestions only: a procurement officer decides. Local demo service: a public deployment
also needs TLS, authentication and rate limits.
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ihuza import db

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("IHUZA_ARTIFACTS", ROOT / "artifacts"))
DISCLAIMER = "Suggestions only, based on public procurement history. A procurement officer decides."
SOURCE = "Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only ever load our own artifact: joblib/pickle files can run code when loaded.
    state["model"] = joblib.load(ARTIFACTS / "ihuza_model.joblib")
    state["metadata"] = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    state["db"] = Path(os.environ.get("IHUZA_DB", ARTIFACTS / "ihuza.db"))
    with db.connect(state["db"]) as con:
        con.executescript(db.SCHEMA)        # make sure feedback/log tables exist
    yield
    state.clear()


app = FastAPI(
    title="Ihuza_ai: supplier-buyer matching for Rwandan public procurement",
    description="Ranks and explains suitable suppliers for a tender and suitable public buyers "
                "for a supplier. " + DISCLAIMER,
    version="1.0.0",
    lifespan=lifespan,
)


def model_version() -> str | None:
    m = state.get("metadata")
    return m["model_version"] if m else None


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    if "db" in state and not path.startswith(("/docs", "/openapi", "/favicon", "/redoc")):
        try:
            with db.connect(state["db"]) as con:
                db.log_request(con, f"{request.method} {path}", response.status_code,
                               (time.perf_counter() - t0) * 1000, model_version())
        except Exception:   # logging must never break a request
            pass
    return response


# ---------------------------------------------------------------- schemas
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TenderQuery(Strict):
    ocid: str | None = Field(None, max_length=200, description="ID of an open 2026 tender")
    text: str | None = Field(None, min_length=3, max_length=20_000,
                             description="Free text: what the buyer needs")
    buyer_id: str | None = Field(None, max_length=200,
                                 description="Optional buyer, adds past-history with this buyer")
    k: int = Field(5, ge=1, le=20)
    mode: Literal["standard", "new_suppliers"] = "standard"
    woman_led_only: bool = False

    @model_validator(mode="after")
    def one_input(self):
        if (self.ocid is None) == (self.text is None):
            raise ValueError("give exactly one of 'ocid' or 'text'")
        return self


class SupplierSuggestion(BaseModel):
    rank: int
    supplier_id: str
    name: str
    score: float
    reason: str
    past_wins: int
    past_bids: int
    last_active: int
    woman_led: bool | None = None
    is_company: bool | None = None
    description: str | None = Field(
        None, description="Company description built from its procurement records")


class TenderMatch(BaseModel):
    query_id: str
    buyer_name: str | None
    mode: str
    suggestions: list[SupplierSuggestion]
    actual_winners: list[str] | None = Field(
        None, description="Open tenders already awarded: real winner names, for checking only")
    model_version: str
    disclaimer: str = DISCLAIMER


class SupplierQuery(Strict):
    supplier_id: str = Field(min_length=5, max_length=200)
    k: int = Field(5, ge=1, le=20)


class BuyerSuggestion(BaseModel):
    rank: int
    buyer_id: str
    name: str
    score: float
    similarity: float
    past_wins: int
    past_bids: int
    reason: str


class SupplierMatch(BaseModel):
    supplier_id: str
    name: str
    description: str | None = None
    suggestions: list[BuyerSuggestion]
    model_version: str
    disclaimer: str = DISCLAIMER


class Feedback(Strict):
    kind: Literal["tender", "supplier"]
    query_id: str = Field(min_length=1, max_length=200)
    suggested_id: str = Field(min_length=1, max_length=200)
    rank: int = Field(ge=1, le=20)
    vote: Literal[1, -1] = Field(description="1 = helpful, -1 = not helpful")
    comment: str | None = Field(None, max_length=280,
                                description="Optional. Do not include names, phones or emails.")


# ---------------------------------------------------------------- routes
@app.get("/health")
def health():
    db_ok = False
    try:
        with db.connect(state["db"]) as con:
            db_ok = con.execute("SELECT COUNT(*) FROM suppliers").fetchone()[0] > 0
    except Exception:
        pass
    return {"status": "ok" if ("model" in state and db_ok) else "degraded",
            "model_loaded": "model" in state, "database_ok": db_ok}


@app.get("/version")
def version():
    m = state["metadata"]
    res = m["test"]["results"]
    test = res[list(res)[-1]]["all"]          # the deployed model is the last row
    return {"model_version": m["model_version"], "built": m["built"], "weights": m["weights"],
            "trained_on": m["trained_on"], "test_2025": test, "data_source": SOURCE}


@app.get("/suppliers")
def suppliers(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=100)):
    with db.connect(state["db"]) as con:
        return db.search_suppliers(con, q, limit)


@app.get("/buyers")
def buyers(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=300)):
    with db.connect(state["db"]) as con:
        return db.search_buyers(con, q, limit)


@app.get("/tenders/open")
def open_tenders(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=100)):
    with db.connect(state["db"]) as con:
        return db.search_open_tenders(con, q, limit)


@app.post("/match/tender", response_model=TenderMatch)
def match_tender(body: TenderQuery):
    model = state["model"]
    buyer_id, buyer_name, winners = body.buyer_id, None, None
    with db.connect(state["db"]) as con:
        if body.ocid:
            t = db.get_open_tender(con, body.ocid)
            if t is None:
                raise HTTPException(404, f"open tender '{body.ocid}' not found")
            text, query_id = t["text"], body.ocid
            buyer_id, buyer_name = buyer_id or t["buyer_id"], t["buyer_name"]
            if t["winner_ids"]:
                winners = [(db.get_supplier(con, s) or {}).get("display_name", "new supplier")
                           for s in t["winner_ids"].split(",")]
        else:
            text = body.text
            query_id = "text:" + hashlib.sha1(text.encode()).hexdigest()[:12]
        if buyer_id and buyer_name is None:
            b = con.execute("SELECT buyer_name FROM buyers WHERE buyer_id = ?",
                            (buyer_id,)).fetchone()
            if b is None:
                raise HTTPException(404, f"buyer '{buyer_id}' not found")
            buyer_name = b[0]
    res = model.rank_suppliers(text, buyer_id, k=body.k, mode=body.mode,
                               woman_led_only=body.woman_led_only)
    if not res:
        raise HTTPException(422, "no supplier clearly matches; describe the goods needed "
                                 "with product words, e.g. 'maize flour and beans'")
    with db.connect(state["db"]) as con:
        desc = db.get_descriptions(con, [r["supplier_id"] for r in res])
    for r in res:
        r["description"] = desc.get(r["supplier_id"])
    return TenderMatch(query_id=query_id, buyer_name=buyer_name, mode=body.mode,
                       suggestions=[SupplierSuggestion(rank=i + 1, **r) for i, r in enumerate(res)],
                       actual_winners=winners, model_version=model_version())


@app.post("/match/supplier", response_model=SupplierMatch)
def match_supplier(body: SupplierQuery):
    model = state["model"]
    with db.connect(state["db"]) as con:
        s = db.get_supplier(con, body.supplier_id)
    if s is None:
        raise HTTPException(404, f"supplier '{body.supplier_id}' not found")
    res = model.rank_buyers(body.supplier_id, k=body.k)
    return SupplierMatch(supplier_id=body.supplier_id, name=s["display_name"],
                         description=s.get("description"),
                         suggestions=[BuyerSuggestion(rank=i + 1, **r) for i, r in enumerate(res)],
                         model_version=model_version())


@app.post("/feedback", status_code=201)
def feedback(body: Feedback):
    comment = (body.comment or "").strip() or None
    with db.connect(state["db"]) as con:
        fid = db.add_feedback(con, body.kind, body.query_id, body.suggested_id, body.rank,
                              body.vote, comment, model_version())
    return {"id": fid, "stored": True}


@app.get("/feedback/summary")
def feedback_summary():
    with db.connect(state["db"]) as con:
        return db.feedback_summary(con)


@app.get("/feedback/export")
def feedback_export():
    """Every feedback item, so it can be saved before a free host restarts."""
    with db.connect(state["db"]) as con:
        return db.export_feedback(con)


@app.get("/monitoring")
def monitoring():
    with db.connect(state["db"]) as con:
        return {"model_version": model_version(), "requests": db.request_stats(con)}
