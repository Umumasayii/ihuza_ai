"""Ihuza AI API: match Rwandan suppliers (SMEs) with public buyers.

    uvicorn ihuza.api.main:app --reload        then open http://127.0.0.1:8000/docs

Endpoints
    GET  /health              service and model status
    GET  /version             model version, data counts and test metrics (from metadata.json)
    GET  /stats/overview      market overview: tenders per year, top buyers, supplier and
                              2026 tender counts (counts only)
    GET  /suppliers?q=        search registered suppliers by name (individuals not listed)
    GET  /buyers?q=           search buyers by name
    GET  /tenders/2026?q=     search unseen 2026 goods tenders, with published status
                              (/tenders/open is the same, kept for older clients)
    POST /match/tender        tender (ocid or free text) -> top-k suppliers with evidence
    POST /match/supplier      registered supplier -> top-k public buyers with evidence
    POST /match/business      business description (no history needed) -> public buyers
    POST /match/opportunities products a business supplies -> closest 2026 goods tenders
    POST /feedback            user marks a suggestion helpful / not helpful
    GET  /feedback/summary    feedback counts (comments only with the admin token)
    GET  /feedback/export     all feedback                       [admin token]
    GET  /monitoring          request counts and latency          [admin token]

Admin endpoints need the header X-Admin-Token equal to the IHUZA_ADMIN_TOKEN environment
variable; with no token configured they are closed. IHUZA_RATE_LIMIT (requests per minute
per client, default 0 = off) limits request rates. A public deployment also needs TLS.

Scores are ranking scores, not probabilities. Suggestions only: a person decides.
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ihuza import db
from ihuza import evidence as ev_mod

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = Path(os.environ.get("IHUZA_ARTIFACTS", ROOT / "src" / "artifacts"))
DISCLAIMER = ("Suggestions only, based on public procurement records. They do not show "
              "eligibility, stock, capacity or a chance of winning. A person decides.")
SOURCE = "Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0"
NEXT_STEP = ("Check this buyer's procurement plan and published tenders on the national "
             "e-procurement system (Umucyo, umucyo.gov.rw), and register there as a supplier "
             "if you have not.")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only ever load our own artifacts: joblib/pickle files can run code when loaded.
    state["model"] = joblib.load(ARTIFACTS / "ihuza_model.joblib")
    evp = ARTIFACTS / "evidence.joblib"
    state["evidence"] = joblib.load(evp) if evp.exists() else None
    meta = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    # v3 scorer: blend.joblib on top of the v2 model. IHUZA_SCORER=v2 (or no blend file)
    # serves v2 alone, with v2's version and figures (metadata "rollback").
    blp = ARTIFACTS / "blend.joblib"
    use_blend = blp.exists() and os.environ.get("IHUZA_SCORER", "v3").lower() != "v2"
    state["model"].blend = joblib.load(blp) if use_blend else None
    if not use_blend and "rollback" in meta:
        meta = {**meta, **meta["rollback"]}
    state["metadata"] = meta
    state["db"] = Path(os.environ.get("IHUZA_DB", ARTIFACTS / "ihuza.db"))
    state["fdb"] = Path(os.environ.get("IHUZA_FEEDBACK_DB", db.FEEDBACK_DB_PATH))
    with db.connect(state["fdb"]) as con:
        con.executescript(db.SCHEMA)        # feedback / request-log tables (runtime file)
    yield
    state.clear()


app = FastAPI(
    title="Ihuza AI: supplier-buyer matching for Rwandan public procurement",
    description="Ranks and explains public buyers for a business and suppliers for a tender, "
                "from Rwanda's open procurement records. " + DISCLAIMER,
    version="1.1.0",
    lifespan=lifespan,
)


def model_version() -> str | None:
    m = state.get("metadata")
    return m["model_version"] if m else None


# ---------------------------------------------------------------- access control
def is_admin(token: str | None) -> bool:
    expected = os.environ.get("IHUZA_ADMIN_TOKEN", "")
    return bool(expected and token and hmac.compare_digest(expected, token))


def require_admin(x_admin_token: str | None = Header(None)):
    if not is_admin(x_admin_token):
        raise HTTPException(403, "administrator access only")


_hits: dict = defaultdict(deque)


@app.middleware("http")
async def limit_and_log(request: Request, call_next):
    limit = int(os.environ.get("IHUZA_RATE_LIMIT", "0") or 0)
    if limit > 0:
        key, now = (request.client.host if request.client else "?"), time.monotonic()
        q = _hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            return JSONResponse({"detail": "too many requests; please wait a minute"}, 429)
        q.append(now)
    t0 = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    if "fdb" in state and not path.startswith(("/docs", "/openapi", "/favicon", "/redoc")):
        try:
            with db.connect(state["fdb"]) as con:
                db.log_request(con, f"{request.method} {path}", response.status_code,
                               (time.perf_counter() - t0) * 1000, model_version())
        except Exception:   # logging must never break a request
            pass
    return response


# ---------------------------------------------------------------- schemas
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TenderQuery(Strict):
    ocid: str | None = Field(None, max_length=200, description="ID of a 2026 tender")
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


class PastTender(BaseModel):
    tender_id: str
    title: str
    year: int
    date: str | None = None
    buyer: str | None = None
    outcome: str | None = Field(None, description="'won' or 'took part' (supplier evidence)")


class SupplierSuggestion(BaseModel):
    rank: int
    supplier_id: str
    name: str
    score: float = Field(description="Ranking score: orders suggestions, not a probability")
    reason: str
    past_wins: int
    past_bids: int
    last_active: int
    related_tenders: int | None = Field(
        None, description="Past tenders it took part in with wording close to the request")
    related_wins: int | None = None
    last_related_year: int | None = None
    evidence: list[PastTender] = []
    woman_led: bool | None = None
    is_company: bool | None = None
    description: str | None = Field(
        None, description="Company profile built from its procurement records")


class TenderMatch(BaseModel):
    query_id: str
    buyer_name: str | None
    mode: str
    suggestions: list[SupplierSuggestion]
    actual_winners: list[str] | None = Field(
        None, description="2026 tenders already awarded: real winner names, for checking only")
    translated_words: list[str] = []
    model_version: str
    disclaimer: str = DISCLAIMER


class SupplierQuery(Strict):
    supplier_id: str = Field(min_length=5, max_length=200)
    k: int = Field(5, ge=1, le=20)


class LastTender(BaseModel):
    year: int
    date: str | None = None
    title: str


class BuyerSuggestion(BaseModel):
    rank: int
    buyer_id: str
    name: str
    score: float = Field(description="Ranking score: orders suggestions, not a probability")
    similarity: float
    past_wins: int | None = None
    past_bids: int | None = None
    reason: str
    related_tenders: int | None = Field(
        None, description="Its past goods tenders with wording close to the request")
    total_tenders: int | None = None
    last_related: LastTender | None = None
    evidence: list[PastTender] = []
    products: list[str] = []
    next_step: str = NEXT_STEP


class SupplierMatch(BaseModel):
    supplier_id: str
    name: str
    description: str | None = None
    suggestions: list[BuyerSuggestion]
    model_version: str
    disclaimer: str = DISCLAIMER


class BusinessQuery(Strict):
    products: str = Field(min_length=3, max_length=2_000,
                          description="What the business supplies, e.g. 'maize flour, beans'")
    description: str | None = Field(None, max_length=4_000)
    category: str | None = Field(None, max_length=200, description="Optional product category")
    business_name: str | None = Field(None, max_length=200,
                                      description="Optional; not stored, not used for ranking")
    district: str | None = Field(None, max_length=100,
                                 description="Optional; not used for ranking (no reliable "
                                             "buyer location data)")
    capacity: str | None = Field(None, max_length=200,
                                 description="Optional; not used for ranking")
    k: int = Field(5, ge=1, le=10)


class BusinessMatch(BaseModel):
    query_id: str
    suggestions: list[BuyerSuggestion]
    translated_words: list[str] = []
    not_used: list[str] = Field([], description="Fields received but not used for ranking")
    model_version: str
    disclaimer: str = DISCLAIMER


class OpportunityQuery(Strict):
    products: str = Field(min_length=3, max_length=2_000,
                          description="What the business supplies, e.g. 'maize flour, beans'")
    status: Literal["any", "not_awarded"] = Field(
        "any", description="'not_awarded' hides tenders that already have a published award")
    k: int = Field(10, ge=1, le=25)


class Opportunity(BaseModel):
    rank: int
    ocid: str
    title: str
    buyer_id: str
    buyer_name: str
    published: str | None = None
    deadline: str | None = None
    status: str = Field(description="As published in the open-data release")
    shared_words: list[str] = []
    similarity: float = Field(description="Word overlap with the request: orders results, "
                                          "not a probability")


class OpportunityMatch(BaseModel):
    query_id: str
    suggestions: list[Opportunity]
    n_considered: int
    translated_words: list[str] = []
    model_version: str
    disclaimer: str = ("2026 tenders as published in the open-data release; check Umucyo for "
                       "the current status and full documents before bidding.")


class Feedback(Strict):
    kind: Literal["tender", "supplier", "business"]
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
            "model_loaded": "model" in state, "database_ok": db_ok,
            "evidence_loaded": state.get("evidence") is not None}


@app.get("/version")
def version():
    """Single source of the figures shown anywhere in the app (from metadata.json)."""
    m = state["metadata"]
    res = m["test"]["results"]
    last = m.get("deployed_row", list(res)[-1])   # the model being served
    p = state["model"].prof
    with db.connect(state["fdb"]) as con:
        lat = db.latency_summary(con)
    return {"model_version": m["model_version"], "deployed_row": last,
            "built": m["built"], "weights": m["weights"],
            "trained_on": m["trained_on"], "test_2025": res[last]["all"],
            "test_2025_short": (m["test"].get("results_short_request", {})
                                .get(last, {}).get("all")),
            "app_view_2025": m.get("relevance_filter", {}).get("app_view_2025"),
            "supplier_to_buyer_2025": m["test"].get("supplier_to_buyer"),
            "business_to_buyer_2025": m.get("business_to_buyer"),
            "check_2026": m.get("check_2026"),
            "test_results": {n: x["all"] for n, x in res.items()},
            "test_results_short": {n: x["all"] for n, x in
                                   m["test"].get("results_short_request", {}).items()},
            "groups_2025": {g: v for g, v in res[last].items() if g != "all"},
            "cold_start_share_2025": round(1 - res[last].get("warm (winner seen before)", {})
                                           .get("n_tenders", 0) / res[last]["all"]["n_tenders"], 4),
            "evaluation": m.get("evaluation"),
            "data": {"n_tenders": int(len(p.tender_ids)), "n_suppliers": int(len(p.supplier_ids)),
                     "n_buyers": int(len(p.buyer_ids)), "years": "2018-2025"},
            "latency": lat, "data_source": SOURCE}


@app.get("/stats/overview")
def stats_overview():
    """Market overview for the dashboard: past goods tenders per year, the busiest buyers,
    supplier counts and the 2026 tenders by status and month. Counts only."""
    with db.connect(state["db"]) as con:
        out = db.overview(con)
    ev = state.get("evidence")
    years: list[dict] = []
    if ev is not None:
        ys, ns = np.unique(ev.year[ev.year > 0], return_counts=True)
        years = [{"year": int(y), "n": int(n)} for y, n in zip(ys, ns)]
    out["tenders_per_year"] = years
    return out


@app.get("/suppliers")
def suppliers(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=100)):
    with db.connect(state["db"]) as con:
        return db.search_suppliers(con, q, limit)


@app.get("/buyers")
def buyers(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=300)):
    with db.connect(state["db"]) as con:
        return db.search_buyers(con, q, limit)


@app.get("/tenders/2026")
@app.get("/tenders/open", include_in_schema=False)
def tenders_2026(q: str = Query("", max_length=100), limit: int = Query(20, ge=1, le=100)):
    with db.connect(state["db"]) as con:
        return db.search_open_tenders(con, q, limit)


def _supplier_evidence(model, res: list[dict], q, b: int) -> None:
    """Replace each reason with an evidence-based one and attach the past tenders."""
    ev = state.get("evidence")
    if ev is None:
        return
    p, sidx = model.prof, model._sidx()
    for r in res:
        i = sidx[r["supplier_id"]]
        e = ev_mod.supplier_evidence(ev, p, i, q, model.buyer_names)
        wb = int(p.WB[i, b]) if b >= 0 else 0
        bb = int(p.BB[i, b]) if b >= 0 else 0
        terms = model._shared_term_list(q, p.P_sup[i])
        r.update(reason=ev_mod.supplier_reason(e, wb, bb, terms),
                 related_tenders=e["related_tenders"], related_wins=e["related_wins"],
                 last_related_year=e["last_related_year"], evidence=e["examples"])


@app.post("/match/tender", response_model=TenderMatch)
def match_tender(body: TenderQuery):
    from ihuza.lexicon import expand
    model = state["model"]
    buyer_id, buyer_name, winners, found = body.buyer_id, None, None, []
    with db.connect(state["db"]) as con:
        if body.ocid:
            t = db.get_open_tender(con, body.ocid)
            if t is None:
                raise HTTPException(404, f"2026 tender '{body.ocid}' not found")
            text, query_id = t["text"], body.ocid
            buyer_id, buyer_name = buyer_id or t["buyer_id"], t["buyer_name"]
            if t["winner_ids"]:
                winners = [(db.get_supplier(con, s) or {}).get("display_name",
                                                                "a supplier new to the records")
                           for s in t["winner_ids"].split(",")]
        else:
            text = body.text
            found = expand(text)[1]
            query_id = "text:" + hashlib.sha1(text.encode()).hexdigest()[:12]
        if buyer_id and buyer_name is None:
            b = con.execute("SELECT buyer_name FROM buyers WHERE buyer_id = ?",
                            (buyer_id,)).fetchone()
            if b is None:
                raise HTTPException(404, f"buyer '{buyer_id}' not found")
            buyer_name = b[0]
    expand_q = body.text is not None
    res = model.rank_suppliers(text, buyer_id, k=body.k, mode=body.mode,
                               woman_led_only=body.woman_led_only, expand=expand_q)
    if not res:
        raise HTTPException(422, "no supplier clearly matches; describe the goods needed "
                                 "with product words, e.g. 'maize flour and beans'")
    _supplier_evidence(model, res, model.vectorize(text, expand_q), model._bidx(buyer_id))
    with db.connect(state["db"]) as con:
        ids = [r["supplier_id"] for r in res]
        desc, names = db.get_descriptions(con, ids), db.get_names(con, ids)
    for r in res:
        r["description"] = desc.get(r["supplier_id"])
        r["name"] = names.get(r["supplier_id"], r["name"])      # individuals: withheld
    return TenderMatch(query_id=query_id, buyer_name=buyer_name, mode=body.mode,
                       suggestions=[SupplierSuggestion(rank=i + 1, **r) for i, r in enumerate(res)],
                       actual_winners=winners, translated_words=found,
                       model_version=model_version())


def _buyer_evidence(model, out: list[dict], q) -> None:
    ev = state.get("evidence")
    p = model.prof
    bidx = {b: j for j, b in enumerate(p.buyer_ids)}
    for r in out:
        j = bidx[r["buyer_id"]]
        terms = r.pop("terms", None) or model._shared_term_list(p.P_buy[j], q)
        r["products"] = terms
        if ev is None:
            continue
        e = ev_mod.buyer_evidence(ev, p, j, q, model.buyer_names)
        r.update(reason=ev_mod.buyer_reason(e, r.get("past_wins"), r.get("past_bids"), terms),
                 related_tenders=e["related_tenders"], total_tenders=e["total_tenders"],
                 last_related=e["last_related"], evidence=e["examples"])
    for r in out:
        r.setdefault("reason", "Ran past goods tenders with products close to this description.")


@app.post("/match/supplier", response_model=SupplierMatch)
def match_supplier(body: SupplierQuery):
    model = state["model"]
    with db.connect(state["db"]) as con:
        s = db.get_supplier(con, body.supplier_id)
    if s is None:
        raise HTTPException(404, f"supplier '{body.supplier_id}' not found")
    res = model.rank_buyers(body.supplier_id, k=body.k)
    i = model._sidx().get(body.supplier_id)
    if i is not None:
        _buyer_evidence(model, res, model.prof.P_sup[i])
    return SupplierMatch(supplier_id=body.supplier_id, name=s["display_name"],
                         description=s.get("description"),
                         suggestions=[BuyerSuggestion(rank=i + 1, **r) for i, r in enumerate(res)],
                         model_version=model_version())


@app.post("/match/business", response_model=BusinessMatch)
def match_business(body: BusinessQuery):
    """For a business with no procurement history: describe what you supply, get public
    buyers that ran related tenders. Name, district and capacity are not used for ranking."""
    from ihuza.lexicon import expand
    model = state["model"]
    text = " ".join(x for x in (body.products, body.category, body.description) if x)
    found = expand(text)[1]
    res = model.rank_buyers_for_text(text, k=body.k)
    if not res:
        raise HTTPException(422, "no public buyer has run tenders close to this description; "
                                 "name the products you supply, e.g. 'maize flour, beans, "
                                 "cooking oil'")
    _buyer_evidence(model, res, model.vectorize(text, True))
    not_used = [f for f in ("business_name", "district", "capacity") if getattr(body, f)]
    query_id = "biz:" + hashlib.sha1(text.encode()).hexdigest()[:12]
    return BusinessMatch(query_id=query_id,
                         suggestions=[BuyerSuggestion(rank=i + 1, **r) for i, r in enumerate(res)],
                         translated_words=found, not_used=not_used,
                         model_version=model_version())


def _tenders_2026():
    """2026 tenders as word profiles, built once per process (about 1,600 short texts)."""
    if "t26" not in state:
        from ihuza.load import clean_text
        with db.connect(state["db"]) as con:
            rows = db.all_open_tenders(con)
        X = state["model"].prof.vectorizer.transform(
            [clean_text(f"{r['title']} {r['text'] or ''}") for r in rows]).tocsr()
        state["t26"] = (rows, X)
    return state["t26"]


@app.post("/match/opportunities", response_model=OpportunityMatch)
def match_opportunities(body: OpportunityQuery):
    """For a business: the 2026 goods tenders closest to what it supplies, with the words
    they share. Same text model as the rest of Ihuza; a tender is shown only if it shares
    enough wording with the request (the evidence threshold used everywhere else)."""
    from ihuza.lexicon import expand
    model = state["model"]
    rows, X = _tenders_2026()
    q = model.vectorize(body.products, expand=True)
    sims = np.asarray((X @ q.T).todense()).ravel()
    keep = np.flatnonzero(sims >= ev_mod.RELATED_MIN)
    if body.status == "not_awarded":
        keep = np.array([i for i in keep if rows[i]["status"] != "awarded"], dtype=int)
    if not len(keep):
        raise HTTPException(422, "no 2026 tender is worded close to this description; name the "
                                 "products you supply, e.g. 'maize flour, beans, cooking oil'")
    top = keep[np.argsort(-sims[keep], kind="stable")][: body.k]
    out = []
    for n, i in enumerate(top, 1):
        r = rows[i]
        out.append(Opportunity(rank=n, ocid=r["ocid"], title=r["title"], buyer_id=r["buyer_id"],
                               buyer_name=r["buyer_name"],
                               published=(r.get("start_date") or "")[:10] or None,
                               deadline=(r.get("end_date") or "")[:10] or None,
                               status=r["status"],
                               shared_words=model._shared_term_list(q, X[i]),
                               similarity=round(float(sims[i]), 4)))
    return OpportunityMatch(
        query_id="opp:" + hashlib.sha1(body.products.encode()).hexdigest()[:12],
        suggestions=out, n_considered=len(rows), translated_words=expand(body.products)[1],
        model_version=model_version())


@app.post("/feedback", status_code=201)
def feedback(body: Feedback):
    comment = (body.comment or "").strip() or None
    with db.connect(state["fdb"]) as con:
        fid = db.add_feedback(con, body.kind, body.query_id, body.suggested_id, body.rank,
                              body.vote, comment, model_version())
    return {"id": fid, "stored": True}


@app.get("/feedback/summary")
def feedback_summary(x_admin_token: str | None = Header(None)):
    with db.connect(state["fdb"]) as con:
        return db.feedback_summary(con, include_comments=is_admin(x_admin_token))


@app.get("/feedback/export", dependencies=[Depends(require_admin)])
def feedback_export():
    """Every feedback item, so it can be saved before a free host restarts. Admin only."""
    with db.connect(state["fdb"]) as con:
        return db.export_feedback(con, state["db"])


@app.get("/monitoring", dependencies=[Depends(require_admin)])
def monitoring():
    with db.connect(state["fdb"]) as con:
        return {"model_version": model_version(), "requests": db.request_stats(con)}
