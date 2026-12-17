"""Evidence behind each suggestion: the real past tenders that support it.

The ranking model (rank.py) scores suppliers and buyers from profiles. This module answers
the question a user asks next: "show me why". For a request q it finds, among the past
tenders a supplier BID ON or WON (or a buyer RAN), those whose text is close to q, and
returns counts, the latest year and a few examples. Every statement is a count of real
records; nothing is inferred beyond "this past tender's wording is close to your request".

    related tender = cosine(q, tender TF-IDF) >= RELATED_MIN

Built once from processed data, aligned to the model's tender rows:
    python -m ihuza.pipeline.build_evidence   -> src/artifacts/evidence.joblib
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

RELATED_MIN = 0.10      # cosine between a request and a past tender's full text
#                         (set on 2024 tenders, see src/reports/evaluation.md)


@dataclass
class Evidence:
    tender_ids: np.ndarray            # same rows as Profiles.X
    year: np.ndarray                  # int16
    date: np.ndarray                  # 'YYYY-MM-DD' tender start date, '' if unknown
    title: np.ndarray                 # short title (first part of the tender text)
    B_bid: sparse.csr_matrix          # supplier x tender, 1 = took part (bid)


def _title(text: str) -> str:
    t = (text or "").split(" | ")[0].strip()
    return (t[:117] + "...") if len(t) > 120 else t


def build_evidence(prof, tenders: pd.DataFrame, bidders: pd.DataFrame,
                   dates: pd.Series | None = None) -> Evidence:
    """tenders: processed tenders (ocid, year, text); bidders: (ocid, supplier_id);
    dates: optional ocid -> start date string."""
    t = tenders.drop_duplicates("ocid").set_index("ocid").reindex(prof.tender_ids)
    year = t.year.fillna(0).astype(np.int16).to_numpy()
    title = t.text.fillna("").map(_title).to_numpy(dtype=object)
    date = (dates.reindex(prof.tender_ids).fillna("").str[:10].to_numpy(dtype=object)
            if dates is not None else np.array([""] * len(year), dtype=object))
    ri = pd.Index(prof.supplier_ids).get_indexer(bidders.supplier_id)
    ci = pd.Index(prof.tender_ids).get_indexer(bidders.ocid)
    ok = (ri >= 0) & (ci >= 0)
    B = sparse.csr_matrix((np.ones(ok.sum(), np.int8), (ri[ok], ci[ok])),
                          shape=(len(prof.supplier_ids), len(prof.tender_ids)))
    B.data[:] = 1
    return Evidence(prof.tender_ids, year, date, title, B)


def _related(prof, rows: np.ndarray, q) -> tuple[np.ndarray, np.ndarray]:
    if not len(rows):
        return rows, np.zeros(0)
    sims = (prof.X[rows] @ q.T)
    sims = sims.toarray().ravel() if sparse.issparse(sims) else np.asarray(sims).ravel()
    keep = sims >= RELATED_MIN
    return rows[keep], sims[keep]


def _examples(ev: Evidence, prof, rows, sims, won: set, buyer_names: dict, n: int = 3):
    # wins first (strongest evidence), then most similar, then most recent
    w = np.array([r in won for r in rows], float) if won is not None else np.zeros(len(rows))
    order = np.lexsort((-ev.year[rows], -sims, -w))[:n]
    out = []
    for j in order:
        r = rows[j]
        b = prof.tender_buyer[r]
        out.append({"tender_id": str(ev.tender_ids[r]), "title": ev.title[r],
                    "year": int(ev.year[r]), "date": ev.date[r] or None,
                    "buyer": buyer_names.get(prof.buyer_ids[b], "") if b >= 0 else "",
                    "outcome": None if won is None else ("won" if r in won else "took part")})
    return out


def supplier_evidence(ev: Evidence, prof, i: int, q, buyer_names: dict) -> dict:
    """Past tenders of supplier i (bid or won) related to request q."""
    won_rows = set(prof.W_win[i].indices.tolist())
    rows = np.union1d(ev.B_bid[i].indices, prof.W_win[i].indices).astype(int)
    rel, sims = _related(prof, rows, q)
    n_won = int(sum(r in won_rows for r in rel))
    return {"related_tenders": int(len(rel)), "related_wins": n_won,
            "last_related_year": int(ev.year[rel].max()) if len(rel) else None,
            "examples": _examples(ev, prof, rel, sims, won_rows, buyer_names)}


def buyer_evidence(ev: Evidence, prof, j: int, q, buyer_names: dict) -> dict:
    """Past tenders run by buyer j related to request q (q: request or supplier profile)."""
    rows = np.flatnonzero(prof.tender_buyer == j)
    rel, sims = _related(prof, rows, q)
    ex = _examples(ev, prof, rel, sims, None, buyer_names)
    for e in ex:
        e.pop("outcome", None)
        e.pop("buyer", None)
    last = None
    if len(rel):
        k = max(range(len(rel)), key=lambda x: (int(ev.year[rel[x]]), ev.date[rel[x]] or ""))
        last = {"year": int(ev.year[rel][k]), "date": ev.date[rel][k] or None,
                "title": ev.title[rel][k]}
    return {"related_tenders": int(len(rel)), "total_tenders": int(len(rows)),
            "last_related": last, "examples": ex}


def supplier_reason(evd: dict, wins_with_buyer: int, bids_with_buyer: int,
                    terms: list[str]) -> str:
    """One evidence-based sentence. Counts are real records; nothing else is claimed."""
    parts = []
    n, w = evd["related_tenders"], evd["related_wins"]
    if n:
        won = (f"won {w} of them" if n != 1 else ("won it" if w else "did not win it"))
        parts.append(f"took part in {n} past tender{'s' if n != 1 else ''} with wording close "
                     f"to this request and {won} (latest {evd['last_related_year']})")
    else:
        parts.append("no past tender with closely matching wording; suggested from shared "
                     "product words and categories")
    if wins_with_buyer:
        parts.append(f"won {wins_with_buyer} past tender{'s' if wins_with_buyer != 1 else ''} "
                     f"from this buyer")
    elif bids_with_buyer:
        parts.append(f"bid {bids_with_buyer} time{'s' if bids_with_buyer != 1 else ''} for "
                     f"this buyer")
    if terms:
        parts.append("shared words: " + ", ".join(f"'{t}'" for t in terms))
    s = "; ".join(parts)
    return s[0].upper() + s[1:] + "."


def buyer_reason(evd: dict, wins: int | None, bids: int | None, terms: list[str]) -> str:
    n, tot = evd["related_tenders"], evd["total_tenders"]
    parts = []
    if n:
        last = evd["last_related"]
        parts.append(f"ran {n} past goods tender{'s' if n != 1 else ''} with wording close to "
                     f"this (of {tot}; latest {last['year']})")
    else:
        parts.append(f"no single past tender closely matches, but its {tot} goods tenders "
                     f"overall share products with this")
    if wins:
        parts.append(f"this firm won {wins} of its past tenders")
    elif bids:
        parts.append(f"this firm bid {bids} time{'s' if bids != 1 else ''} here but has not "
                     f"won yet")
    elif wins is not None:
        parts.append("no past bids from this firm: a new buyer for it")
    if terms:
        parts.append("shared words: " + ", ".join(f"'{t}'" for t in terms))
    s = "; ".join(parts)
    return s[0].upper() + s[1:] + "."
