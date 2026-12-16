"""Hold-out evaluation: for each tender in the evaluation year, rank every known supplier
and check where the real winner lands.

    Hit@k = share of tenders with a real winner in the top k
    MRR   = mean of 1 / rank of the best-ranked real winner (0 if the winner is unknown)

Ties are scored fairly: a winner tied with m other suppliers gets the average position,
so a scorer that gives everyone 0 cannot look good by luck.
Cold-start tenders (no winner seen before) stay in the denominator: no method can rank
them, and we do not hide that.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ihuza.load import read_table
from ihuza.profiles import Profiles
from ihuza.rank import combine, tender_features

KS = (5, 10)


@dataclass
class EvalSet:
    year: int
    ocids: np.ndarray
    features: dict                     # name -> (n_tenders x n_suppliers) or (1 x n_suppliers)
    pairs: pd.DataFrame                # one row per (tender row t, winner supplier index s, flags)


def make_eval_set(prof: Profiles, year: int, only: set | None = None) -> EvalSet:
    t = read_table("tenders")
    w = read_table("winners")
    t = t[(t.year == year) & t.ocid.isin(set(w.ocid))]
    if only is not None:
        t = t[t.ocid.isin(only)]
    t = t.reset_index(drop=True)
    Q = prof.vectorizer.transform(t.text).tocsr()
    b = pd.Index(prof.buyer_ids).get_indexer(t.buyer_id)
    f = tender_features(prof, Q, b)

    sup = read_table("suppliers").set_index("supplier_id")
    pr = w[w.ocid.isin(set(t.ocid))].copy()
    pr["t"] = pd.Index(t.ocid).get_indexer(pr.ocid)
    pr["s"] = pd.Index(prof.supplier_ids).get_indexer(pr.supplier_id)   # -1 = cold start
    pr["woman_led"] = pr.supplier_id.map(sup.woman_led).fillna(False).astype(bool)
    past = np.where(pr.s >= 0, prof.n_wins[pr.s.clip(lower=0)], 0)
    pr["emerging"] = past <= 3            # 0-3 past wins: small / less-established supplier
    return EvalSet(year, t.ocid.to_numpy(), f, pr.reset_index(drop=True))


def pair_ranks(score: np.ndarray, pairs: pd.DataFrame) -> np.ndarray:
    """Rank (1 = best) of each winner within its tender; inf for cold-start winners."""
    r = np.full(len(pairs), np.inf)
    warm = pairs.s.to_numpy() >= 0
    t, s = pairs.t.to_numpy()[warm], pairs.s.to_numpy()[warm]
    mine = score[t, s][:, None]
    rows = score[t]
    greater = (rows > mine).sum(1)
    ties = (rows == mine).sum(1) - 1
    r[warm] = 1 + greater + ties / 2
    return r


def metrics_from_ranks(ranks: np.ndarray, pairs: pd.DataFrame, mask=None) -> dict:
    """Per tender, best rank among (masked) winners -> Hit@k and MRR."""
    df = pairs.assign(rank=ranks)
    if mask is not None:
        df = df[mask]
    best = df.groupby("t")["rank"].min()
    out = {f"Hit@{k}": float((best <= k).mean()) for k in KS}
    out["MRR"] = float((1.0 / best).mean())
    out["n_tenders"] = int(len(best))
    return out


def evaluate(es: EvalSet, weights: dict, groups: bool = True) -> dict:
    score = combine(es.features, weights)
    ranks = pair_ranks(score, es.pairs)
    res = {"all": metrics_from_ranks(ranks, es.pairs)}
    if groups:
        p = es.pairs
        warm_t = set(p.t[p.s >= 0])
        res["warm (winner seen before)"] = metrics_from_ranks(ranks, p, p.t.isin(warm_t))
        res["woman-led winners"] = metrics_from_ranks(ranks, p, p.woman_led)
        res["emerging winners (0-3 past wins)"] = metrics_from_ranks(ranks, p, p.emerging)
    return res


def evaluate_buyers(model, year: int, k: int = 5) -> dict:
    """Supplier -> buyer direction: for suppliers that won in `year` and are known to the
    model, is a buyer they actually won from in `year` among their top-k suggested buyers?
    Reported overall and for buyers that were NEW to the supplier."""
    t = read_table("tenders")
    w = read_table("winners").merge(t[["ocid", "year", "buyer_id"]], on="ocid")
    w = w[w.year == year]
    sidx = model._sidx()
    hits, hits_new, n, n_new = 0, 0, 0, 0
    for sid, g in w.groupby("supplier_id"):
        i = sidx.get(sid)
        if i is None:
            continue
        top = {r["buyer_id"] for r in model.rank_buyers(sid, k=k)}
        real = set(g.buyer_id)
        n += 1
        hits += bool(top & real)
        bidx = pd.Index(model.prof.buyer_ids).get_indexer(list(real))
        new = {b for b, j in zip(real, bidx) if j < 0 or model.prof.WB[i, j] == 0}
        if new:
            n_new += 1
            hits_new += bool(top & new)
    return {f"Hit@{k}": hits / max(n, 1), "n_suppliers": n,
            f"Hit@{k} (new buyers only)": hits_new / max(n_new, 1), "n_suppliers_new": n_new}
