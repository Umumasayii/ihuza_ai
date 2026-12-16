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
    on_topic: np.ndarray | None = None # (n_tenders x n_suppliers) bool: supplier has history in
                                       # one of the tender's real product families
    has_codes: np.ndarray | None = None


def short_text(text: str) -> str:
    """What a person would type: only the first part of the tender text (its description,
    or the first lot title), without the item lines."""
    return text.split(" | ")[0]


def make_eval_set(prof: Profiles, year: int, only: set | None = None,
                  short: bool = False) -> EvalSet:
    t = read_table("tenders")
    w = read_table("winners")
    t = t[(t.year == year) & t.ocid.isin(set(w.ocid))]
    if only is not None:
        t = t[t.ocid.isin(only)]
    t = t.reset_index(drop=True)
    text = t.text.map(short_text) if short else t.text
    Q = prof.vectorizer.transform(text).tocsr()
    b = pd.Index(prof.buyer_ids).get_indexer(t.buyer_id)
    f = tender_features(prof, Q, b)
    on_topic, has_codes = _on_topic(prof, t.ocid.to_numpy())

    sup = read_table("suppliers").set_index("supplier_id")
    pr = w[w.ocid.isin(set(t.ocid))].copy()
    pr["t"] = pd.Index(t.ocid).get_indexer(pr.ocid)
    pr["s"] = pd.Index(prof.supplier_ids).get_indexer(pr.supplier_id)   # -1 = cold start
    pr["woman_led"] = pr.supplier_id.map(sup.woman_led).fillna(False).astype(bool)
    past = np.where(pr.s >= 0, prof.n_wins[pr.s.clip(lower=0)], 0)
    pr["emerging"] = past <= 3            # 0-3 past wins: small / less-established supplier
    return EvalSet(year, t.ocid.to_numpy(), f, pr.reset_index(drop=True), on_topic, has_codes)


def _on_topic(prof: Profiles, ocids: np.ndarray):
    """Ground truth for 'is this supplier in the right line of business?': the tender's real
    UNSPSC families (from its items) vs the families the supplier bid on or won before."""
    if getattr(prof, "P_cat", None) is None:
        return None, None
    from ihuza.profiles import tender_categories
    C = tender_categories(prof, read_table("items"), ocids)
    fam = np.zeros(len(prof.cat_ids), bool)
    fam[prof.n_classes:] = True
    Cf = C[:, np.flatnonzero(fam)]
    Sf = prof.P_cat[:, np.flatnonzero(fam)]
    Cf.data[:] = 1
    Sf = Sf.tocsr(copy=True)
    Sf.data[:] = 1
    on = (Cf @ Sf.T).toarray() > 0
    return on, np.asarray(Cf.sum(1)).ravel() > 0


def off_category_at_k(score: np.ndarray, es: EvalSet, k: int = 5) -> float:
    """Share of top-k suggestions with no past bid or win in any of the tender's real product
    families (tenders with item codes only). This is the 'pharmacy for computers' error."""
    if es.on_topic is None:
        return float("nan")
    rows = np.flatnonzero(es.has_codes)
    top = np.argsort(-score[rows], axis=1)[:, :k]
    on = np.take_along_axis(es.on_topic[rows], top, axis=1)
    return float(1 - on.mean())


def gate_recall(model, es: EvalSet) -> float:
    """Share of known winners that the serving filter (IhuzaModel.relevant) would still show."""
    from ihuza.rank import relevance
    rel = relevance(es.features, model.weights)
    warm = es.pairs[es.pairs.s >= 0]
    kept = []
    for t, s in zip(warm.t, warm.s):
        f1 = {k: es.features[k][t:t + 1] for k in ("text", "winsim", "cat")}
        kept.append(bool(model.relevant(rel[t], f1)[s]))
    return float(np.mean(kept))


def filtered_metrics(model, es: EvalSet, weights: dict, k: int = 5) -> dict:
    """What the app really shows: rank everyone, drop suppliers the filter hides, keep top k.
    Returns Hit@k of the real winner and the off-category rate of what is shown."""
    from ihuza.rank import relevance
    score = combine(es.features, weights)
    rel = relevance(es.features, weights)
    hide = np.zeros_like(score, bool)
    for t in range(score.shape[0]):
        f1 = {n: es.features[n][t:t + 1] for n in ("text", "winsim", "cat")}
        hide[t] = ~model.relevant(rel[t], f1)
    s = np.where(hide, -np.inf, score)
    ranks = pair_ranks(np.where(np.isinf(s), -1e9, s), es.pairs)
    m = metrics_from_ranks(ranks, es.pairs)
    rows = np.flatnonzero(es.has_codes) if es.has_codes is not None else np.arange(len(s))
    top = np.argsort(-s[rows], axis=1)[:, :k]
    shown = np.isfinite(np.take_along_axis(s[rows], top, axis=1))
    out = {f"Hit@{k}": m[f"Hit@{k}"], "MRR": m["MRR"],
           "avg_shown": float(shown.sum(1).mean())}
    if es.on_topic is not None:
        on = np.take_along_axis(es.on_topic[rows], top, axis=1)
        out[f"off_category@{k}"] = float(1 - on[shown].mean()) if shown.any() else float("nan")
    return out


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


def evaluate(es: EvalSet, weights: dict, groups: bool = True, form: str = "additive") -> dict:
    score = combine(es.features, weights, form)
    ranks = pair_ranks(score, es.pairs)
    res = {"all": metrics_from_ranks(ranks, es.pairs)}
    if groups:
        res["all"]["off_category@5"] = off_category_at_k(score, es)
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
