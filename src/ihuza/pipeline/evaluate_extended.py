"""Extended, leakage-aware evaluation of the saved Ihuza v2 weights (no retraining).

    python -m ihuza.pipeline.evaluate_extended          (after build_data.py and train_model.py)

What it adds to train_model.py:
  1. 2025 test (profiles 2018-2024): Hit@5/10, MRR, NDCG@5, Recall@5, Precision@5 with 95%
     bootstrap confidence intervals (2,000 resamples of tenders) for every method, and
     paired bootstrap differences (v2 vs v1, v2 vs baselines).
  2. Groups (woman-led, emerging, warm) with intervals; coverage and exposure of the top 5.
  3. Leakage check: profiles are cut by tender START date. A 2024 tender may have been
     AWARDED in 2025, after the cutoff. Counts such wins and compares results for test
     tenders whose winners have / have not got such a win.
  4. Emerging-supplier view: scoring variants chosen on 2024 (profiles 2018-2023), tested on
     2025. The current one stays unless another is better on 2024.
  5. Describe-my-business (cold start): the 2025 tender's first line as a business
     description -> is the tender's real buyer in the top 5? Parameters chosen on 2024.
     Baseline: the buyers with the most past tenders.
  6. 2026 check (profiles 2018-2025 = deployed model) for the same measures.
Writes src/reports/evaluation.md, src/reports/evaluation.json and adds 'evaluation' and
'business_to_buyer' to src/artifacts/metadata.json (other keys unchanged).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from ihuza.evaluate import make_eval_set, pair_ranks, short_text  # noqa: E402
from ihuza.load import CSV_DIR, read_table  # noqa: E402
from ihuza.profiles import get_profiles, infer_categories  # noqa: E402
from ihuza.rank import IhuzaModel, combine  # noqa: E402
from ihuza.pipeline.train_model import BASELINES, V1_WEIGHTS  # noqa: E402

ART, REP = ROOT / "src" / "artifacts", ROOT / "src" / "reports"
B = 2000
RNG = np.random.default_rng(2025)


# ---------------------------------------------------------------- per-tender metrics
def per_tender(score, es, k=5):
    """Arrays over test tenders (all winners, cold-start winners count as misses)."""
    ranks = pair_ranks(score, es.pairs)
    df = es.pairs.assign(rank=ranks)
    g = df.groupby("t")
    best = g["rank"].min()
    nw = g.size()
    in_k = df.assign(h=df["rank"] <= k).groupby("t").h.sum()
    dcg = df.assign(d=np.where(df["rank"] <= k, 1 / np.log2(df["rank"] + 1), 0)) \
            .groupby("t").d.sum()
    idcg = nw.map(lambda n: sum(1 / np.log2(i + 2) for i in range(min(n, k))))
    return pd.DataFrame({"Hit@5": (best <= 5).astype(float), "Hit@10": (best <= 10).astype(float),
                         "MRR": 1 / best, "NDCG@5": dcg / idcg,
                         "Recall@5": in_k / nw, "Precision@5": in_k / k})


def boot(x: np.ndarray, idx: np.ndarray):
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ci_table(frames: dict, idx) -> dict:
    return {name: {c: boot(df[c].to_numpy(), idx) for c in df.columns}
            for name, df in frames.items()}


def fmt(v, pct=True):
    m, lo, hi = v
    return (f"{100*m:.1f}% [{100*lo:.1f}, {100*hi:.1f}]" if pct
            else f"{m:.3f} [{lo:.3f}, {hi:.3f}]")


# ---------------------------------------------------------------- leakage
def award_dates() -> pd.Series:
    a = pd.read_csv(CSV_DIR / "awards.csv", usecols=["main_ocid", "date"], dtype=str)
    a["date"] = pd.to_datetime(a.date, errors="coerce", utc=True)
    return a.dropna().groupby("main_ocid").date.min()


def leakage(prof, es, score, cutoff_year) -> dict:
    ad = award_dates()
    late = ad[ad.dt.year > cutoff_year].index
    tl = pd.Index(prof.tender_ids).isin(late)                 # training tenders awarded late
    W = prof.W_win.tocsc()
    late_cols = np.flatnonzero(tl)
    late_wins = int(W[:, late_cols].nnz)
    sup_late = np.asarray(W[:, late_cols].sum(1)).ravel() > 0
    p = es.pairs
    affected_t = set(p.t[(p.s >= 0) & sup_late[p.s.clip(lower=0)]])
    pt = per_tender(score, es)
    aff = pt.index.isin(list(affected_t))
    return {"training_tenders_awarded_after_cutoff": int(tl.sum()),
            "share_of_training_tenders": float(tl.mean()),
            "training_wins_awarded_after_cutoff": late_wins,
            "share_of_training_wins": late_wins / max(prof.W_win.nnz, 1),
            "test_tenders_with_such_a_winner": int(aff.sum()),
            "Hit@5_those": float(pt["Hit@5"][aff].mean()) if aff.any() else None,
            "Hit@5_others": float(pt["Hit@5"][~aff].mean())}


def strict_profiles(cutoff_year: int):
    """Profiles built as usual but WITHOUT wins whose award date is after the cutoff (the
    strict, date-based split). Bids are kept: they were submitted before the deadline."""
    import ihuza.profiles as P
    ad = award_dates()
    late = set(ad[ad.dt.year > cutoff_year].index)
    orig = P.read_table

    def patched(name):
        df = orig(name)
        return df[~df.ocid.isin(late)] if name == "winners" else df
    P.read_table = patched
    try:
        return P.build_profiles(cutoff_year)
    finally:
        P.read_table = orig


def leakage_strict(weights, normal_prof, idx_seed=7) -> dict:
    prof = strict_profiles(2024)
    es_s = make_eval_set(prof, 2025)
    es_n = make_eval_set(normal_prof, 2025)
    a = per_tender(combine(es_n.features, weights), es_n)
    b = per_tender(combine(es_s.features, weights), es_s)
    rng = np.random.default_rng(idx_seed)
    idx = rng.integers(0, len(a), (B, len(a)))
    return {"normal": {c: boot(a[c].to_numpy(), idx) for c in ("Hit@5", "MRR")},
            "strict_award_date_cut": {c: boot(b[c].to_numpy(), idx) for c in ("Hit@5", "MRR")},
            "paired_normal_minus_strict": {c: boot((a[c] - b[c]).to_numpy(), idx)
                                           for c in ("Hit@5", "MRR")}}


# ---------------------------------------------------------------- emerging view
EMERGING_VARIANTS = {
    "relevance only (current)": None,
    "relevance + recent": {"text": 1, "winsim": 1, "cat": .25, "recent": .3},
    "relevance + buyer bids + recent": {"text": 1, "winsim": 1, "cat": .25, "bidbuy": .1,
                                        "recent": .3},
    "text + categories (no win text)": {"text": 1, "cat": .25},
    "full v2 weights": "v2",
}


def emerging_eval(model: IhuzaModel, es, weights) -> dict:
    p = model.prof
    keep = (p.n_wins <= model.EMERGING_MAX_WINS) & \
           (p.last_year >= p.cutoff_year - model.ACTIVE_YEARS + 1)
    pr = es.pairs
    em = pr[(pr.s >= 0) & keep[pr.s.clip(lower=0)]]
    ts = np.sort(em.t.unique())
    from ihuza.rank import relevance
    rel = relevance(es.features, weights)
    hide = np.zeros((len(ts), len(p.supplier_ids)), bool)
    for j, t in enumerate(ts):
        f1 = {n: es.features[n][t:t + 1] for n in ("text", "winsim", "cat")}
        hide[j] = ~model.relevant(rel[t], f1)
    out = {}
    for name, w in EMERGING_VARIANTS.items():
        s = rel[ts] if w is None else combine(es.features, weights if w == "v2" else w)[ts]
        s = np.where(keep[None, :] & ~hide, s, -1e9)
        sub = em.assign(t=pd.Index(ts).get_indexer(em.t))
        r = pair_ranks(s, sub)
        best = sub.assign(rank=r).groupby("t")["rank"].min()
        h = (best <= 5).to_numpy(float)
        idx = RNG.integers(0, len(h), (B, len(h)))
        out[name] = {"Hit@5": boot(h, idx), "MRR": boot((1 / best).to_numpy(), idx),
                     "n_tenders": int(len(h))}
    return out


# ---------------------------------------------------------------- business -> buyers
def tenders_2026() -> pd.DataFrame:
    """2026 goods tenders (not in the processed tables): from the app's reference database."""
    import sqlite3
    con = sqlite3.connect(ART / "ihuza.db")
    t = pd.read_sql("SELECT ocid, buyer_id, text, winner_ids FROM open_tenders", con)
    con.close()
    return t


def eval_set_2026(prof):
    """EvalSet for awarded 2026 tenders (same fields as make_eval_set, no category truth)."""
    from ihuza.evaluate import EvalSet
    from ihuza.rank import tender_features
    t = tenders_2026()
    t = t[t.winner_ids != ""].reset_index(drop=True)
    Q = prof.vectorizer.transform(t.text).tocsr()
    b = pd.Index(prof.buyer_ids).get_indexer(t.buyer_id)
    f = tender_features(prof, Q, b)
    pr = t.assign(supplier_id=t.winner_ids.str.split(",")).explode("supplier_id")
    pr = pr.reset_index().rename(columns={"index": "t"})[["t", "supplier_id"]]
    pr["s"] = pd.Index(prof.supplier_ids).get_indexer(pr.supplier_id)
    sup = read_table("suppliers").set_index("supplier_id")
    pr["woman_led"] = pr.supplier_id.map(sup.woman_led).fillna(False).astype(bool)
    pr["emerging"] = np.where(pr.s >= 0, prof.n_wins[pr.s.clip(lower=0)], 0) <= 3
    return EvalSet(2026, t.ocid.to_numpy(), f, pr.reset_index(drop=True))


def business_eval(prof, year, grid=None, k=5):
    """Short tender text as a business description; hit = the tender's buyer in top k."""
    if year == 2026:
        t = tenders_2026()
    else:
        t = read_table("tenders")
        t = t[(t.year == year)].reset_index(drop=True)
    model = IhuzaModel(prof)
    bpos = pd.Index(prof.buyer_ids).get_indexer(t.buyer_id)
    from ihuza.lexicon import expand
    texts = [expand(short_text(x))[0] for x in t.text]
    Q = prof.vectorizer.transform(texts).tocsr()
    ok = (bpos >= 0) & (np.diff(Q.indptr) > 0)
    Q, bpos = Q[ok], bpos[ok]
    sim = (Q @ prof.P_buy.T).toarray()
    catm = (infer_categories(prof, Q) @ prof.P_bcat.T).toarray()
    tsim = (Q @ prof.X.T).tocsr()
    tb = prof.tender_buyer
    onehot = np.zeros((len(tb), len(prof.buyer_ids)), np.float32)
    onehot[np.flatnonzero(tb >= 0), tb[tb >= 0]] = 1
    small = model._buyer_sizes() < model.MIN_BUYER_TENDERS
    grid = grid or [{"min": m, "cat": c, "related": r}
                    for m in (0.05, 0.10, 0.15) for c in (0.0, 0.25, 0.5) for r in (0.0, 0.05, 0.1)]
    rows = np.arange(len(bpos))
    res = []
    for g in grid:
        close = tsim.copy()
        close.data = (close.data >= g["min"]).astype(np.float32)
        related = np.asarray(close @ onehot)
        score = sim + g["cat"] * catm + g["related"] * np.log1p(related)
        score[(related == 0) | small[None, :]] = -np.inf
        mine = score[rows, bpos][:, None]
        rank = 1 + (score > mine).sum(1)
        hit = np.isfinite(mine[:, 0]) & (rank <= k)
        shown = np.minimum(np.isfinite(score).sum(1), k)
        res.append((g, hit.astype(float), shown))
    pop = np.bincount(tb[tb >= 0], minlength=len(prof.buyer_ids)).astype(float)
    pop[small] = -1
    top = set(np.argsort(-pop)[:k])
    base = np.array([b in top for b in bpos], float)
    return res, base, int(len(bpos))


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    meta = json.loads((ART / "metadata.json").read_text(encoding="utf-8"))
    weights = meta["weights"]
    methods = {**{n: w for n, w in BASELINES.items() if w is not None},
               "Ihuza without history (text + categories only)":
                   {k: weights[k] for k in ("text", "winsim", "cat")},
               "Previous model v1 (no categories)": V1_WEIGHTS,
               "Ihuza v2 (text + categories + history)": weights}
    out = {}

    print("1/5 2025 test with intervals ...")
    prof24 = get_profiles(2024)
    es = make_eval_set(prof24, 2025)
    scores = {n: combine(es.features, w) for n, w in methods.items()}
    frames = {n: per_tender(s, es) for n, s in scores.items()}
    nt = len(frames["Ihuza v2 (text + categories + history)"])
    idx = RNG.integers(0, nt, (B, nt))
    out["test_2025"] = {"n_tenders": nt, "metrics": ci_table(frames, idx)}
    v2 = frames["Ihuza v2 (text + categories + history)"]
    out["test_2025"]["paired_v2_minus"] = {
        n: {c: boot((v2[c] - df[c]).to_numpy(), idx) for c in ("Hit@5", "MRR", "NDCG@5")}
        for n, df in frames.items() if not n.startswith("Ihuza v2")}

    # groups (tenders with at least one winner of the group; best rank of that group)
    sv2 = scores["Ihuza v2 (text + categories + history)"]
    ranks = pair_ranks(sv2, es.pairs)
    p = es.pairs.assign(rank=ranks)
    warm_t = set(p.t[p.s >= 0])
    groups = {"woman-led winners": p.woman_led, "emerging winners (0-3 past wins)": p.emerging,
              "warm (winner seen before)": p.t.isin(warm_t), "all": p.t >= 0}
    gout = {}
    for g, m in groups.items():
        best = p[m].groupby("t")["rank"].min()
        h = (best <= 5).to_numpy(float)
        gi = RNG.integers(0, len(h), (B, len(h)))
        gout[g] = {"Hit@5": boot(h, gi), "n_tenders": int(len(h))}
    out["groups_2025"] = gout
    out["cold_start_share_2025"] = 1 - len(warm_t) / nt

    # coverage and exposure of the top 5 (unfiltered ranking, all candidates)
    top = np.argsort(-sv2, axis=1)[:, :5]
    em = prof24.n_wins <= 3
    sup = read_table("suppliers").set_index("supplier_id")
    wl = sup.woman_led.reindex(prof24.supplier_ids).fillna(False).to_numpy()
    out["exposure_2025"] = {
        "distinct_suppliers_in_top5": int(len(np.unique(top))),
        "coverage_of_suppliers": float(len(np.unique(top)) / len(prof24.supplier_ids)),
        "share_top5_slots_emerging": float(em[top].mean()),
        "share_suppliers_emerging": float(em.mean()),
        "share_top5_slots_woman_led": float(wl[top].mean()),
        "share_suppliers_woman_led": float(wl.mean())}

    save_partial(out)
    print("2/5 leakage check ...")
    out["leakage_check"] = leakage(prof24, es, sv2, 2024)
    out["leakage_check"]["strict_rebuild"] = leakage_strict(weights, prof24)

    print("3/5 emerging-supplier view (choose on 2024, test on 2025) ...")
    prof23 = get_profiles(2023)
    es24 = make_eval_set(prof23, 2024)
    val = emerging_eval(IhuzaModel(prof23, weights), es24, weights)
    tst = emerging_eval(IhuzaModel(prof24, weights), es, weights)
    best = max(val, key=lambda n: (val[n]["Hit@5"][0], val[n]["MRR"][0]))
    out["emerging_view"] = {"validation_2024": val, "test_2025": tst, "chosen_on_2024": best}
    del es24

    save_partial(out)
    print("4/5 describe-my-business (choose on 2024, test on 2025) ...")
    vres, vbase, vn = business_eval(prof23, 2024)
    g_best, h_best, _ = max(vres, key=lambda r: r[1].mean())
    tres, tbase, tn = business_eval(prof24, 2025, grid=[g_best, {"min": 0.10, "cat": 0.25,
                                                                 "related": 0.0}])
    (g1, h1, shown1), (g2, h2, shown2) = tres
    bi = RNG.integers(0, tn, (B, tn))
    out["business_to_buyer"] = {
        "chosen_on_2024": g_best, "validation_2024_Hit@5": float(h_best.mean()),
        "validation_2024_baseline": float(vbase.mean()), "n_2024": vn,
        "test_2025": {"chosen": {"Hit@5": boot(h1, bi), "avg_shown": float(shown1.mean())},
                      "default (min 0.10, cat 0.25)": {"Hit@5": boot(h2, bi),
                                                       "avg_shown": float(shown2.mean())},
                      "baseline_most_tenders": {"Hit@5": boot(tbase, bi)},
                      "paired_chosen_minus_baseline": boot(h1 - tbase, bi)},
        "n": tn}

    print("5/5 2026 check with the deployed profiles ...")
    prof25 = get_profiles(2025)
    es26 = eval_set_2026(prof25)
    f26 = {n: per_tender(combine(es26.features, w), es26)
           for n, w in methods.items() if n in ("Ihuza v2 (text + categories + history)",
                                                 "Previous model v1 (no categories)",
                                                 "Popularity (most past wins)")}
    n26 = len(next(iter(f26.values())))
    i26 = RNG.integers(0, n26, (B, n26))
    out["check_2026"] = {"n_tenders": n26, "metrics": ci_table(f26, i26)}
    r26, b26, n26b = business_eval(prof25, 2026, grid=[g_best])
    bi26 = RNG.integers(0, n26b, (B, n26b))
    out["check_2026"]["business_to_buyer"] = {"Hit@5": boot(r26[0][1], bi26),
                                              "baseline": boot(b26, bi26), "n": n26b}

    out["runtime_s"] = round(time.time() - t0)
    REP.mkdir(exist_ok=True)
    (REP / "evaluation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (REP / "evaluation_partial.json").unlink(missing_ok=True)
    write_markdown(out)
    meta["evaluation"] = {k: out[k] for k in ("test_2025", "groups_2025", "exposure_2025",
                                              "leakage_check", "emerging_view", "check_2026",
                                              "cold_start_share_2025")}
    bt = out["business_to_buyer"]["test_2025"]
    meta["business_to_buyer"] = {"Hit@5": bt["chosen"]["Hit@5"][0],
                                 "Hit@5_ci": bt["chosen"]["Hit@5"][1:],
                                 "baseline_Hit@5": bt["baseline_most_tenders"]["Hit@5"][0],
                                 "n": out["business_to_buyer"]["n"],
                                 "params": out["business_to_buyer"]["chosen_on_2024"]}
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {out['runtime_s']} s -> src/reports/evaluation.md")


def save_partial(out: dict):
    REP.mkdir(exist_ok=True)
    (REP / "evaluation_partial.json").write_text(json.dumps(out, indent=1, default=str),
                                                 encoding="utf-8")


def write_markdown(o: dict):
    L = ["# Ihuza v2: extended evaluation", "",
         "Generated by `src/ihuza/pipeline/evaluate_extended.py`. Profiles 2018-2024, tested once on 2025 "
         "goods tenders; 95% bootstrap intervals over tenders (2,000 resamples). Rankings are "
         "over all candidate suppliers, before the app's relevance filter.", "",
         f"## 2025 test ({o['test_2025']['n_tenders']:,} tenders)", "",
         "| Method | Hit@5 | Hit@10 | MRR | NDCG@5 | Recall@5 | Precision@5 |",
         "|---|---|---|---|---|---|---|"]
    for n, m in o["test_2025"]["metrics"].items():
        L.append(f"| {n} | {fmt(m['Hit@5'])} | {fmt(m['Hit@10'])} | {fmt(m['MRR'], False)} | "
                 f"{fmt(m['NDCG@5'], False)} | {fmt(m['Recall@5'])} | {fmt(m['Precision@5'])} |")
    L += ["", "Paired differences (v2 minus method; interval excluding 0 = a real difference):",
          "", "| Method | Hit@5 | MRR | NDCG@5 |", "|---|---|---|---|"]
    for n, m in o["test_2025"]["paired_v2_minus"].items():
        L.append(f"| {n} | {fmt(m['Hit@5'])} | {fmt(m['MRR'], False)} | "
                 f"{fmt(m['NDCG@5'], False)} |")
    L += ["", "## Groups (2025, v2)", "", "| Group | Tenders | Hit@5 |", "|---|---|---|"]
    for g, m in o["groups_2025"].items():
        L.append(f"| {g} | {m['n_tenders']:,} | {fmt(m['Hit@5'])} |")
    L.append(f"\nTenders whose winners were all new to the records (cold start): "
             f"{100*o['cold_start_share_2025']:.1f}%. 'Emerging' means 0-3 past wins in the "
             f"records, not firm size: the data has no size or SME status.")
    e = o["exposure_2025"]
    L += ["", "## Coverage and exposure (top 5, 2025)", "",
          f"- Distinct suppliers in any top 5: {e['distinct_suppliers_in_top5']:,} "
          f"({100*e['coverage_of_suppliers']:.1f}% of suppliers).",
          f"- Emerging firms: {100*e['share_top5_slots_emerging']:.1f}% of top-5 slots vs "
          f"{100*e['share_suppliers_emerging']:.1f}% of suppliers.",
          f"- Woman-led firms: {100*e['share_top5_slots_woman_led']:.1f}% of top-5 slots vs "
          f"{100*e['share_suppliers_woman_led']:.1f}% of suppliers."]
    lk = o["leakage_check"]
    L += ["", "## Leakage check", "",
          "Profiles are cut by tender start year. Some tenders started by 2024 were awarded in "
          "2025, after the cutoff, and their wins are in the 2024 profiles.", "",
          f"- Training tenders awarded after the cutoff: {lk['training_tenders_awarded_after_cutoff']:,} "
          f"({100*lk['share_of_training_tenders']:.1f}%); wins: "
          f"{lk['training_wins_awarded_after_cutoff']:,} "
          f"({100*lk['share_of_training_wins']:.1f}% of training wins).",
          f"- 2025 test tenders where a winner holds such a win: "
          f"{lk['test_tenders_with_such_a_winner']:,}. Hit@5 there "
          f"{100*(lk['Hit@5_those'] or 0):.1f}% vs {100*lk['Hit@5_others']:.1f}% elsewhere.",
          "  These firms are active incumbents, so this comparison alone does not measure leakage.",
          "- Strict check: profiles rebuilt without any win awarded after 2024, same weights:"]
    st_ = lk["strict_rebuild"]
    L += [f"  Hit@5 {fmt(st_['normal']['Hit@5'])} (as reported) vs "
          f"{fmt(st_['strict_award_date_cut']['Hit@5'])} (strict); paired difference "
          f"{fmt(st_['paired_normal_minus_strict']['Hit@5'])}. MRR "
          f"{fmt(st_['normal']['MRR'], False)} vs {fmt(st_['strict_award_date_cut']['MRR'], False)}."]
    ev = o["emerging_view"]
    L += ["", "## Emerging-supplier view", "",
          "Among recently active firms with 0-3 past wins, after the relevance filter. "
          "Tenders with at least one such winner.", "",
          "| Variant | 2024 Hit@5 (choice) | 2025 Hit@5 | 2025 MRR |", "|---|---|---|---|"]
    for n in ev["validation_2024"]:
        L.append(f"| {n} | {fmt(ev['validation_2024'][n]['Hit@5'])} | "
                 f"{fmt(ev['test_2025'][n]['Hit@5'])} | {fmt(ev['test_2025'][n]['MRR'], False)} |")
    L.append(f"\nChosen on 2024: **{ev['chosen_on_2024']}** "
             f"({ev['test_2025'][ev['chosen_on_2024']]['n_tenders']} test tenders).")
    b = o["business_to_buyer"]
    bt = b["test_2025"]
    L += ["", "## Describe my business (cold start, buyers)", "",
          "Proxy test: the first line of each 2025 tender used as a business description; "
          "a hit when the tender's real buyer is in the top 5. No supplier history used.", "",
          f"- Parameters chosen on 2024: {b['chosen_on_2024']} (2024 Hit@5 "
          f"{100*b['validation_2024_Hit@5']:.1f}% vs baseline {100*b['validation_2024_baseline']:.1f}%).",
          f"- 2025 ({b['n']:,} tenders): {fmt(bt['chosen']['Hit@5'])}; default parameters "
          f"{fmt(bt['default (min 0.10, cat 0.25)']['Hit@5'])}; buyers with most tenders "
          f"{fmt(bt['baseline_most_tenders']['Hit@5'])}; paired difference "
          f"{fmt(bt['paired_chosen_minus_baseline'])}.",
          f"- Buyers shown per description: {bt['chosen']['avg_shown']:.2f} on average (fewer "
          f"than 5 when evidence is thin)."]
    c = o["check_2026"]
    L += ["", f"## 2026 check (deployed profiles 2018-2025, {c['n_tenders']:,} tenders)", "",
          "| Method | Hit@5 | MRR |", "|---|---|---|"]
    for n, m in c["metrics"].items():
        L.append(f"| {n} | {fmt(m['Hit@5'])} | {fmt(m['MRR'], False)} |")
    cb = c["business_to_buyer"]
    L.append(f"\nDescribe my business, 2026: {fmt(cb['Hit@5'])} vs baseline {fmt(cb['baseline'])} "
             f"({cb['n']:,} tenders).")
    (REP / "evaluation.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
