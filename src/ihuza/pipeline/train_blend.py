"""Train, test and save the Ihuza v3 scorer (v2 blended with a logistic regression).

    1. Train: logistic regression on 2023 tenders, profiles 2018-2022, full texts and short
       one-line requests (top 300 candidates per request, label = real winner).
    2. Test once: 2025 (profiles 2018-2024) and 2026 (deployed profiles 2018-2025), with the
       app's relevance filter on, against v2; 95% paired bootstrap intervals.
    3. Save: src/artifacts/blend.joblib (BM25 matrices of the deployed profiles + the trained
       model) and update src/artifacts/metadata.json (v3 figures; v2 kept under "rollback").
       Report: src/reports/blend.md.

The blend share (0.3) and the fix were chosen on 2024 among six alternatives in
notebooks/Model_comparison.ipynb (section 9); this script does not re-select them.

    python -m ihuza.pipeline.train_blend      (needs src/data/processed and the v2 model)
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from ihuza.blend import CAND_CAT, FEATS, KNN, LAM, N_CAND, Blend, build_bm25  # noqa: E402
from ihuza.evaluate import (make_eval_set, metrics_from_ranks, off_category_at_k,  # noqa: E402
                            pair_ranks, short_text)
from ihuza.load import read_table  # noqa: E402
from ihuza.profiles import get_profiles  # noqa: E402
from ihuza.rank import IhuzaModel, combine  # noqa: E402

ART, REP = ROOT / "src" / "artifacts", ROOT / "src" / "reports"
V2_ROW = "Ihuza v2 (text + categories + history)"
V3_ROW = "Ihuza v3 (0.3 x logistic regression + 0.7 x v2)"
VERSION = "ihuza-v3"
B = 2000
RNG = np.random.default_rng(2025)


def keep_mask(f: dict) -> np.ndarray:
    """The app's relevance filter (IhuzaModel.relevant) for a batch of requests."""
    ok = np.maximum(f["text"], f["winsim"]) >= IhuzaModel.MIN_TEXT
    cat = np.broadcast_to(f["cat"], ok.shape)
    has = cat.max(1, keepdims=True) > 0
    return ok & ((cat >= IhuzaModel.MIN_CAT) | ~has)


def request_texts(es, texts: pd.Series, short: bool) -> np.ndarray:
    t = texts.reindex(es.ocids).fillna("")
    return (t.map(short_text) if short else t).to_numpy()


def train(texts: pd.Series, bidders: pd.DataFrame):
    prof = get_profiles(2022)
    tmp = Blend(None, *build_bm25(prof, texts, bidders))
    Xs, ys = [], []
    for short in (False, True):
        es = make_eval_set(prof, 2023, short=short)
        tx = request_texts(es, texts, short)
        Q = prof.vectorizer.transform(tx).tocsr()
        F = tmp.learned_features(prof, Q, tx, es.features)
        rel = F["text"] + F["winsim"] + CAND_CAT * F["cat"]
        cand = np.argpartition(-rel, N_CAND, axis=1)[:, :N_CAND]
        rows = np.repeat(np.arange(cand.shape[0]), N_CAND)
        win = set(zip(es.pairs.t[es.pairs.s >= 0], es.pairs.s[es.pairs.s >= 0]))
        ys.append(np.array([(t, s) in win for t, s in zip(rows, cand.ravel())], dtype=int))
        Xs.append(np.column_stack([F[k][rows, cand.ravel()] for k in FEATS]).astype(np.float32))
        del F
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    est.fit(np.vstack(Xs), np.concatenate(ys))
    n_rows, n_pos = sum(len(y) for y in ys), int(sum(y.sum() for y in ys))
    return est, {"rows": n_rows, "winners": n_pos}


def served_scores(blend, prof, es, tx, weights):
    """v2 and v3 scores as the app ranks them: suppliers hidden by the filter at -1e9."""
    Q = prof.vectorizer.transform(tx).tocsr()
    keep = keep_mask(es.features)
    v3 = blend.score(prof, Q, tx, es.features, weights, keep)
    v2 = combine(es.features, weights)
    return np.where(keep, v2, -1e9), np.where(keep, v3, -1e9), keep


def metrics(score, keep, es) -> tuple[dict, pd.DataFrame]:
    """evaluate()-style results (all + groups) and per-tender Hit@5 / MRR."""
    ranks = pair_ranks(score, es.pairs)
    p = es.pairs
    res = {"all": metrics_from_ranks(ranks, p)}
    if es.on_topic is not None:
        res["all"]["off_category@5"] = off_category_at_k(score, es)
        rows = np.flatnonzero(es.has_codes)
        top = np.argsort(-score[rows], axis=1)[:, :5]
        res["all"]["avg_shown"] = float(np.take_along_axis(keep[rows], top, axis=1).sum(1).mean())
    warm_t = set(p.t[p.s >= 0])
    res["warm (winner seen before)"] = metrics_from_ranks(ranks, p, p.t.isin(warm_t))
    if "woman_led" in p:
        res["woman-led winners"] = metrics_from_ranks(ranks, p, p.woman_led)
    res["emerging winners (0-3 past wins)"] = metrics_from_ranks(ranks, p, p.emerging)
    best = p.assign(rank=ranks).groupby("t")["rank"].min()
    return res, pd.DataFrame({"Hit@5": (best <= 5).astype(float), "MRR": 1 / best})


def paired(a, b) -> list:
    d = np.asarray(a, float) - np.asarray(b, float)
    m = d[RNG.integers(0, len(d), (B, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def compare(v2, v3, keep, es) -> dict:
    r2, p2 = metrics(v2, keep, es)
    r3, p3 = metrics(v3, keep, es)
    return {"v2": r2, "v3": r3,
            "v3_minus_v2": {"Hit@5": paired(p3["Hit@5"], p2["Hit@5"]),
                            "MRR": paired(p3["MRR"], p2["MRR"])}}


def main():
    t0 = time.time()
    texts = read_table("tenders").drop_duplicates("ocid").set_index("ocid").text
    bidders = read_table("bidders")
    model = joblib.load(ART / "ihuza_model.joblib")
    meta = json.loads((ART / "metadata.json").read_text(encoding="utf-8"))
    weights = meta["rollback"]["weights"] if "rollback" in meta else meta["weights"]

    print("1/4 training the logistic regression on 2023 (profiles 2018-2022) ...")
    est, train_info = train(texts, bidders)
    coef = dict(zip(FEATS, np.round(est[-1].coef_[0], 3).tolist()))
    print(f"  {train_info['rows']:,} rows, {train_info['winners']:,} winners; weights {coef}")

    print("2/4 testing once on 2025 (profiles 2018-2024) ...")
    prof24 = get_profiles(2024)
    blend24 = Blend(est, *build_bm25(prof24, texts, bidders))
    test = {}
    for label, short in (("full", False), ("short", True)):
        es = make_eval_set(prof24, 2025, short=short)
        v2, v3, keep = served_scores(blend24, prof24, es, request_texts(es, texts, short), weights)
        test[label] = compare(v2, v3, keep, es)
        small = prof24.n_wins <= 3
        if not short:
            share = {n: small[np.argsort(-s, axis=1)[:, :5]].mean(1) for n, s in (("v2", v2), ("v3", v3))}
            test["emerging_in_top5"] = {"v2": float(share["v2"].mean()),
                                        "v3": float(share["v3"].mean()),
                                        "v3_minus_v2": paired(share["v3"], share["v2"])}
        print(f"  {label}: v2 Hit@5 {test[label]['v2']['all']['Hit@5']:.3f} | "
              f"v3 {test[label]['v3']['all']['Hit@5']:.3f} | diff {test[label]['v3_minus_v2']['Hit@5']}")
        del v2, v3, keep, es
    del blend24

    print("3/4 checking 2026 with the deployed profiles (2018-2025) ...")
    from ihuza.pipeline.evaluate_extended import eval_set_2026, tenders_2026
    prof25 = model.prof
    blend = Blend(est, *build_bm25(prof25, texts, bidders))
    es26 = eval_set_2026(prof25)
    t26 = tenders_2026().set_index("ocid").text
    v2, v3, keep = served_scores(blend, prof25, es26, t26.reindex(es26.ocids).to_numpy(), weights)
    check26 = compare(v2, v3, keep, es26)
    check26["n_tenders"] = int(len(es26.ocids))
    print(f"  2026: v2 Hit@5 {check26['v2']['all']['Hit@5']:.3f} | v3 {check26['v3']['all']['Hit@5']:.3f}")
    del v2, v3, keep

    print("4/4 saving src/artifacts/blend.joblib and metadata.json ...")
    joblib.dump(blend, ART / "blend.joblib", compress=3)
    size = (ART / "blend.joblib").stat().st_size / 1e6
    timing = {}
    queries = ("laptops and printers", "maize flour and beans", "office furniture",
               "fuel diesel", "medical gloves")
    for name, bl in (("v2", None), ("v3", blend)):
        model.blend = bl
        model.rank_suppliers("warm up request", k=5)
        tt = time.perf_counter()
        for q in queries * 2:
            model.rank_suppliers(q, k=5, expand=True)
        timing[name] = round((time.perf_counter() - tt) / (2 * len(queries)) * 1000, 1)
    ms = timing["v3"]

    if "rollback" not in meta:
        meta["rollback"] = {k: meta[k] for k in ("model_version", "weights", "score_form",
                                                 "relevance_filter", "built")}
        meta["rollback"]["deployed_row"] = V2_ROW
    rf = dict(meta["rollback"]["relevance_filter"])
    rf["app_view_2025"] = {lab: {k: test[lab]["v3"]["all"][k] for k in
                                 ("Hit@5", "MRR", "avg_shown", "off_category@5")}
                           for lab in ("full", "short")}
    meta.update({
        "model_version": VERSION,
        "built": date.today().isoformat(),
        "deployed_row": V3_ROW,
        "score_form": "0.3 x logistic regression + 0.7 x v2 score (each scaled 0-1 per request, "
                      "after the relevance filter); v2 = text + winsim + cat + history",
        "relevance_filter": rf,
        "blend": {
            "file": "src/artifacts/blend.joblib", "size_mb": round(size, 1),
            "lr_share": LAM, "candidates_per_request": N_CAND, "knn_tenders": KNN,
            "features": FEATS, "lr_weights_standardised": coef,
            "trained_on": "2023 tenders, profiles 2018-2022, full texts + short requests",
            "training_rows": train_info,
            "chosen_on": "2024, among six fixes (notebooks/Model_comparison.ipynb, section 9)",
            "test_2025": test, "check_2026": check26,
            "ms_per_search": timing,
            "rollback": "set IHUZA_SCORER=v2, or remove src/artifacts/blend.joblib",
        },
    })
    meta["test"]["results"].pop(V3_ROW, None)
    meta["test"]["results"][V3_ROW] = test["full"]["v3"]
    meta["test"].setdefault("results_short_request", {}).pop(V3_ROW, None)
    meta["test"]["results_short_request"][V3_ROW] = test["short"]["v3"]
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_report(meta)
    print(f"  saved blend.joblib ({size:.0f} MB), about {ms:.0f} ms per search; "
          f"done in {time.time() - t0:.0f}s")


def write_report(meta: dict) -> None:
    b = meta["blend"]
    t, c = b["test_2025"], b["check_2026"]

    def pct(x):
        return f"{x:.1%}"

    def ci(v, p=True):
        f = (lambda x: f"{x * 100:+.1f}") if p else (lambda x: f"{x:+.3f}")
        return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"

    rows = []
    for label, name in (("full", "2025, full tender text"), ("short", "2025, one-line request")):
        r = t[label]
        rows.append(f"| {name} | {pct(r['v2']['all']['Hit@5'])} | {pct(r['v3']['all']['Hit@5'])} | "
                    f"{ci(r['v3_minus_v2']['Hit@5'])} | {r['v2']['all']['MRR']:.3f} | "
                    f"{r['v3']['all']['MRR']:.3f} | {pct(r['v2']['all']['off_category@5'])} | "
                    f"{pct(r['v3']['all']['off_category@5'])} |")
    rows.append(f"| 2026 ({c['n_tenders']:,} tenders) | {pct(c['v2']['all']['Hit@5'])} | "
                f"{pct(c['v3']['all']['Hit@5'])} | {ci(c['v3_minus_v2']['Hit@5'])} | "
                f"{c['v2']['all']['MRR']:.3f} | {c['v3']['all']['MRR']:.3f} | - | - |")
    em = t["full"]
    L = ["# Ihuza v3: v2 blended with a logistic regression", "",
         f"Built {meta['built']}. Model version `{meta['model_version']}`; v2 is kept as the "
         f"rollback (`IHUZA_SCORER=v2`).", "",
         "## What changed", "",
         "For tender -> suppliers (standard view), the score is now "
         "**0.3 x logistic regression + 0.7 x v2**, each scaled 0-1 within the request after the "
         "relevance filter. The logistic regression reads v2's seven signals plus k-NN votes "
         "(winners of the 50 most similar past tenders) and a BM25 word match, and re-scores the "
         "300 most relevant suppliers. The emerging-supplier view, supplier -> buyers and "
         "describe-my-business are unchanged.", "",
         "## How it was chosen (no peeking at the test years)", "",
         "- Logistic regression trained on 2023 tenders (profiles 2018-2022), full texts and "
         "short requests.",
         "- Six fixes for its wrong-trade rate compared on 2024; the blend share 0.3 was chosen "
         "there (notebooks/Model_comparison.ipynb, section 9).",
         "- 2025 and 2026 used once, below. Hit@5 = real winner in the top 5, with the app's "
         "relevance filter on; intervals are 95% paired bootstrap (2,000 resamples).", "",
         "## Results", "",
         "| Test | v2 Hit@5 | v3 Hit@5 | v3 - v2 (points) | v2 MRR | v3 MRR | v2 wrong trade | v3 wrong trade |",
         "|---|---|---|---|---|---|---|---|", *rows, "",
         "## Emerging suppliers (0-3 past wins)", "",
         f"- Tenders won by an emerging firm, Hit@5: v2 "
         f"{pct(em['v2']['emerging winners (0-3 past wins)']['Hit@5'])}, v3 "
         f"{pct(em['v3']['emerging winners (0-3 past wins)']['Hit@5'])}.",
         f"- Emerging firms among the top-5 suggestions: v2 {pct(t['emerging_in_top5']['v2'])}, "
         f"v3 {pct(t['emerging_in_top5']['v3'])} (difference "
         f"{ci(t['emerging_in_top5']['v3_minus_v2'])} points). This is the one check v3 did not "
         "pass: it shows slightly fewer emerging firms in the main list. The separate "
         "emerging-supplier view is not affected.", "",
         "## Cost", "",
         f"- Extra file: `src/artifacts/blend.joblib`, {b['size_mb']:.0f} MB.",
         f"- Full search with explanations, on the build computer: about "
         f"{b['ms_per_search']['v3']:.0f} ms (v2: {b['ms_per_search']['v2']:.0f} ms).", "",
         "Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0. "
         "Suggestions only; a procurement officer decides."]
    REP.mkdir(exist_ok=True)
    (REP / "blend.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
