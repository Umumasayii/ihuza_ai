"""Out-of-time check: the final (deployed) model on 2026 goods tenders it has never seen.

The deployed model is built on 2018-2025. Tenders of 2026 that already have a winner are
a second, fresh test, using exactly what the app uses. It also lists good demo examples.

    python -m ihuza.pipeline.check_2026   -> src/reports/check_2026.md + src/reports/check_2026.json
"""
import json
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from ihuza.evaluate import metrics_from_ranks, pair_ranks  # noqa: E402
from ihuza.load import clean_text  # noqa: E402
from ihuza.rank import combine, tender_features  # noqa: E402

MAIN = "Ihuza v2 (text + categories + history)"
V1_WEIGHTS = {"text": 1.0, "winsim": 0.5, "buyer": 0.05, "bidbuy": 0.02, "pop": 0.05,
              "recent": 0.3}

MODEL = ROOT / "src" / "artifacts" / "ihuza_model.joblib"
DB = ROOT / "src" / "artifacts" / "ihuza.db"
OUT_MD = ROOT / "src" / "reports" / "check_2026.md"
OUT_JSON = ROOT / "src" / "reports" / "check_2026.json"


def main():
    model = joblib.load(MODEL)
    prof = model.prof
    with sqlite3.connect(DB) as con:
        op = pd.read_sql("SELECT ocid, start_date, buyer_id, buyer_name, title, text, winner_ids "
                         "FROM open_tenders WHERE winner_ids != ''", con)
    op = op.reset_index(drop=True)

    sidx = {s: i for i, s in enumerate(prof.supplier_ids)}
    bidx = {b: i for i, b in enumerate(prof.buyer_ids)}
    pairs = (op.assign(w=op.winner_ids.str.split(","))[["w"]].explode("w")
             .reset_index().rename(columns={"index": "t"}).drop_duplicates())
    pairs["s"] = pairs.w.map(sidx).fillna(-1).astype(int)
    wl = model.supplier_flags.woman_led.reindex(prof.supplier_ids).fillna(False).to_numpy().astype(bool)
    pairs["woman_led"] = [bool(wl[s]) if s >= 0 else False for s in pairs.s]
    n_wins = np.asarray(prof.n_wins)
    pairs["emerging"] = [(s < 0) or (n_wins[s] <= 3) for s in pairs.s]

    Q = prof.vectorizer.transform(op.text.map(clean_text)).tocsr().astype(np.float32)
    b = op.buyer_id.map(bidx).fillna(-1).astype(int).to_numpy()
    f = tender_features(prof, Q, b)
    w = model.weights
    methods = {
        "Popularity (most past wins)": {"pop": 1.0},
        "Incumbent (past wins with this buyer, then popularity)": {"buyer": 1.0, "pop": 0.01},
        "Ihuza without history (text + categories only)":
            {k: v for k, v in w.items() if k in ("text", "winsim", "cat")},
        "Previous model v1 (no categories)": V1_WEIGHTS,
        MAIN: w,
    }
    results, ihuza_ranks = {}, None
    for name, wt in methods.items():
        r = pair_ranks(combine(f, wt), pairs)
        warm_t = set(pairs.t[pairs.s >= 0])
        results[name] = {"all": metrics_from_ranks(r, pairs),
                         "warm (winner seen before)": metrics_from_ranks(r, pairs,
                                                                         pairs.t.isin(warm_t)),
                         "woman-led winners": metrics_from_ranks(r, pairs, pairs.woman_led),
                         "emerging winners (0-3 past wins)":
                             metrics_from_ranks(r, pairs, pairs.emerging)}
        if name == MAIN:
            ihuza_ranks = r
    cold = 1 - len(set(pairs.t[pairs.s >= 0])) / len(op)

    # demo candidates: winner ranked 1-2 by Ihuza, readable title, winner has a name
    best = pairs.assign(rank=ihuza_ranks).sort_values("rank").drop_duplicates("t")
    names = model.supplier_names
    demo = []
    for row in best[best["rank"] <= 2].itertuples():
        t = op.iloc[row.t]
        title = t.title.strip()
        if not (25 <= len(title) <= 110) or title.upper() == title and len(title) > 60:
            continue
        demo.append({"ocid": t.ocid, "buyer": t.buyer_name, "title": title,
                     "winner": names.get(row.w, row.w), "rank": float(row.rank)})
    out = {"n_tenders": len(op), "cold_start_share": cold, "results": results,
           "demo_candidates": demo[:25]}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    def pct(x):
        return f"{100 * x:.1f}%"
    lines = ["# Out-of-time check on 2026 tenders",
             "",
             f"The deployed model (history 2018-2025, weights tuned on 2024) ranks the real "
             f"winner of **{len(op):,} goods tenders from 2026** that already have a winner. "
             f"None of them was used to build or tune the model. {pct(cold)} were won only by "
             f"firms never seen before 2026 (counted as misses).",
             "",
             "| Method | Hit@5 | Hit@10 | MRR |", "|---|---|---|---|"]
    for n, r in results.items():
        a = r["all"]
        lines.append(f"| {n} | {pct(a['Hit@5'])} | {pct(a['Hit@10'])} | {a['MRR']:.3f} |")
    lines += ["", "Hit@5 by group:", "",
              "| Group | Tenders | " + " | ".join(methods) + " |",
              "|---|---|" + "---|" * len(methods)]
    for g in results[MAIN]:
        lines.append(f"| {g} | {results[MAIN][g]['n_tenders']:,} | " +
                     " | ".join(pct(results[n][g]["Hit@5"]) for n in methods) + " |")
    lines += ["", "2026 is a partial year: some tenders are still being awarded.", "",
              "Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, "
              "CC BY-NC-SA 4.0."]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    a = results[MAIN]["all"]
    print(f"2026: {len(op)} tenders, cold start {pct(cold)}")
    for n, r in results.items():
        print(f"  {n:60s} Hit@5 {pct(r['all']['Hit@5'])}  MRR {r['all']['MRR']:.3f}")
    print(f"  demo candidates: {len(demo)}")
    for d in demo[:25]:
        print(f"   #{d['rank']:.0f} | {d['buyer'][:35]:35s} | {d['title'][:70]:70s} | {d['winner'][:30]}")


if __name__ == "__main__":
    main()
