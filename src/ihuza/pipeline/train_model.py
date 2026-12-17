"""Train, evaluate and save the Ihuza ranking model.

    1. Tune: profiles from 2018-2023, pick score weights that maximise MRR on 2024 tenders,
       averaged over full tender texts and short requests (first line only, like a person
       types), so the model works for both.
    2. Test: profiles from 2018-2024, score 2025 tenders once, compare with baselines,
       for full texts and short requests, plus the off-category rate of the top 5.
    3. Save: final model on all history (2018-2025) -> src/artifacts/ihuza_model.joblib
       + src/artifacts/metadata.json (version, weights, metrics).

    python -m ihuza.pipeline.train_model          (run src/ihuza/pipeline/build_data.py first)
"""
import itertools
import json
import sys
import time
from datetime import date
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from ihuza.evaluate import (evaluate, evaluate_buyers, filtered_metrics,  # noqa: E402
                            gate_recall, make_eval_set)
from ihuza.load import read_table  # noqa: E402
from ihuza.profiles import get_profiles, slim  # noqa: E402
from ihuza.rank import HISTORY, IhuzaModel  # noqa: E402

ART = ROOT / "src" / "artifacts"
VERSION = "ihuza-v2"

GRID = {
    "text": [1.0],
    "winsim": [0.0, 0.5, 1.0],
    "cat": [0.0, 0.05, 0.1, 0.25],
    "buyer": [0.0, 0.2, 0.5],
    "bidbuy": [0.0, 0.05, 0.1],
    "pop": [0.0, 0.05, 0.1, 0.2],
    "recent": [0.0, 0.1, 0.3],
}
# Grid above was narrowed after a first pass (src/reports/model_checks.md): category weights
# above 0.25 and multiplying history by relevance both lost real winners on 2024.
# v1 (additive score, no product categories), kept to show what changed
V1_WEIGHTS = {"text": 1.0, "winsim": 0.5, "buyer": 0.05, "bidbuy": 0.02, "pop": 0.05,
              "recent": 0.3}

# Baselines compared on the test year
BASELINES = {
    "Popularity (most past wins)": {"pop": 1.0},
    "Incumbent (past wins with this buyer, then popularity)": {"buyer": 1.0, "pop": 0.01},
    "Ihuza without history (text + categories only)": None,   # tuned relevance, history = 0
}


def tune(es_full, es_short) -> tuple[dict, dict]:
    """Pick weights with the best MRR averaged over full texts and short requests."""
    best, best_w, n = None, None, 0
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        w = dict(zip(keys, combo))
        mf = evaluate(es_full, w, groups=False)["all"]
        ms = evaluate(es_short, w, groups=False)["all"]
        obj = (mf["MRR"] + ms["MRR"]) / 2
        n += 1
        if best is None or obj > best["objective"]:
            best = {"objective": obj, "full": mf, "short": ms}
            best_w = w
    print(f"  tried {n} weight settings; best on 2024: full {fmt(best['full'])} | "
          f"short {fmt(best['short'])}  weights={best_w}")
    return best_w, best


def fmt(m: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in m.items() if k != "n_tenders") + \
        f"  (n={m['n_tenders']})"


def compare(es, weights) -> dict:
    results = {}
    for name, w in BASELINES.items():
        if w is None:
            w = {k: (0.0 if k in HISTORY else v) for k, v in weights.items()}
        results[name] = evaluate(es, w)
    results["Previous model v1 (no categories)"] = evaluate(es, V1_WEIGHTS)
    results["Ihuza v2 (text + categories + history)"] = evaluate(es, weights)
    for name, r in results.items():
        print(f"  {name:58s} {fmt(r['all'])}")
    return results


def main():
    t0 = time.time()
    ART.mkdir(exist_ok=True)

    print("1/3 tuning weights on 2024 (profiles 2018-2023) ...")
    prof23 = get_profiles(2023)
    weights, val_metrics = tune(make_eval_set(prof23, 2024),
                                make_eval_set(prof23, 2024, short=True))

    print("2/3 testing on 2025 (profiles 2018-2024) ...")
    prof24 = get_profiles(2024)
    es_test = make_eval_set(prof24, 2025)
    es_short = make_eval_set(prof24, 2025, short=True)
    print(" full tender text:")
    results = compare(es_test, weights)
    print(" short request (first line only):")
    results_short = compare(es_short, weights)

    sup = read_table("suppliers").set_index("supplier_id")
    buy = read_table("buyers")
    kw = dict(supplier_names=sup.display_name.to_dict(),
              supplier_flags=sup[["is_company", "woman_led"]],
              buyer_names=dict(zip(buy.buyer_id, buy.buyer_name)), version=VERSION)
    test_model = IhuzaModel(prof24, weights, **kw)
    gate = {"full": gate_recall(test_model, es_test), "short": gate_recall(test_model, es_short)}
    print(f"  relevance filter keeps {gate['full']:.1%} (full) / {gate['short']:.1%} (short) "
          f"of known winners")
    # what the app shows (top 5 after the relevance filter); v1 had no filter, so its
    # app view is its plain ranking (results tables above)
    shown = {label: filtered_metrics(test_model, es, weights)
             for label, es in (("full", es_test), ("short", es_short))}
    print(f"  app view with filter: {shown}")
    buyer_eval = evaluate_buyers(test_model, 2025)
    print(f"  supplier -> buyer direction (2025): {buyer_eval}")

    print("3/3 final model on all history (2018-2025) ...")
    final = IhuzaModel(slim(get_profiles(2025)), weights, **kw)   # same rankings, ~half size
    joblib.dump(final, ART / "ihuza_model.joblib", compress=3)
    meta = {
        "model_version": VERSION,
        "trained_on": "Umucyo OCDS goods tenders 2018-2025 (final model)",
        "built": date.today().isoformat(),
        "weights": weights,
        "score_form": "text + winsim + cat + history, then relevance filter (word match and "
                      "product-category overlap) before showing",
        "relevance_filter": {"min_word_match": IhuzaModel.MIN_TEXT,
                             "min_category_overlap": IhuzaModel.MIN_CAT,
                             "winners_kept": gate, "app_view_2025": shown},
        "tuning": {"profiles": "2018-2023", "tuned_on": 2024,
                   "objective": "MRR, mean of full text and short request",
                   "metrics": val_metrics},
        "test": {"profiles": "2018-2024", "tested_on": 2025, "results": results,
                 "results_short_request": results_short,
                 "supplier_to_buyer": buyer_eval},
        "n_suppliers": int(len(final.prof.supplier_ids)),
        "n_candidates_test": int(len(prof24.supplier_ids)),
        "n_buyers": int(len(final.prof.buyer_ids)),
        "data_source": "Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0",
        "disclaimer": "Suggestions only; a procurement officer decides.",
    }
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size = (ART / "ihuza_model.joblib").stat().st_size / 1e6
    print(f"  saved src/artifacts/ihuza_model.joblib ({size:.0f} MB) and metadata.json")
    import write_results
    write_results.main()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
