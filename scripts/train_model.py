"""Train, evaluate and save the Ihuza ranking model.

    1. Tune: profiles from 2018-2023, pick score weights that maximise MRR on 2024 tenders.
    2. Test: profiles from 2018-2024, score 2025 tenders once, compare with baselines.
    3. Save: final model on all history (2018-2025) -> artifacts/ihuza_model.joblib
       + artifacts/metadata.json (version, weights, metrics).

    python scripts/train_model.py          (run scripts/build_data.py first)
"""
import itertools
import json
import sys
import time
from datetime import date
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ihuza.evaluate import evaluate, evaluate_buyers, make_eval_set  # noqa: E402
from ihuza.load import read_table  # noqa: E402
from ihuza.profiles import get_profiles, slim  # noqa: E402
from ihuza.rank import IhuzaModel  # noqa: E402

ART = ROOT / "artifacts"
VERSION = "ihuza-v1"

GRID = {
    "text": [1.0],
    "winsim": [0.0, 0.5, 1.0],
    "buyer": [0.0, 0.05, 0.1, 0.2, 0.4],
    "bidbuy": [0.0, 0.02, 0.05, 0.1],
    "pop": [0.0, 0.02, 0.05, 0.1],
    "recent": [0.0, 0.05, 0.1, 0.2, 0.3],
}

# Baselines compared on the test year
BASELINES = {
    "Popularity (most past wins)": {"pop": 1.0},
    "Incumbent (past wins with this buyer, then popularity)": {"buyer": 1.0, "pop": 0.01},
    "Ihuza without history (text similarity only)": None,   # tuned text weights, history = 0
}
HISTORY = ("buyer", "bidbuy", "pop", "recent")


def tune(es) -> tuple[dict, dict]:
    best, best_w, n = None, None, 0
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        w = dict(zip(keys, combo))
        m = evaluate(es, w, groups=False)["all"]
        n += 1
        if best is None or m["MRR"] > best["MRR"]:
            best, best_w = m, w
    print(f"  tried {n} weight settings; best on 2024: {fmt(best)}  weights={best_w}")
    return best_w, best


def fmt(m: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in m.items() if k != "n_tenders") + \
        f"  (n={m['n_tenders']})"


def main():
    t0 = time.time()
    ART.mkdir(exist_ok=True)

    print("1/3 tuning weights on 2024 (profiles 2018-2023) ...")
    es_val = make_eval_set(get_profiles(2023), 2024)
    weights, val_metrics = tune(es_val)

    print("2/3 testing on 2025 (profiles 2018-2024) ...")
    prof24 = get_profiles(2024)
    es_test = make_eval_set(prof24, 2025)
    results = {}
    for name, w in BASELINES.items():
        if w is None:
            w = {k: (0.0 if k in HISTORY else v) for k, v in weights.items()}
        results[name] = evaluate(es_test, w)
    results["Ihuza (text + history)"] = evaluate(es_test, weights)
    for name, r in results.items():
        print(f"  {name:58s} {fmt(r['all'])}")

    sup = read_table("suppliers").set_index("supplier_id")
    buy = read_table("buyers")
    kw = dict(supplier_names=sup.display_name.to_dict(),
              supplier_flags=sup[["is_company", "woman_led"]],
              buyer_names=dict(zip(buy.buyer_id, buy.buyer_name)), version=VERSION)
    test_model = IhuzaModel(prof24, weights, **kw)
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
        "tuning": {"profiles": "2018-2023", "tuned_on": 2024, "objective": "MRR",
                   "metrics": val_metrics},
        "test": {"profiles": "2018-2024", "tested_on": 2025, "results": results,
                 "supplier_to_buyer": buyer_eval},
        "n_suppliers": int(len(final.prof.supplier_ids)),
        "n_candidates_test": int(len(prof24.supplier_ids)),
        "n_buyers": int(len(final.prof.buyer_ids)),
        "data_source": "Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0",
        "disclaimer": "Suggestions only; a procurement officer decides.",
    }
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size = (ART / "ihuza_model.joblib").stat().st_size / 1e6
    print(f"  saved artifacts/ihuza_model.joblib ({size:.0f} MB) and metadata.json")
    import write_results
    write_results.main()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
