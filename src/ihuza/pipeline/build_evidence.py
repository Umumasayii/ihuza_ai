"""Build src/artifacts/evidence.joblib: per past tender its year, start date and short title, and
which suppliers took part, aligned to the saved model's tender rows. Used to show the real
past tenders behind each suggestion (src/ihuza/evidence.py). No contact data.

    python -m ihuza.pipeline.build_evidence        (after build_data.py and train_model.py)
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from ihuza.evidence import build_evidence  # noqa: E402
from ihuza.load import CSV_DIR, read_table  # noqa: E402


def tender_dates() -> pd.Series:
    m = pd.read_csv(CSV_DIR / "main.csv", usecols=["ocid", "tender_tenderPeriod_startDate"],
                    dtype=str)
    return m.drop_duplicates("ocid").set_index("ocid").tender_tenderPeriod_startDate


def main():
    model = joblib.load(ROOT / "src" / "artifacts" / "ihuza_model.joblib")
    ev = build_evidence(model.prof, read_table("tenders"), read_table("bidders"), tender_dates())
    out = ROOT / "src" / "artifacts" / "evidence.joblib"
    joblib.dump(ev, out, compress=3)
    print(f"  {len(ev.tender_ids):,} tenders, {ev.B_bid.nnz:,} bids -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
