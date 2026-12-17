"""Run the whole data phase: raw CSVs -> src/data/processed/*.parquet -> src/reports/data_summary.md.

    python -m ihuza.pipeline.build_data
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from ihuza import data_report, load, profiles  # noqa: E402

t0 = time.time()
print("1/4 tenders, winners, bidders, split ...")
load.build()
print("2/4 suppliers, buyers ...")
profiles.build_tables()
print("3/4 TF-IDF profiles (up to 2023 for tuning, 2024 for testing, 2025 for the app) ...")
for cy in (2023, 2024, 2025):
    p = profiles.get_profiles(cy, rebuild=True)
    print(f"  cutoff {cy}: {len(p.tender_ids):,} tenders, {len(p.supplier_ids):,} suppliers, "
          f"vocab {len(p.vectorizer.vocabulary_):,}")
print("4/4 summary ...")
print(data_report.write_report())
print(f"done in {time.time() - t0:.0f}s")
