"""Build src/artifacts/ihuza.db (suppliers, buyers, unseen 2026 tenders, feedback, request log).
Existing feedback and logs are kept.

    python -m ihuza.pipeline.build_db
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from ihuza.db import build_db  # noqa: E402

if __name__ == "__main__":
    build_db()
