"""Build artifacts/ihuza.db (suppliers, buyers, unseen 2026 tenders, feedback, request log).
Existing feedback and logs are kept.

    python scripts/build_db.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ihuza.db import build_db  # noqa: E402

if __name__ == "__main__":
    build_db()
