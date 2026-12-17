"""Assemble a self-contained deployment folder: dist/hf_space/

It holds exactly what the Docker image needs (code, model, database, figure) plus a
README with the Hugging Face Spaces header. Upload the folder's contents to a Docker
Space, or `docker build` it anywhere. No raw data is included.

    python -m ihuza.pipeline.make_space
"""
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "dist" / "hf_space"

FILES = [
    "Dockerfile", ".dockerignore", "requirements-deploy.txt", ".streamlit/config.toml",
    "src/artifacts/ihuza_model.joblib", "src/artifacts/metadata.json", "src/artifacts/ihuza.db",
    "src/artifacts/evidence.joblib",
    "src/reports/fig_hit_at_5.png",
]
DIRS = ["src/ihuza"]

README = """---
title: Ihuza AI
emoji: 🤝
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-sa-4.0
short_description: Match Rwandan suppliers (SMEs) with public buyers
---

# Ihuza AI: connecting Rwandan suppliers and public buyers

*Ihuza* means "to connect" in Kinyarwanda. This app ranks and explains suitable suppliers for a
public tender, and suitable public buyers for a supplier, using Rwanda's open procurement data
(goods tenders 2018-2025). Every suggestion comes with a one-line reason built only from facts in
the data.

- **Tender -> suppliers:** pick an unseen 2026 tender or describe what is needed.
- **Supplier -> buyers:** see which public bodies buy what a firm sells.
- **Results:** on 1,584 unseen 2025 tenders, the real winner is in the top 5 for 34% of tenders
  (popularity baseline: 6%).

**The AI only suggests; a procurement officer decides.** Feedback given here is stored only
until the Space restarts.

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0
(https://data.open-contracting.org/en/publication/145). Non-commercial use; the derived model
and data in this Space are shared under the same licence.

Code and full documentation: https://github.com/Umumasayii/ihuza_ai
"""


def main():
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing {missing}: run train_model.py and build_db.py first")
    if OUT.exists():
        shutil.rmtree(OUT)
    for f in FILES:
        (OUT / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, OUT / f)
    for d in DIRS:
        shutil.copytree(ROOT / d, OUT / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "pipeline"))
    (OUT / "README.md").write_text(README, encoding="utf-8")

    # start the deployed copy with empty feedback and request log
    con = sqlite3.connect(OUT / "src" / "artifacts" / "ihuza.db")
    con.execute("DELETE FROM feedback")
    con.execute("DELETE FROM request_log")
    con.commit()
    con.execute("VACUUM")
    con.close()

    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    n = sum(1 for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {OUT.relative_to(ROOT)}  ({n} files, {total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
