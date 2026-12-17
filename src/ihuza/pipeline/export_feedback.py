"""Save the feedback collected in the app to src/reports/feedback_log.md (+ CSV).

    python -m ihuza.pipeline.export_feedback                       # local database
    python -m ihuza.pipeline.export_feedback --url https://USER-ihuza-ai.hf.space   # live API

The deployed dashboard serves the API in-process, so for the Space use the CSV download
button in the "Feedback & monitoring" tab and pass it with --csv instead:
    python -m ihuza.pipeline.export_feedback --csv ihuza_feedback.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
OUT_MD = ROOT / "src" / "reports" / "feedback_log.md"
OUT_CSV = ROOT / "src" / "reports" / "feedback_log.csv"
COLS = ["id", "created_at", "kind", "query", "rank", "suggested", "vote", "comment",
        "model_version"]


def load(args) -> pd.DataFrame:
    if args.csv:
        return pd.read_csv(args.csv)
    if args.url:
        import requests
        r = requests.get(args.url.rstrip("/") + "/feedback/export", timeout=30)
        r.raise_for_status()
        return pd.DataFrame(r.json())
    from ihuza import db
    with db.connect() as con:
        return pd.DataFrame(db.export_feedback(con))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="base URL of a running Ihuza API")
    ap.add_argument("--csv", help="CSV downloaded from the dashboard")
    args = ap.parse_args()
    df = load(args)
    if df.empty:
        print("No feedback yet.")
        return
    df = df[[c for c in COLS if c in df.columns]]
    df.to_csv(OUT_CSV, index=False)
    up, down = int((df.vote == 1).sum()), int((df.vote == -1).sum())
    lines = ["# Feedback collected in the app", "",
             f"{len(df)} items: {up} helpful, {down} not helpful "
             f"({up / len(df):.0%} helpful). Comments are shown as written.", "",
             "| # | When | View | Query | Rank | Suggested | Vote | Comment |",
             "|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        vote = "helpful" if r.vote == 1 else "not helpful"
        cell = lambda x: str(x if pd.notna(x) else "").replace("|", "/")[:80]  # noqa: E731
        lines.append(f"| {r.id} | {str(r.created_at)[:16]} | {r.kind} | {cell(r.query)} | "
                     f"{r.rank} | {cell(r.suggested)} | {vote} | {cell(r.comment)} |")
    for kind, g in df.groupby("kind"):
        lines.append(f"\n{kind}: {len(g)} items, {(g.vote == 1).mean():.0%} helpful; "
                     f"helpful share at rank 1-2: "
                     f"{(g[g['rank'] <= 2].vote == 1).mean():.0%}" if (g['rank'] <= 2).any()
                     else f"\n{kind}: {len(g)} items")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(df)} feedback items -> {OUT_MD.relative_to(ROOT)} and "
          f"{OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
