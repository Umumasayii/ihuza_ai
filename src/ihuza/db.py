"""SQLite store for the app: what the API shows (suppliers, buyers, open tenders) and what
users send back (feedback), plus a request log for monitoring.

    open_tenders = goods tenders that opened in 2026. The model was built on 2018-2025, so
    these are genuinely unseen. Actual winners (where already awarded) are kept only so a
    demo can check a suggestion afterwards; they are never used for ranking.

Build:  python scripts/build_db.py      (after build_data.py)
No personal contact data is stored. Feedback holds IDs, a vote and an optional short comment.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.environ.get("IHUZA_DB", ROOT / "artifacts" / "ihuza.db"))
OPEN_YEAR = 2026

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('tender', 'supplier')),
    query_id      TEXT NOT NULL,          -- tender ocid / free-text hash, or supplier_id
    suggested_id  TEXT NOT NULL,          -- the supplier_id or buyer_id that was suggested
    rank          INTEGER NOT NULL,
    vote          INTEGER NOT NULL CHECK (vote IN (-1, 1)),
    comment       TEXT,
    model_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS request_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    endpoint      TEXT NOT NULL,
    status        INTEGER NOT NULL,
    ms            REAL NOT NULL,
    model_version TEXT
);
"""


@contextmanager
def connect(path: Path | None = None):
    con = sqlite3.connect(path or DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- build
def build_db(path: Path | None = None) -> Path:
    from ihuza.load import CSV_DIR, load_tenders, read_table

    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".building")
    tmp.unlink(missing_ok=True)

    sup = read_table("suppliers")
    buy = read_table("buyers")
    print(f"  loading {OPEN_YEAR} goods tenders from raw data ...")
    op = load_tenders(years=[OPEN_YEAR],
                      extra_cols=("tender_description", "tender_tenderPeriod_startDate"))
    op = op[op.text.str.len() > 0].rename(columns={
        "tender_description": "title", "tender_tenderPeriod_startDate": "start_date"})
    op["title"] = op.title.fillna("").str.replace(r"\s+", " ", regex=True).str.strip().str[:200]
    op.loc[op.title == "", "title"] = op.text.str[:120]
    aw = pd.read_csv(CSV_DIR / "awards_suppliers.csv", usecols=["id", "main_ocid"], dtype=str)
    aw = aw[aw.main_ocid.isin(set(op.ocid))].drop_duplicates()
    op["winner_ids"] = op.ocid.map(aw.groupby("main_ocid").id.agg(",".join)).fillna("")

    with connect(tmp) as con:
        con.executescript(SCHEMA)
        sup.to_sql("suppliers", con, index=False)
        buy.to_sql("buyers", con, index=False)
        op[["ocid", "start_date", "buyer_id", "buyer_name", "title", "text", "winner_ids"]] \
            .to_sql("open_tenders", con, index=False)
        con.executescript("""
            CREATE UNIQUE INDEX ix_sup ON suppliers(supplier_id);
            CREATE INDEX ix_sup_name ON suppliers(clean_name);
            CREATE UNIQUE INDEX ix_buy ON buyers(buyer_id);
            CREATE UNIQUE INDEX ix_open ON open_tenders(ocid);
        """)
    # keep feedback and logs from an existing database
    if path.exists():
        with connect(tmp) as con:
            con.execute("ATTACH DATABASE ? AS old", (str(path),))
            for t in ("feedback", "request_log"):
                try:
                    con.execute(f"INSERT INTO {t} SELECT * FROM old.{t}")
                except sqlite3.OperationalError:
                    pass
            con.commit()
            con.execute("DETACH DATABASE old")
        path.unlink()
    tmp.rename(path)
    print(f"  {len(sup):,} suppliers, {len(buy):,} buyers, {len(op):,} open {OPEN_YEAR} tenders "
          f"({(op.winner_ids != '').sum():,} already awarded) -> {path}")
    return path


# ---------------------------------------------------------------- queries
def search_suppliers(con, q: str = "", limit: int = 20) -> list[dict]:
    like = f"%{q.strip().upper()}%"
    rows = con.execute(
        "SELECT supplier_id, display_name, is_company, woman_led, n_bids, n_wins, last_year "
        "FROM suppliers WHERE clean_name LIKE ? OR UPPER(display_name) LIKE ? "
        "ORDER BY n_wins DESC, n_bids DESC LIMIT ?", (like, like, limit)).fetchall()
    return [dict(r) for r in rows]


def get_supplier(con, supplier_id: str) -> dict | None:
    r = con.execute("SELECT * FROM suppliers WHERE supplier_id = ?", (supplier_id,)).fetchone()
    return dict(r) if r else None


def get_descriptions(con, supplier_ids: list[str]) -> dict:
    if not supplier_ids:
        return {}
    try:
        rows = con.execute(
            f"SELECT supplier_id, description FROM suppliers WHERE supplier_id IN "
            f"({','.join('?' * len(supplier_ids))})", supplier_ids).fetchall()
    except sqlite3.OperationalError:          # database built before descriptions existed
        return {}
    return {r[0]: r[1] for r in rows if r[1]}


def search_buyers(con, q: str = "", limit: int = 20) -> list[dict]:
    rows = con.execute("SELECT * FROM buyers WHERE UPPER(buyer_name) LIKE ? "
                       "ORDER BY n_tenders DESC LIMIT ?",
                       (f"%{q.strip().upper()}%", limit)).fetchall()
    return [dict(r) for r in rows]


def search_open_tenders(con, q: str = "", limit: int = 20) -> list[dict]:
    like = f"%{q.strip().lower()}%"
    rows = con.execute(
        "SELECT ocid, start_date, buyer_id, buyer_name, title, winner_ids != '' AS awarded "
        "FROM open_tenders "
        "WHERE LOWER(title) LIKE ? OR LOWER(buyer_name) LIKE ? OR text LIKE ? "
        "ORDER BY (winner_ids != '') DESC, start_date DESC LIMIT ?",
        (like, like, like, limit)).fetchall()
    return [dict(r) for r in rows]


def get_open_tender(con, ocid: str) -> dict | None:
    r = con.execute("SELECT * FROM open_tenders WHERE ocid = ?", (ocid,)).fetchone()
    return dict(r) if r else None


def add_feedback(con, kind, query_id, suggested_id, rank, vote, comment, model_version) -> int:
    cur = con.execute(
        "INSERT INTO feedback (created_at, kind, query_id, suggested_id, rank, vote, comment, "
        "model_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (now(), kind, query_id, suggested_id, rank, vote, comment, model_version))
    return int(cur.lastrowid)


def feedback_summary(con) -> dict:
    r = con.execute("SELECT COUNT(*) n, SUM(vote = 1) up, SUM(vote = -1) down FROM feedback") \
           .fetchone()
    by_kind = con.execute("SELECT kind, COUNT(*) n, AVG(vote = 1) share_up FROM feedback "
                          "GROUP BY kind").fetchall()
    recent = con.execute("SELECT created_at, kind, rank, vote, comment FROM feedback "
                         "WHERE comment IS NOT NULL AND comment != '' "
                         "ORDER BY id DESC LIMIT 10").fetchall()
    return {"total": r["n"] or 0, "helpful": r["up"] or 0, "not_helpful": r["down"] or 0,
            "by_kind": [dict(x) for x in by_kind], "recent_comments": [dict(x) for x in recent]}


def export_feedback(con) -> list[dict]:
    """All feedback, oldest first, with readable names. No personal data is stored."""
    rows = con.execute("""
        SELECT f.id, f.created_at, f.kind, f.rank, f.vote, f.comment, f.model_version,
               f.query_id,
               CASE WHEN f.kind = 'tender' THEN COALESCE(t.title, 'free-text request')
                    ELSE s2.display_name END AS query,
               f.suggested_id,
               CASE WHEN f.kind = 'tender' THEN s.display_name ELSE b.buyer_name END
                    AS suggested
        FROM feedback f
        LEFT JOIN open_tenders t ON f.kind = 'tender' AND t.ocid = f.query_id
        LEFT JOIN suppliers s   ON f.kind = 'tender' AND s.supplier_id = f.suggested_id
        LEFT JOIN suppliers s2  ON f.kind = 'supplier' AND s2.supplier_id = f.query_id
        LEFT JOIN buyers b      ON f.kind = 'supplier' AND b.buyer_id = f.suggested_id
        ORDER BY f.id""").fetchall()
    return [dict(r) for r in rows]


def log_request(con, endpoint: str, status: int, ms: float, model_version: str | None) -> None:
    con.execute("INSERT INTO request_log (ts, endpoint, status, ms, model_version) "
                "VALUES (?, ?, ?, ?, ?)", (now(), endpoint, status, round(ms, 1), model_version))


def request_stats(con) -> list[dict]:
    rows = con.execute(
        "SELECT endpoint, COUNT(*) n, ROUND(AVG(ms), 1) avg_ms, MAX(ms) max_ms, "
        "SUM(status >= 400) errors FROM request_log GROUP BY endpoint ORDER BY n DESC").fetchall()
    return [dict(r) for r in rows]
