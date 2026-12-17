"""Two SQLite files:

  src/artifacts/ihuza.db   REFERENCE data, shipped with the app (read-only at run time):
                       suppliers, buyers and the 2026 goods tenders (`open_tenders`, a
                       historical table name: it holds every 2026 goods tender, with its
                       status and deadline as published, not only open ones). The model was
                       built on 2018-2025, so these tenders are unseen. Real winners (where
                       awarded) are kept only to check a suggestion; never used for ranking.
  feedback.db          RUNTIME data, never shipped: users' feedback and the request log.
                       Default src/data/runtime/feedback.db (git-ignored); set IHUZA_FEEDBACK_DB.

Privacy: no contact data is stored. Suppliers that look like individual persons (name rule,
is_company = 0) have their names withheld in the shipped database and are not searchable by
name. Feedback holds IDs, a vote and an optional short comment.

Build:  python -m ihuza.pipeline.build_db      (after build_data.py)
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.environ.get("IHUZA_DB", ROOT / "src" / "artifacts" / "ihuza.db"))
FEEDBACK_DB_PATH = Path(os.environ.get("IHUZA_FEEDBACK_DB",
                                       ROOT / "src" / "data" / "runtime" / "feedback.db"))
OPEN_YEAR = 2026
WITHHELD = "Individual supplier (name withheld)"

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('tender', 'supplier', 'business')),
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
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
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
    # privacy: withhold names of suppliers that look like individual persons
    person = ~sup.is_company.astype(bool)
    sup.loc[person, "display_name"] = WITHHELD
    sup.loc[person, "clean_name"] = ""
    print(f"  loading {OPEN_YEAR} goods tenders from raw data ...")
    op = load_tenders(years=[OPEN_YEAR],
                      extra_cols=("tender_description", "tender_tenderPeriod_startDate",
                                  "tender_tenderPeriod_endDate", "tender_status"))
    op = op[op.text.str.len() > 0].rename(columns={
        "tender_description": "title", "tender_tenderPeriod_startDate": "start_date",
        "tender_tenderPeriod_endDate": "end_date"})
    op["title"] = op.title.fillna("").str.replace(r"\s+", " ", regex=True).str.strip().str[:200]
    op.loc[op.title == "", "title"] = op.text.str[:120]
    aw = pd.read_csv(CSV_DIR / "awards_suppliers.csv", usecols=["id", "main_ocid"], dtype=str)
    aw = aw[aw.main_ocid.isin(set(op.ocid))].drop_duplicates()
    op["winner_ids"] = op.ocid.map(aw.groupby("main_ocid").id.agg(",".join)).fillna("")

    with connect(tmp) as con:
        sup.to_sql("suppliers", con, index=False)
        buy.to_sql("buyers", con, index=False)
        op[["ocid", "start_date", "end_date", "tender_status", "buyer_id", "buyer_name",
            "title", "text", "winner_ids"]].to_sql("open_tenders", con, index=False)
        con.executescript("""
            CREATE UNIQUE INDEX ix_sup ON suppliers(supplier_id);
            CREATE INDEX ix_sup_name ON suppliers(clean_name);
            CREATE UNIQUE INDEX ix_buy ON buyers(buyer_id);
            CREATE UNIQUE INDEX ix_open ON open_tenders(ocid);
        """)
    # feedback and logs no longer live in the shipped database: move any old rows out
    if path.exists():
        with connect(FEEDBACK_DB_PATH) as fcon:
            fcon.executescript(SCHEMA)
            fcon.execute("ATTACH DATABASE ? AS old", (str(path),))
            for t in ("feedback", "request_log"):
                try:
                    fcon.execute(f"INSERT INTO {t} SELECT * FROM old.{t}")
                except sqlite3.OperationalError:
                    pass
            fcon.commit()
            fcon.execute("DETACH DATABASE old")
        path.unlink()
    tmp.rename(path)
    print(f"  {len(sup):,} suppliers ({int(person.sum())} names withheld), {len(buy):,} buyers, "
          f"{len(op):,} {OPEN_YEAR} tenders ({(op.winner_ids != '').sum():,} awarded) -> {path}")
    return path


# ---------------------------------------------------------------- queries
def search_suppliers(con, q: str = "", limit: int = 20) -> list[dict]:
    like = f"%{q.strip().upper()}%"
    rows = con.execute(
        "SELECT supplier_id, display_name, is_company, woman_led, n_bids, n_wins, last_year "
        "FROM suppliers WHERE is_company = 1 AND (clean_name LIKE ? OR UPPER(display_name) LIKE ?) "
        "ORDER BY n_wins DESC, n_bids DESC LIMIT ?", (like, like, limit)).fetchall()
    return [dict(r) for r in rows]


def get_supplier(con, supplier_id: str) -> dict | None:
    r = con.execute("SELECT * FROM suppliers WHERE supplier_id = ?", (supplier_id,)).fetchone()
    return dict(r) if r else None


def get_names(con, supplier_ids: list[str]) -> dict:
    """Display names as shipped (individuals' names withheld)."""
    if not supplier_ids:
        return {}
    rows = con.execute(f"SELECT supplier_id, display_name FROM suppliers WHERE supplier_id IN "
                       f"({','.join('?' * len(supplier_ids))})", supplier_ids).fetchall()
    return {r[0]: r[1] for r in rows}


def tender_status(row: dict, today: str | None = None) -> str:
    """Plain status of a 2026 tender as published in the data release. 'open' only when the
    release lists it as active AND its bid deadline has not passed."""
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if row.get("winner_ids"):
        return "awarded"
    st, end = (row.get("tender_status") or "").lower(), (row.get("end_date") or "")[:10]
    if st == "cancelled":
        return "cancelled"
    if st == "active" and end and end >= today:
        return "open"
    if st == "active":
        return "deadline passed, no award published"
    return "no award published"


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


def overview(con, recent_from: int = 2024, top: int = 10) -> dict:
    """Market overview for the dashboard: counts only, no names of individual suppliers.

    'Active' suppliers took part in a tender in `recent_from` or later; 'emerging' are active
    suppliers with 0-3 past wins (the same definition as the Emerging-suppliers view)."""
    s = con.execute(
        "SELECT COUNT(*), SUM(woman_led), SUM(n_wins > 0), SUM(last_year >= ?), "
        "SUM(last_year >= ? AND n_wins <= 3) FROM suppliers", (recent_from, recent_from)
    ).fetchone()
    top_buyers = [dict(r) for r in con.execute(
        "SELECT buyer_name AS name, n_tenders FROM buyers ORDER BY n_tenders DESC LIMIT ?",
        (top,))]
    t26 = [dict(r) for r in con.execute(
        "SELECT start_date, end_date, tender_status, buyer_name, winner_ids FROM open_tenders")]
    by_status: dict[str, int] = {}
    by_month: dict[str, int] = {}
    by_buyer: dict[str, int] = {}
    for t in t26:
        st = tender_status(t)
        by_status[st] = by_status.get(st, 0) + 1
        m = (t.get("start_date") or "")[:7]
        if m:
            by_month[m] = by_month.get(m, 0) + 1
        by_buyer[t["buyer_name"]] = by_buyer.get(t["buyer_name"], 0) + 1
    return {
        "suppliers": {"total": s[0], "woman_led": int(s[1] or 0), "with_wins": int(s[2] or 0),
                      "active_recent": int(s[3] or 0), "emerging_active": int(s[4] or 0),
                      "recent_from": recent_from},
        "top_buyers": top_buyers,
        "tenders_2026": {
            "total": len(t26),
            "by_status": [{"status": k, "n": v} for k, v in
                          sorted(by_status.items(), key=lambda kv: -kv[1])],
            "by_month": [{"month": k, "n": v} for k, v in sorted(by_month.items())],
            "top_buyers": [{"name": k, "n": v} for k, v in
                           sorted(by_buyer.items(), key=lambda kv: -kv[1])[:top]],
        },
    }


def all_open_tenders(con) -> list[dict]:
    """Every 2026 goods tender with its text and published status (for matching)."""
    out = []
    for r in con.execute("SELECT ocid, start_date, end_date, tender_status, buyer_id, "
                         "buyer_name, title, text, winner_ids FROM open_tenders"):
        d = dict(r)
        d["status"] = tender_status(d)
        d.pop("winner_ids", None)
        out.append(d)
    return out


def search_open_tenders(con, q: str = "", limit: int = 20) -> list[dict]:
    """2026 goods tenders matching q, with their published status (see tender_status)."""
    like = f"%{q.strip().lower()}%"
    try:
        rows = con.execute(
            "SELECT ocid, start_date, end_date, tender_status, buyer_id, buyer_name, title, "
            "winner_ids FROM open_tenders "
            "WHERE LOWER(title) LIKE ? OR LOWER(buyer_name) LIKE ? OR text LIKE ? "
            "ORDER BY (winner_ids != '') DESC, start_date DESC LIMIT ?",
            (like, like, like, limit)).fetchall()
    except sqlite3.OperationalError:          # database built before status columns existed
        rows = con.execute(
            "SELECT ocid, start_date, buyer_id, buyer_name, title, winner_ids FROM open_tenders "
            "WHERE LOWER(title) LIKE ? OR LOWER(buyer_name) LIKE ? OR text LIKE ? "
            "ORDER BY (winner_ids != '') DESC, start_date DESC LIMIT ?",
            (like, like, like, limit)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["status"] = tender_status(d)
        d["awarded"] = d["status"] == "awarded"
        d.pop("winner_ids", None)
        out.append(d)
    return out


def get_open_tender(con, ocid: str) -> dict | None:
    r = con.execute("SELECT * FROM open_tenders WHERE ocid = ?", (ocid,)).fetchone()
    return dict(r) if r else None


def add_feedback(con, kind, query_id, suggested_id, rank, vote, comment, model_version) -> int:
    cur = con.execute(
        "INSERT INTO feedback (created_at, kind, query_id, suggested_id, rank, vote, comment, "
        "model_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (now(), kind, query_id, suggested_id, rank, vote, comment, model_version))
    return int(cur.lastrowid)


def feedback_summary(con, include_comments: bool = False) -> dict:
    """Counts for everyone; the free-text comments only for administrators."""
    r = con.execute("SELECT COUNT(*) n, SUM(vote = 1) up, SUM(vote = -1) down FROM feedback") \
           .fetchone()
    by_kind = con.execute("SELECT kind, COUNT(*) n, AVG(vote = 1) share_up FROM feedback "
                          "GROUP BY kind").fetchall()
    recent = con.execute("SELECT created_at, kind, rank, vote, comment FROM feedback "
                         "WHERE comment IS NOT NULL AND comment != '' "
                         "ORDER BY id DESC LIMIT 10").fetchall()
    return {"total": r["n"] or 0, "helpful": r["up"] or 0, "not_helpful": r["down"] or 0,
            "by_kind": [dict(x) for x in by_kind],
            "recent_comments": [dict(x) for x in recent] if include_comments else []}


def export_feedback(fcon, ref_path: Path | None = None) -> list[dict]:
    """All feedback, oldest first, with readable names looked up in the reference database.
    No personal data is stored."""
    fcon.execute("ATTACH DATABASE ? AS ref", (str(ref_path or DB_PATH),))
    try:
        rows = fcon.execute("""
            SELECT f.id, f.created_at, f.kind, f.rank, f.vote, f.comment, f.model_version,
                   f.query_id,
                   CASE WHEN f.kind = 'tender' THEN COALESCE(t.title, 'free-text request')
                        WHEN f.kind = 'business' THEN 'business description'
                        ELSE s2.display_name END AS query,
                   f.suggested_id,
                   CASE WHEN f.kind = 'tender' THEN s.display_name ELSE b.buyer_name END
                        AS suggested
            FROM feedback f
            LEFT JOIN ref.open_tenders t ON f.kind = 'tender' AND t.ocid = f.query_id
            LEFT JOIN ref.suppliers s   ON f.kind = 'tender' AND s.supplier_id = f.suggested_id
            LEFT JOIN ref.suppliers s2  ON f.kind = 'supplier' AND s2.supplier_id = f.query_id
            LEFT JOIN ref.buyers b      ON f.kind IN ('supplier', 'business')
                                           AND b.buyer_id = f.suggested_id
            ORDER BY f.id""").fetchall()
        return [dict(r) for r in rows]
    finally:
        fcon.execute("DETACH DATABASE ref")


def log_request(con, endpoint: str, status: int, ms: float, model_version: str | None) -> None:
    con.execute("INSERT INTO request_log (ts, endpoint, status, ms, model_version) "
                "VALUES (?, ?, ?, ?, ?)", (now(), endpoint, status, round(ms, 1), model_version))


def request_stats(con) -> list[dict]:
    rows = con.execute(
        "SELECT endpoint, COUNT(*) n, ROUND(AVG(ms), 1) avg_ms, MAX(ms) max_ms, "
        "SUM(status >= 400) errors FROM request_log GROUP BY endpoint ORDER BY n DESC").fetchall()
    return [dict(r) for r in rows]


def latency_summary(con) -> dict:
    """Public, aggregate only: how fast matching requests are answered (measured)."""
    rows = con.execute("SELECT ms FROM request_log WHERE endpoint LIKE 'POST /match/%' "
                       "AND status < 400 ORDER BY id DESC LIMIT 500").fetchall()
    ms = sorted(r[0] for r in rows)
    if not ms:
        return {"n": 0, "median_ms": None}
    return {"n": len(ms), "median_ms": ms[len(ms) // 2]}
