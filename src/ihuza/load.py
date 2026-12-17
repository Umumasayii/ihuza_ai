"""Read the Umucyo OCDS bulk CSVs, keep goods tenders 2018-2025, save clean parquet.

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.

Outputs (src/data/processed/):
    tenders.parquet   ocid, year, buyer_id, buyer_name, plan_id, text
    items.parquet     ocid, t, code, title                    (one row per unique item line; code =
                                                        8-digit UNSPSC commodity, "" if unknown)
    winners.parquet   ocid, supplier_id, name          (one row per tender-winner pair)
    bidders.parquet   ocid, supplier_id, name          (one row per tender-bidder pair)
    split.parquet     ocid, set                        (train = year <= 2024, test = 2025 with a winner)

`name` is the raw supplier name, kept so profiles.py can build the supplier table.
Run the whole data phase with:  python -m ihuza.pipeline.build_data
"""
from __future__ import annotations

import re
import tarfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "src" / "data" / "raw"
CSV_DIR = RAW / "full"
OUT = ROOT / "src" / "data" / "processed"

CATEGORY = "goods"
YEARS = range(2018, 2026)     # 2018-2025; 2026 is incomplete
TEST_YEAR = 2025              # train = years before, test = this year

MAX_ITEMS_PER_TENDER = 150   # cap unique item lines per tender, keeps text small

NEEDED = ["main.csv", "awards_suppliers.csv", "tender_tenderers.csv", "tender_lots.csv",
          "tender_items.csv", "parties_details_classifications.csv", "relatedProcesses.csv",
          "parties.csv"]


def ensure_extracted() -> None:
    """Extract only the CSVs we need from the bulk tar.gz if not done yet."""
    if all((CSV_DIR / f).exists() for f in NEEDED):
        return
    archives = sorted(RAW.glob("*.tar.gz"))
    if not archives:
        raise FileNotFoundError(f"Put the Umucyo bulk .csv.tar.gz in {RAW}")
    with tarfile.open(archives[0]) as tar:
        members = [m for m in tar.getmembers() if Path(m.name).name in NEEDED]
        tar.extractall(RAW, members=members, filter="data")


# ---------------------------------------------------------------- text cleaning
# tender reference codes, e.g. "000001/C/NCB/2017/2018" or "000004/G/NCB/2021/2022/MINICOM"
_REF = re.compile(r"\b\d{3,}/[a-z]{1,3}/[a-z]{2,4}/\d{4}/\d{4}(/[^\s,;]+)?", re.I)
# "LOT14", "Lot 2", "lot ii:", "LOT N° 3"
_LOT = re.compile(r"\blot\s*(no\.?|n°|number)?\s*(\d+|[ivx]{1,4}\b)\s*:?", re.I)
_SPACE = re.compile(r"\s+")
# placeholder descriptions seen in the data ("WWWWWWWW", "gggggg", "na", ...)
_PLACEHOLDER = re.compile(r"^(.)\1{2,}$|^(na|n/a|none|test|nil|-+|\.+|x+)$")


def clean_text(s) -> str:
    if not isinstance(s, str):
        return ""
    s = _REF.sub(" ", s)
    s = _LOT.sub(" ", s)
    s = _SPACE.sub(" ", s).strip().lower()
    return "" if _PLACEHOLDER.match(s) else s


# ---------------------------------------------------------------- loaders
_CODE = re.compile(r"^\d{8}$")


def _item_text(desc: str, title: str) -> str:
    """Item line = buyer's own description + the UNSPSC commodity title (e.g. 'Notebook
    computers'). The title gives every item a standard name, so a short request like
    'computer' still meets tenders whose items are written as 'HP ProBook 450 G9'."""
    d, t = clean_text(desc), clean_text(title)
    if not d:
        return t
    if not t or t in d:
        return d
    return f"{d} ; {t}"


def load_item_lines(ocids: set[str]) -> pd.DataFrame:
    """One row per unique (tender, item line), with its UNSPSC commodity code.
    tender_items.csv is ~650 MB, so read in chunks.

    - `description` is the buyer's text (empty for older tenders)
    - `unit_name` holds the UNSPSC commodity title
    - `classification_id` is the 8-digit UNSPSC code from 2019 on; in 2018 it holds the
      title instead, so the code is recovered from the title (title -> most common code).
    """
    parts = []
    reader = pd.read_csv(CSV_DIR / "tender_items.csv",
                         usecols=["main_ocid", "description", "unit_name", "classification_id"],
                         dtype=str, chunksize=500_000, encoding_errors="replace")
    for ch in reader:
        ch = ch[ch.main_ocid.isin(ocids)]
        if not ch.empty:
            parts.append(ch)
    it = pd.concat(parts, ignore_index=True)
    is_code = it.classification_id.fillna("").str.match(_CODE)
    title2code = (it[is_code].groupby("unit_name").classification_id
                  .agg(lambda s: s.mode().iat[0]))
    it["code"] = it.classification_id.where(is_code, it.unit_name.map(title2code)).fillna("")
    it["t"] = [_item_text(d, u) for d, u in zip(it.description, it.unit_name)]
    it["title"] = it.unit_name.fillna("").str.replace(_SPACE, " ", regex=True).str.strip()
    it = it[(it.t.str.len() > 2) & (it.t != "works items")].drop_duplicates(["main_ocid", "t"])
    return it[["main_ocid", "t", "code", "title"]].reset_index(drop=True)


def load_tenders(years=YEARS, extra_cols: tuple = (), return_items: bool = False):
    cols = ["ocid", "buyer_id", "buyer_name", "tender_description", "tender_title",
            "planning_rationale", "tender_mainProcurementCategory",
            "tender_tenderPeriod_startDate"]
    cols += [c for c in extra_cols if c not in cols and c != "plan_id"]
    m = pd.read_csv(CSV_DIR / "main.csv", usecols=cols, dtype=str)
    m = m[m.tender_mainProcurementCategory == CATEGORY].copy()
    m["year"] = pd.to_datetime(m.tender_tenderPeriod_startDate, errors="coerce", utc=True).dt.year
    m = m[m.year.isin(years)].copy()
    m["year"] = m.year.astype(int)
    m["buyer_name"] = m.buyer_name.str.replace(_SPACE, " ", regex=True).str.strip()

    # lots: title (+ description, which is empty in this release) per ocid
    lots = pd.read_csv(CSV_DIR / "tender_lots.csv", usecols=["main_ocid", "title", "description"],
                       dtype=str)
    lots = lots[lots.main_ocid.isin(m.ocid)]
    lot_parts = pd.concat([lots[["main_ocid", "title"]].rename(columns={"title": "t"}),
                           lots[["main_ocid", "description"]].rename(columns={"description": "t"})])
    lot_parts["t"] = lot_parts.t.map(clean_text)

    desc = m[["ocid", "tender_description"]].rename(columns={"ocid": "main_ocid",
                                                              "tender_description": "t"})
    desc["t"] = desc.t.map(clean_text)
    # procurement-plan line ("Supply of office furniture"): filled for every tender and
    # worded like a person's request
    plan = m[["ocid", "planning_rationale"]].rename(columns={"ocid": "main_ocid",
                                                             "planning_rationale": "t"})
    plan["t"] = plan.t.map(clean_text)
    all_items = load_item_lines(set(m.ocid))
    items = all_items.groupby("main_ocid", sort=False).head(MAX_ITEMS_PER_TENDER)[["main_ocid", "t"]]
    # order: tender description, plan line, lots, item lines (the first part stays the
    # description, which the short-request evaluation uses)
    desc["order"], plan["order"], lot_parts["order"], items["order"] = 0, 1, 2, 3
    parts = pd.concat([desc, plan, lot_parts, items])
    parts = parts[parts.t.str.len() > 0].drop_duplicates(["main_ocid", "t"])
    text = parts.sort_values("order", kind="stable").groupby("main_ocid").t.agg(" | ".join)
    m["text"] = m.ocid.map(text).fillna("")
    m["plan_id"] = m.ocid.map(load_plan_ids(set(m.ocid))).fillna(m.ocid)
    if "plan_id" not in extra_cols:
        extra_cols = ("plan_id", *extra_cols)
    out = m[["ocid", "year", "buyer_id", "buyer_name", "text", *extra_cols]].reset_index(drop=True)
    if return_items:
        return out, all_items.rename(columns={"main_ocid": "ocid"})
    return out


def load_plan_ids(ocids: set[str]) -> pd.Series:
    """ocid -> procurement-plan id (relatedProcesses.csv, relationship 'planning').
    Tenders sharing a plan id are attempts at the same purchase, e.g. a failed tender and its
    re-advertisement."""
    r = pd.read_csv(CSV_DIR / "relatedProcesses.csv",
                    usecols=["identifier", "relationship", "main_ocid"], dtype=str)
    r = r[(r.relationship == "planning") & r.main_ocid.isin(ocids)]
    return r.drop_duplicates("main_ocid").set_index("main_ocid").identifier


def load_pairs(fname: str, ocids) -> pd.DataFrame:
    df = pd.read_csv(CSV_DIR / fname, usecols=["id", "name", "main_ocid"], dtype=str)
    df = df[df.main_ocid.isin(set(ocids))].rename(
        columns={"id": "supplier_id", "main_ocid": "ocid"})
    # several lots/awards per tender give duplicate (tender, supplier) rows
    return (df.dropna(subset=["supplier_id"]).drop_duplicates(["ocid", "supplier_id"])
              [["ocid", "supplier_id", "name"]].reset_index(drop=True))


def make_split(tenders: pd.DataFrame, winners: pd.DataFrame) -> pd.DataFrame:
    train = tenders.loc[tenders.year < TEST_YEAR, ["ocid"]].assign(set="train")
    has_winner = set(winners.ocid)
    test = tenders.loc[(tenders.year == TEST_YEAR) & tenders.ocid.isin(has_winner),
                       ["ocid"]].assign(set="test")
    return pd.concat([train, test], ignore_index=True)


def build() -> dict[str, pd.DataFrame]:
    ensure_extracted()
    OUT.mkdir(parents=True, exist_ok=True)
    tenders, items = load_tenders(return_items=True)
    winners = load_pairs("awards_suppliers.csv", tenders.ocid)
    bidders = load_pairs("tender_tenderers.csv", tenders.ocid)
    split = make_split(tenders, winners)
    out = {"tenders": tenders, "items": items, "winners": winners, "bidders": bidders,
           "split": split}
    for k, df in out.items():
        df.to_parquet(OUT / f"{k}.parquet", index=False)
        print(f"  saved {k}.parquet  {len(df):,} rows")
    return out


def read_table(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"{name}.parquet")


if __name__ == "__main__":
    build()
