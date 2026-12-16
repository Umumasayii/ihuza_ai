"""Read the Umucyo OCDS bulk CSVs, join them on `main_ocid`, save clean parquet.

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.

Outputs (data/processed/):
    tenders.parquet    one row per tender (ocid): buyer, category, dates, text
    bids.parquet       (ocid, supplier_id) for every firm that bid
    awards.parquet     (ocid, supplier_id) for every firm that won  -> labels
    suppliers.parquet  one row per firm: name, district, woman-led flag

Run:  python -m ihuza.load      (from src/, or with PYTHONPATH=src)
"""
from __future__ import annotations

import re
import tarfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CSV_DIR = RAW / "full"
OUT = ROOT / "data" / "processed"

YEARS = range(2022, 2026)  # 2022-2025 inclusive; train <= 2024, test 2025
MAX_ITEMS_PER_TENDER = 150  # cap unique item lines per tender, keeps text small

NEEDED = ["main.csv", "tender_items.csv", "tender_tenderers.csv",
          "awards_suppliers.csv", "parties.csv", "parties_details_classifications.csv"]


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


_CODE = re.compile(r"\(\d{6,}\)")          # "(10171803)" UNSPSC codes in text
_JUNK = re.compile(r"[^0-9a-zA-ZÀ-ɏ\s\-/&]")
_SPACE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = _CODE.sub(" ", s)
    s = _JUNK.sub(" ", s)
    return _SPACE.sub(" ", s).strip().lower()


def load_tenders() -> pd.DataFrame:
    cols = ["ocid", "buyer_id", "buyer_name", "tender_mainProcurementCategory",
            "tender_procurementMethod", "tender_status", "tender_description",
            "tender_tenderPeriod_startDate", "date", "tender_numberOfTenderers"]
    m = pd.read_csv(CSV_DIR / "main.csv", usecols=cols, low_memory=False)
    start = pd.to_datetime(m.tender_tenderPeriod_startDate, errors="coerce", utc=True)
    release = pd.to_datetime(m.date, errors="coerce", utc=True)
    m["start_date"] = start.fillna(release).dt.tz_localize(None)
    m["year"] = m.start_date.dt.year
    m = m[m.year.isin(YEARS)].copy()
    m = m.rename(columns={
        "tender_mainProcurementCategory": "category",
        "tender_procurementMethod": "method",
        "tender_status": "status",
        "tender_description": "description",
        "tender_numberOfTenderers": "n_tenderers_reported",
    }).drop(columns=["tender_tenderPeriod_startDate", "date"])
    m["buyer_name"] = m.buyer_name.str.replace(_SPACE, " ", regex=True).str.strip()
    return m


def load_items(ocids: set[str]) -> pd.DataFrame:
    """Aggregate item lines per tender: text + UNSPSC families. Read in chunks (file is ~650 MB)."""
    parts = []
    reader = pd.read_csv(CSV_DIR / "tender_items.csv",
                         usecols=["main_ocid", "description", "unit_name", "classification_id"],
                         dtype=str, chunksize=500_000, encoding_errors="replace")
    for ch in reader:
        ch = ch[ch.main_ocid.isin(ocids)]
        if not ch.empty:
            parts.append(ch)
    it = pd.concat(parts, ignore_index=True)
    # description is empty for older tenders; unit_name then holds the UNSPSC commodity title
    it["text"] = it.description.fillna(it.unit_name).map(clean_text)
    it = it[(it.text.str.len() > 2) & (it.text != "works items")]
    # UNSPSC family = first 4 digits of an 8-digit commodity code
    code = it.classification_id.fillna("")
    it["family"] = code.where(code.str.fullmatch(r"\d{8}")).str[:4]
    it["commodity"] = it.unit_name.where(code.str.fullmatch(r"\d{8}"))

    it = it.drop_duplicates(["main_ocid", "text"])
    text = (it.groupby("main_ocid").text
              .agg(lambda s: " | ".join(s.head(MAX_ITEMS_PER_TENDER))).rename("item_text"))
    n_items = it.groupby("main_ocid").size().rename("n_items")
    fam = it.dropna(subset=["family"])
    families = fam.groupby("main_ocid").family.agg(lambda s: sorted(set(s))).rename("families")
    top_family = fam.groupby("main_ocid").family.agg(lambda s: s.mode().iat[0]).rename("top_family")
    out = pd.concat([text, n_items, families, top_family], axis=1)
    out.index.name = "ocid"
    # readable family names: most common commodity title seen in that family
    fam_names = (fam.dropna(subset=["commodity"]).groupby("family").commodity
                    .agg(lambda s: s.mode().iat[0]))
    return out.reset_index(), fam_names.rename("family_name").reset_index()


def load_pairs(fname: str, ocids: set[str]) -> pd.DataFrame:
    df = pd.read_csv(CSV_DIR / fname, usecols=["id", "name", "main_ocid"], dtype=str)
    df = df[df.main_ocid.isin(ocids)].rename(
        columns={"id": "supplier_id", "name": "supplier_name", "main_ocid": "ocid"})
    return df.drop_duplicates(["ocid", "supplier_id"]).reset_index(drop=True)


def load_suppliers(ids: set[str]) -> pd.DataFrame:
    # contactPoint_* columns (names, email, phone) are deliberately NOT read.
    p = pd.read_csv(CSV_DIR / "parties.csv",
                    usecols=["id", "name", "address_streetAddress", "address_locality"],
                    dtype=str)
    p = p[p.id.isin(ids)]
    p["district"] = (p.address_streetAddress.fillna(p.address_locality).fillna("")
                       .str.upper().str.replace(" DISTRICT", "", regex=False).str.strip())
    p.loc[p.district.isin(["", "RWA", "RWANDA"]), "district"] = None
    # most frequent non-null value per firm
    sup = p.groupby("id").agg(
        name=("name", lambda s: s.mode().iat[0]),
        district=("district", lambda s: s.dropna().mode().iat[0] if s.notna().any() else None),
    )
    cls = pd.read_csv(CSV_DIR / "parties_details_classifications.csv",
                      usecols=["description", "parties_id"], dtype=str)
    wlb = set(cls.loc[cls.description == "Woman-Lead Business", "parties_id"])
    sup["woman_led"] = sup.index.isin(wlb)
    sup.index.name = "supplier_id"
    return sup.reset_index()


def build() -> dict[str, pd.DataFrame]:
    ensure_extracted()
    OUT.mkdir(parents=True, exist_ok=True)
    print("main.csv ...")
    tenders = load_tenders()
    ocids = set(tenders.ocid)
    print(f"  {len(tenders):,} tenders in {min(YEARS)}-{max(YEARS)}")

    print("tender_items.csv (chunked) ...")
    items, fam_names = load_items(ocids)
    tenders = tenders.merge(items, on="ocid", how="left")
    tenders["text"] = (tenders.description.map(clean_text) + " | "
                       + tenders.item_text.fillna("")).str.strip(" |")

    print("tenderers / award suppliers ...")
    bids = load_pairs("tender_tenderers.csv", ocids)
    awards = load_pairs("awards_suppliers.csv", ocids)
    tenders["n_bidders"] = tenders.ocid.map(bids.groupby("ocid").size()).fillna(0).astype(int)
    tenders["n_winners"] = tenders.ocid.map(awards.groupby("ocid").size()).fillna(0).astype(int)

    print("parties.csv ...")
    suppliers = load_suppliers(set(bids.supplier_id) | set(awards.supplier_id))

    out = {"tenders": tenders, "bids": bids, "awards": awards,
           "suppliers": suppliers, "families": fam_names}
    for k, df in out.items():
        df.to_parquet(OUT / f"{k}.parquet", index=False)
        print(f"  saved {k}.parquet  {len(df):,} rows")
    return out


def read_processed() -> dict[str, pd.DataFrame]:
    names = ["tenders", "bids", "awards", "suppliers", "families"]
    if not all((OUT / f"{n}.parquet").exists() for n in names):
        return build()
    return {n: pd.read_parquet(OUT / f"{n}.parquet") for n in names}


if __name__ == "__main__":
    build()
