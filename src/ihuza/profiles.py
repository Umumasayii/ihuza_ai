"""Supplier and buyer tables (clean names, company flag, woman-led flag) and
TF-IDF buyer/supplier profiles for ranking.

    suppliers.parquet  supplier_id, display_name, clean_name, is_company, woman_led,
                       n_bids, n_wins, first_year, last_year
    buyers.parquet     buyer_id, buyer_name, n_tenders

    supplier profile = TF-IDF of every tender the firm bid on (weight 1) or won (weight 3)
    buyer profile    = TF-IDF of everything the buyer tendered for
Profiles only use tenders with year <= cutoff_year, so the 2025 test stays unseen.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from ihuza.load import CSV_DIR, OUT, TEST_YEAR, read_table

# ---------------------------------------------------------------- supplier names
# variants -> one canonical token (applied after uppercasing and stripping punctuation)
_UNIFY = [
    (r"\bLIMITED\b|\bLTD\b|\bLTEE\b", "LTD"),
    (r"\bS A R L\b|\bS\.?A\.?R\.?L\.?\b", "SARL"),
    (r"\bCOMPANY\b|\bCOMP\b", "CO"),
    (r"\bCOOPERATIVE\b|\bCOOPERATIVE\b|\bCOOP\b|\bKOPERATIVE\b|\bKOPERATIVI\b", "COOP"),
    (r"\bETABLISSEMENTS?\b|\bETS\b|\bESTABLISHMENTS?\b", "ETS"),
    (r"\bENTREPRISES?\b|\bENTERPRISES?\b", "ENTERPRISE"),
    (r"\bINCORPORATED\b|\bINC\b", "INC"),
    (r"\bCORPORATION\b|\bCORP\b", "CORP"),
    (r"&", " AND "),
]
_COMPANY_WORDS = {
    "LTD", "CO", "COOP", "SARL", "ETS", "ENTERPRISE", "INC", "CORP", "PLC", "SA", "GROUP",
    "INDUSTRIES", "INDUSTRY", "INDUSTRIAL", "HOLDINGS", "HOLDING", "INTERNATIONAL", "TRADING",
    "TRADERS", "TRADE", "BUSINESS", "SUPPLIERS", "SUPPLIER", "SUPPLY", "SUPPLIES", "SERVICES",
    "SERVICE", "SOLUTIONS", "SOLUTION", "TECHNOLOGIES", "TECHNOLOGY", "TECH", "SYSTEMS",
    "AGENCY", "AGENCIES", "PHARMACY", "PHARMA", "PHARMACEUTICALS", "INSURANCE", "BANK",
    "MOTORS", "INVESTMENT", "INVESTMENTS", "VENTURES", "PARTNERS", "CENTER", "CENTRE",
    "CONSULT", "CONSULTING", "CONSULTANTS", "JV", "UNION", "ASSOCIATION", "UNIVERSITY",
    "HOSPITAL", "FARM", "FARMS", "AGRO", "STORE", "STORES", "SHOP", "HARDWARE", "PRINTERS",
    "PRINTING", "PRESS", "GARAGE", "BAKERY", "DISTRIBUTORS", "DISTRIBUTION", "IMPORT",
    "EXPORT", "GENERAL", "GLOBAL", "AFRICA", "EAST", "RWANDA", "LOGISTICS", "ENGINEERING",
    "CONSTRUCTION", "ELECTRONICS", "MEDICAL", "OFFICE", "SCHOOL", "FOUNDATION", "IMPRIMERIE",
    "QUINCAILLERIE", "SOCIETE", "STE", "ENT", "MULTI", "AND", "IMPEX", "LABORATORIES", "LAB",
    # foreign legal forms
    "GMBH", "AG", "BV", "NV", "LLC", "LLP", "PVT", "PTY", "SPA", "SRL", "SAS", "AS", "AB", "OY",
    "BERHAD", "BHD", "DMCC", "FZE", "FZCO", "KG", "SL", "SDN", "PLLC", "LIMITADA", "LDA",
    "DD", "CC", "REGD", "B", "V",
    # shop / trade words common in Rwandan firm names
    "PAPETERIE", "PAPETRIE", "MAGASIN", "ATELIER", "STUDIO", "EXPORTS", "HEALTH", "CARE",
    "PROTECTION", "RESTAURANT", "RESTAURENT", "HOTEL", "MENUISERIE", "ARCHIDIOCESE",
    "DIOCESE", "CHURCH", "EGLISE", "BOUTIQUE", "DEPOT", "ALIMENTATION", "SYSTEMES", "SYSTEMS",
}


def clean_name(name) -> str:
    s = str(name or "").upper()
    s = re.sub(r"\b([A-Z])\.(?=[A-Z]\.?)", r"\1", s)          # B.V. -> BV, S.A. -> SA
    s = re.sub(r"[.,()\"'`;:/\\\-+]", " ", s)
    for pat, rep in _UNIFY:
        s = re.sub(pat, rep, s)
    return re.sub(r"\s+", " ", s).strip()


def is_company(clean: str) -> bool:
    """Heuristic: a legal-form/business word, digits, a cooperative-style name, or a
    one-word brand/acronym -> company. Otherwise (2+ plain words, e.g. 'MUGISHA Jean')
    treat as a likely individual."""
    toks = clean.split()
    if not toks:
        return False
    if set(toks) & _COMPANY_WORDS or any(ch.isdigit() for ch in clean):
        return True
    if any(t.startswith(("COOP", "KOPERA", "COO", "UNICOO", "COCU", "IMBARAGA")) for t in toks):
        return True
    return len(toks) == 1


# ---------------------------------------------------------------- tables
def woman_led_ids() -> set[str]:
    path = CSV_DIR / "parties_details_classifications.csv"
    if not path.exists():
        return set()
    cls = pd.read_csv(path, usecols=["description", "parties_id"], dtype=str)
    return set(cls.loc[cls.description == "Woman-Lead Business", "parties_id"])


def build_suppliers(tenders, winners, bidders) -> pd.DataFrame:
    year = tenders.set_index("ocid").year
    both = pd.concat([bidders.assign(kind="bid"), winners.assign(kind="win")])
    both["year"] = both.ocid.map(year)
    g = both.groupby("supplier_id")
    sup = pd.DataFrame({
        "display_name": g.name.agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else ""),
        "first_year": g.year.min().astype(int),
        "last_year": g.year.max().astype(int),
    })
    sup["display_name"] = sup.display_name.str.replace(r"\s+", " ", regex=True).str.strip()
    sup["clean_name"] = sup.display_name.map(clean_name)
    sup["is_company"] = sup.clean_name.map(is_company)
    sup["woman_led"] = sup.index.isin(woman_led_ids())
    sup["n_bids"] = bidders.groupby("supplier_id").size().reindex(sup.index).fillna(0).astype(int)
    sup["n_wins"] = winners.groupby("supplier_id").size().reindex(sup.index).fillna(0).astype(int)
    sup.index.name = "supplier_id"
    cols = ["display_name", "clean_name", "is_company", "woman_led",
            "n_bids", "n_wins", "first_year", "last_year"]
    return sup[cols].reset_index()


def build_buyers(tenders) -> pd.DataFrame:
    return (tenders.groupby("buyer_id")
                   .agg(buyer_name=("buyer_name", lambda s: s.mode().iat[0]),
                        n_tenders=("ocid", "size"))
                   .reset_index().sort_values("n_tenders", ascending=False))


def build_tables() -> dict[str, pd.DataFrame]:
    tenders, winners, bidders = read_table("tenders"), read_table("winners"), read_table("bidders")
    out = {"suppliers": build_suppliers(tenders, winners, bidders),
           "buyers": build_buyers(tenders)}
    for k, df in out.items():
        df.to_parquet(OUT / f"{k}.parquet", index=False)
        print(f"  saved {k}.parquet  {len(df):,} rows")
    return out


# ---------------------------------------------------------------- TF-IDF profiles
WIN_WEIGHT, BID_WEIGHT = 3.0, 1.0
STOP = list(ENGLISH_STOP_WORDS | {
    "de", "la", "le", "les", "des", "du", "et", "en", "pour", "au", "aux", "un", "une", "sur",
    "supply", "supplies", "delivery", "deliver", "provision", "acquisition", "purchase",
    "purchasing", "procurement", "framework", "agreement", "contract", "tender", "lot", "lots",
    "item", "items", "various", "goods", "manner", "year", "fiscal", "fy", "fourniture",
    "re", "advertise", "advertising", "readvertise", "establishment",
})


@dataclass
class Profiles:
    cutoff_year: int
    vectorizer: TfidfVectorizer
    tender_ids: np.ndarray            # rows of X
    X: sparse.csr_matrix              # tender TF-IDF (years <= cutoff)
    supplier_ids: np.ndarray
    P_sup: sparse.csr_matrix          # supplier profiles, L2-normalised
    buyer_ids: np.ndarray
    P_buy: sparse.csr_matrix          # buyer profiles, L2-normalised
    wins_buyer: pd.Series             # (supplier_id, buyer_id) -> n past wins


def _indicator(rows, cols, w, row_ids, col_ids) -> sparse.csr_matrix:
    ri, ci = pd.Index(row_ids).get_indexer(rows), pd.Index(col_ids).get_indexer(cols)
    ok = (ri >= 0) & (ci >= 0)
    return sparse.csr_matrix((np.full(ok.sum(), w, float), (ri[ok], ci[ok])),
                             shape=(len(row_ids), len(col_ids)))


def build_profiles(cutoff_year: int = TEST_YEAR - 1) -> Profiles:
    t = read_table("tenders")
    t = t[t.year <= cutoff_year].reset_index(drop=True)
    win, bid = read_table("winners"), read_table("bidders")
    win, bid = win[win.ocid.isin(t.ocid)], bid[bid.ocid.isin(t.ocid)]
    tid = t.ocid.to_numpy()

    vec = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), min_df=2, max_df=0.3,
                          sublinear_tf=True, max_features=50_000,
                          token_pattern=r"(?u)\b[^\W\d_][\w\-]{2,}\b")
    X = vec.fit_transform(t.text)

    sid = np.array(sorted(set(bid.supplier_id) | set(win.supplier_id)))
    W = (_indicator(bid.supplier_id, bid.ocid, BID_WEIGHT, sid, tid)
         + _indicator(win.supplier_id, win.ocid, WIN_WEIGHT, sid, tid))
    bids_ = np.array(sorted(t.buyer_id.dropna().unique()))
    B = _indicator(t.buyer_id, t.ocid, 1.0, bids_, tid)
    wb = win.merge(t[["ocid", "buyer_id"]], on="ocid").groupby(["supplier_id", "buyer_id"]).size()
    return Profiles(cutoff_year, vec, tid, X.tocsr(), sid, normalize(W @ X).tocsr(),
                    bids_, normalize(B @ X).tocsr(), wb)


def get_profiles(cutoff_year: int = TEST_YEAR - 1, rebuild: bool = False) -> Profiles:
    path = OUT / f"profiles_upto{cutoff_year}.joblib"
    if path.exists() and not rebuild:
        return joblib.load(path)
    prof = build_profiles(cutoff_year)
    joblib.dump(prof, path, compress=3)
    return prof


def top_terms(prof: Profiles, row, k: int = 8) -> list[str]:
    row = row.tocsr()
    terms = prof.vectorizer.get_feature_names_out()
    order = np.argsort(row.data)[::-1][:k]
    return [terms[row.indices[i]] for i in order]


if __name__ == "__main__":
    build_tables()
