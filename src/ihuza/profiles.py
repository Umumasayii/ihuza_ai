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
    # bids on re-advertisements of the same purchase (same plan) count once
    plan = bidders.ocid.map(tenders.set_index("ocid").plan_id).fillna(bidders.ocid)
    sup["n_bids"] = (bidders.assign(plan=plan).groupby("supplier_id").plan.nunique()
                     .reindex(sup.index).fillna(0).astype(int))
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


COUNTRIES = {"KEN": "Kenya", "UGA": "Uganda", "TZA": "Tanzania", "BDI": "Burundi",
             "COD": "DR Congo", "IND": "India", "CHN": "China", "GBR": "United Kingdom",
             "USA": "United States", "ZAF": "South Africa", "DEU": "Germany", "FRA": "France",
             "BEL": "Belgium", "NLD": "Netherlands", "ARE": "United Arab Emirates",
             "TUR": "Turkey", "EGY": "Egypt", "ETH": "Ethiopia", "NGA": "Nigeria"}


def supplier_countries() -> pd.Series:
    """supplier_id -> country code from parties.csv (address_locality holds ISO-3 codes for
    suppliers). Only the country is read: no contact data."""
    path = CSV_DIR / "parties.csv"
    if not path.exists():
        return pd.Series(dtype=str)
    p = pd.read_csv(path, usecols=["id", "roles", "address_locality"], dtype=str)
    p = p[p.roles.fillna("").str.contains("supplier|tenderer") & p.address_locality.notna()]
    p = p[p.address_locality.str.fullmatch(r"[A-Z]{3}")]
    return p.groupby("id").address_locality.agg(lambda s: s.mode().iat[0])


def _join(xs: list[str]) -> str:
    xs = [x for x in xs if x]
    return " and ".join(xs) if len(xs) <= 2 else ", ".join(xs[:-1]) + " and " + xs[-1]


_FILLER = re.compile(r"\s+(or|and)\s+(related\s+)?(parts|accessories|supplies|equipment)"
                     r"(\s+(or|and)\s+(parts|accessories|supplies))?$|\s*\(.*?\)", re.I)


def _short_product(title: str) -> str:
    """'Dental examination chairs or related parts or accessories' -> 'dental examination
    chairs'; UNSPSC titles are long, the description needs the core noun."""
    t = _FILLER.sub("", title).strip()
    return t[:1].lower() + t[1:] if not t[:2].isupper() else t


def _short_buyer(name: str) -> str:
    """'RWANDA INFORMATION SOCIETY AUTHORITY (RISA)' -> 'RISA'; 'National Examination ...
    Authority-NESA' -> 'NESA'; otherwise the name, shortened to 40 characters."""
    name = re.sub(r"\s+", " ", name or "").strip()
    m = re.search(r"\(([^()]{2,20})\)\s*$", name)
    if m:
        return m.group(1).strip()
    m = re.search(r"[-\u2013]\s*([A-Za-z]{2,8})\s*$", name)
    if m and len(name) > 25:
        return m.group(1).upper()
    t = name.title() if name.isupper() else name
    return t if len(t) <= 40 else t[:39].rstrip() + "\u2026"


def build_descriptions(tenders, winners, bidders, items, sup) -> pd.Series:
    """One-line company profile per supplier, built only from facts in the records
    (the open data has no company descriptions).

    Careful wording: tenders often mix several products in lots, and the data does not say
    which lot a firm won. So a profile never says a firm "sells" something; it says which
    products the tenders it WON (or, with no wins, BID on) included:
      - products: UNSPSC titles of those tenders, each tender's items weighted by their
        share of the tender (so one big mixed tender does not dominate)
      - wins and tenders taken part in, since the first year; main buyers by wins;
        woman-led tag; country if not Rwanda; last active year."""
    it = items[items.title.str.len() > 2][["ocid", "title"]]
    share = it.groupby(["ocid", "title"]).size().rename("n").reset_index()
    share["share"] = share.n / share.groupby("ocid").n.transform("sum")

    def top_products(part: pd.DataFrame) -> pd.Series:
        prod = part[["ocid", "supplier_id"]].drop_duplicates().merge(
            share[["ocid", "title", "share"]], on="ocid")
        top = (prod.groupby(["supplier_id", "title"]).share.sum().reset_index()
                   .sort_values(["supplier_id", "share"], ascending=[True, False]))
        return top.groupby("supplier_id").title.agg(lambda s: _join(
            list(dict.fromkeys(_short_product(t) for t in s.head(4)))[:2]))

    won_products, bid_products = top_products(winners), top_products(bidders)

    bnames = tenders.drop_duplicates("ocid").set_index("ocid").buyer_name
    wb = winners.assign(buyer=winners.ocid.map(bnames)).groupby(["supplier_id", "buyer"]).size()
    wb = wb.reset_index(name="n").sort_values(["supplier_id", "n"], ascending=[True, False])
    buyers = wb.groupby("supplier_id").buyer.agg(lambda b: _join([_short_buyer(x) for x in b.head(2)]))
    country = supplier_countries()

    out = {}
    for sid, r in sup.set_index("supplier_id").iterrows():
        parts = []
        w, b = int(r.n_wins), int(r.n_bids)
        if w and sid in won_products.index and won_products[sid]:
            parts.append(f"Won tenders that included {won_products[sid]}")
        elif sid in bid_products.index and bid_products[sid]:
            parts.append(f"Bid on tenders that included {bid_products[sid]}")
        parts.append(f"{w} win{'s' if w != 1 else ''} from {b} tender{'s' if b != 1 else ''} "
                     f"taken part in since {r.first_year}")
        if sid in buyers.index:
            parts.append(f"won most often from {buyers[sid]}")
        if r.woman_led:
            parts.append("tagged woman-led")
        c = country.get(sid)
        if isinstance(c, str) and c != "RWA":
            parts.append(f"registered in {COUNTRIES.get(c, c)}")
        parts.append(f"last active {r.last_year}")
        out[sid] = "; ".join(parts)
    return pd.Series(out, name="description")


def build_tables() -> dict[str, pd.DataFrame]:
    tenders, winners, bidders = read_table("tenders"), read_table("winners"), read_table("bidders")
    sup = build_suppliers(tenders, winners, bidders)
    desc = build_descriptions(tenders, winners, bidders, read_table("items"), sup)
    sup["description"] = sup.supplier_id.map(desc).fillna("")
    out = {"suppliers": sup, "buyers": build_buyers(tenders)}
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
    """Everything the ranker knows, built only from tenders with year <= cutoff_year."""
    cutoff_year: int
    vectorizer: TfidfVectorizer
    tender_ids: np.ndarray            # rows of X
    tender_buyer: np.ndarray          # buyer index (into buyer_ids) per tender row, -1 if none
    X: sparse.csr_matrix              # tender TF-IDF
    supplier_ids: np.ndarray
    P_sup: sparse.csr_matrix          # supplier profile: bids (x1) + wins (x3), L2-normalised
    P_win: sparse.csr_matrix          # supplier profile from wins only, L2-normalised
    W_win: sparse.csr_matrix          # supplier x tender, 1 = won (for explanations)
    n_wins: np.ndarray                # per supplier, past wins
    n_bids: np.ndarray                # per supplier, past bids
    last_year: np.ndarray             # per supplier, last year seen bidding or winning
    buyer_ids: np.ndarray
    P_buy: sparse.csr_matrix          # buyer profile, L2-normalised
    WB: np.ndarray                    # supplier x buyer, number of past wins (dense, small)
    BB: np.ndarray                    # supplier x buyer, number of past bids
    # ---- product categories (UNSPSC, from tender_items.csv)
    cat_ids: np.ndarray | None = None       # columns: 6-digit classes, then 4-digit families
    n_classes: int = 0                      # first n_classes columns of cat_ids are classes
    class_family: sparse.csr_matrix | None = None   # class x category column (maps class -> family)
    K: sparse.csr_matrix | None = None      # class x vocab: word profile of each class (inference)
    P_cat: sparse.csr_matrix | None = None  # supplier category profile (bids x1 + wins x3)
    P_bcat: sparse.csr_matrix | None = None # buyer category profile
    C_ten: sparse.csr_matrix | None = None  # past tender x category (real item codes)


def _indicator(rows, cols, w, row_ids, col_ids) -> sparse.csr_matrix:
    """w: one weight for all pairs, or one weight per pair."""
    ri, ci = pd.Index(row_ids).get_indexer(rows), pd.Index(col_ids).get_indexer(cols)
    ok = (ri >= 0) & (ci >= 0)
    wv = np.broadcast_to(np.asarray(w, float), ri.shape)[ok]
    m = sparse.csr_matrix((wv, (ri[ok], ci[ok])),
                          shape=(len(row_ids), len(col_ids)))
    m.sum_duplicates()
    return m


def plan_weights(bid: pd.DataFrame, tenders: pd.DataFrame) -> np.ndarray:
    """Weight per bid row so that a supplier bidding on a tender and on its re-advertisement
    (same procurement plan) counts as one bid, not two: 1 / (tenders of that plan it bid on)."""
    plan = bid.ocid.map(tenders.set_index("ocid").plan_id).fillna(bid.ocid)
    k = pd.Series(1, index=bid.index).groupby([bid.supplier_id, plan]).transform("size")
    return (1.0 / k).to_numpy()


def build_profiles(cutoff_year: int = TEST_YEAR - 1) -> Profiles:
    t = read_table("tenders")
    t = t[t.year <= cutoff_year].reset_index(drop=True)
    win, bid = read_table("winners"), read_table("bidders")
    win, bid = win[win.ocid.isin(t.ocid)], bid[bid.ocid.isin(t.ocid)]
    tid = t.ocid.to_numpy()

    vec = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), min_df=2, max_df=0.3,
                          sublinear_tf=True, max_features=50_000,
                          token_pattern=r"(?u)\b[^\W\d_][\w\-]{2,}\b")
    X = vec.fit_transform(t.text).tocsr()

    sid = np.array(sorted(set(bid.supplier_id) | set(win.supplier_id)))
    W_bid = _indicator(bid.supplier_id, bid.ocid, plan_weights(bid, t), sid, tid)
    W_win = _indicator(win.supplier_id, win.ocid, 1.0, sid, tid)
    P_sup = normalize((BID_WEIGHT * W_bid + WIN_WEIGHT * W_win) @ X).tocsr()
    P_win = normalize(W_win @ X).tocsr()

    bids_ = np.array(sorted(t.buyer_id.dropna().unique()))
    tb = pd.Index(bids_).get_indexer(t.buyer_id)
    B = _indicator(t.buyer_id, t.ocid, 1.0, bids_, tid)           # buyer x tender
    WB = (W_win @ B.T).toarray().astype(np.float32)                  # supplier x buyer wins
    BB = np.rint((W_bid @ B.T).toarray()).astype(np.float32)        # supplier x buyer bids

    years = t.year.to_numpy()
    seen = (W_bid + W_win).tocoo()
    last = np.zeros(len(sid), dtype=int)
    np.maximum.at(last, seen.row, years[seen.col])

    prof = Profiles(cutoff_year, vec, tid, tb, X, sid, P_sup, P_win, W_win.tocsr(),
                    np.asarray(W_win.sum(1)).ravel().astype(int),
                    np.rint(np.asarray(W_bid.sum(1)).ravel()).astype(int), last,
                    bids_, normalize(B @ X).tocsr(), WB, BB)
    add_categories(prof, read_table("items"), BID_WEIGHT * W_bid + WIN_WEIGHT * W_win, B)
    return prof


# ---------------------------------------------------------------- product categories
CAT_TOP = 5            # categories kept when inferring them from a request's words
K_TERMS = 400          # words kept per class word-profile (keeps the model small)
KNN = 25               # similar past tenders used to infer a request's categories


def _top_per_row(M: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    M = M.tocsr()
    rows, cols, vals = [], [], []
    for r in range(M.shape[0]):
        s, e = M.indptr[r], M.indptr[r + 1]
        if e - s == 0:
            continue
        d, ix = M.data[s:e], M.indices[s:e]
        keep = np.argsort(-d)[:k]
        rows += [r] * len(keep)
        cols += ix[keep].tolist()
        vals += d[keep].tolist()
    return sparse.csr_matrix((vals, (rows, cols)), shape=M.shape)


def tender_categories(prof: Profiles, items: pd.DataFrame, tender_ids) -> sparse.csr_matrix:
    """Tender x category matrix from real item codes: share of the tender's item lines in each
    class (6-digit) and family (4-digit), L2-normalised. Tenders without codes get a zero row."""
    it = items[items.code.str.len() == 8]
    it = it[it.ocid.isin(set(tender_ids))]
    col = pd.Index(prof.cat_ids)
    rows = pd.Index(tender_ids).get_indexer(it.ocid)
    mats = []
    for n in (6, 4):
        c = col.get_indexer(it.code.str[:n])
        ok = (rows >= 0) & (c >= 0)
        mats.append(sparse.csr_matrix((np.ones(ok.sum()), (rows[ok], c[ok])),
                                      shape=(len(tender_ids), len(col))))
    C = normalize(mats[0], "l1") + normalize(mats[1], "l1")
    return normalize(C).tocsr()


def add_categories(prof: Profiles, items: pd.DataFrame, W_sup, B) -> None:
    """Category profiles for suppliers and buyers (from the real codes of the tenders they
    took part in), plus a word profile per class used to infer categories from free text."""
    it = items[(items.code.str.len() == 8) & items.ocid.isin(set(prof.tender_ids))]
    classes = np.array(sorted(it.code.str[:6].unique()))
    families = np.array(sorted(it.code.str[:4].unique()))
    prof.cat_ids = np.concatenate([classes, families])
    prof.n_classes = len(classes)
    fam_col = pd.Index(prof.cat_ids).get_indexer(pd.Series(classes).str[:4])
    prof.class_family = sparse.csr_matrix(
        (np.ones(len(classes)), (np.arange(len(classes)), fam_col)),
        shape=(len(classes), len(prof.cat_ids)))

    C = tender_categories(prof, items, prof.tender_ids)
    prof.C_ten = C.astype(np.float32)
    prof.P_cat = normalize(W_sup @ C).tocsr()
    prof.P_bcat = normalize(B @ C).tocsr()

    # word profile of each class: mean TF-IDF of all item lines with that class
    Xi = prof.vectorizer.transform(it.t)
    ci = pd.Index(classes).get_indexer(it.code.str[:6])
    A = sparse.csr_matrix((np.ones(len(ci)), (ci, np.arange(len(ci)))),
                          shape=(len(classes), len(ci)))
    prof.K = normalize(_top_per_row(normalize(A @ Xi), K_TERMS)).astype(np.float32).tocsr()


def infer_categories(prof: Profiles, Q: sparse.csr_matrix, top: int = CAT_TOP) -> sparse.csr_matrix:
    """Category vector of a request, from its words, as the sum of two guesses:
    1. item words: similarity to each class's word profile, best `top` classes (squared, so a
       clear winner dominates) plus their families. Best for full tender texts (2024: top
       family right 89% of the time vs 84%).
    2. similar past tenders: the real categories of the KNN most similar past tenders.
       Best for short requests (2024: 51% vs 26%), which rarely use item wording."""
    S = _top_per_row((Q @ prof.K.T).tocsr(), top)
    S.data = S.data ** 2
    S = normalize(S, "l1")
    full = sparse.hstack([S, sparse.csr_matrix((S.shape[0], len(prof.cat_ids) - prof.n_classes))])
    by_words = normalize(full + S @ prof.class_family)
    N = _top_per_row((Q @ prof.X.T).tocsr(), KNN)
    by_tenders = normalize(N @ prof.C_ten)
    return normalize(by_words + by_tenders).tocsr()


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


def slim(prof: Profiles) -> Profiles:
    """Smaller copy for deployment, same rankings:
    - drop the vectorizer's `stop_words_` (hundreds of thousands of discarded rare terms,
      kept by scikit-learn only for inspection; not used by transform)
    - store TF-IDF matrices as float32 and count matrices as uint16."""
    import copy
    p = copy.copy(prof)
    p.vectorizer = copy.copy(prof.vectorizer)
    if hasattr(p.vectorizer, "stop_words_"):
        p.vectorizer.stop_words_ = None
    p.vectorizer.dtype = np.float32
    for k in ("X", "P_sup", "P_win", "P_buy", "P_cat", "P_bcat", "K", "class_family", "C_ten"):
        if getattr(prof, k, None) is not None:
            setattr(p, k, getattr(prof, k).astype(np.float32))
    p.W_win = prof.W_win.astype(np.float32)
    p.WB = prof.WB.astype(np.uint16)
    p.BB = prof.BB.astype(np.uint16)
    p.tender_buyer = prof.tender_buyer.astype(np.int32)
    return p
