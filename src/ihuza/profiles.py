"""Buyer and supplier profiles built from tender text + bid/win history.

    buyer profile    = TF-IDF of everything the buyer tendered for
    supplier profile = TF-IDF of everything the firm bid on (weight 1) or won (weight 3)

Profiles only use tenders with year <= cutoff_year, so the 2025 test stays unseen.
Also attaches a "Made in Rwanda" flag (RSB logo directory, fuzzy name match) when that
file is present in data/raw/.

Run:  python -m ihuza.profiles      (with PYTHONPATH=src)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from ihuza.load import OUT, RAW, read_processed

WIN_WEIGHT = 3.0   # a win says more about what a firm does than a bid
BID_WEIGHT = 1.0

# English + common French + procurement boilerplate
STOP = list(ENGLISH_STOP_WORDS | {
    "de", "la", "le", "les", "des", "du", "et", "en", "pour", "au", "aux", "un", "une", "sur",
    "supply", "supplies", "delivery", "provision", "acquisition", "purchase", "framework",
    "contract", "tender", "lot", "lots", "item", "items", "various", "services", "service",
    "goods", "manner", "year", "fiscal", "fy", "pcs", "pc", "piece", "pieces", "each", "ea",
})


@dataclass
class Profiles:
    cutoff_year: int
    vectorizer: TfidfVectorizer
    tender_ids: np.ndarray               # train tenders, rows of X
    X: sparse.csr_matrix                 # train tender TF-IDF
    supplier_ids: np.ndarray
    P_sup: sparse.csr_matrix             # supplier profiles (L2-normalised)
    buyer_ids: np.ndarray
    P_buy: sparse.csr_matrix             # buyer profiles (L2-normalised)
    suppliers: pd.DataFrame              # one row per supplier_id, same order as supplier_ids
    buyers: pd.DataFrame                 # one row per buyer_id, same order as buyer_ids
    wins_buyer: pd.Series                # (supplier_id, buyer_id) -> n past wins
    wins_family: pd.Series               # (supplier_id, family) -> n past wins
    family_names: dict = field(default_factory=dict)
    mir_available: bool = False

    def sup_index(self) -> dict:
        return {s: i for i, s in enumerate(self.supplier_ids)}

    def buy_index(self) -> dict:
        return {b: i for i, b in enumerate(self.buyer_ids)}


# ---------------------------------------------------------------- Made in Rwanda
_LEGAL = re.compile(r"\b(ltd|limited|sarl|s\.?a\.?r\.?l|plc|co|company|inc|rwanda|group|"
                    r"industries|industry|enterprise|enterprises|et|and|the)\b")


def _norm_name(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    return re.sub(r"\s+", " ", _LEGAL.sub(" ", s)).strip()


def find_mir_file() -> Path | None:
    for p in RAW.rglob("*"):
        n = p.name.lower()
        if p.suffix.lower() in {".csv", ".xlsx", ".xls"} and (
                ("made" in n and "rwanda" in n) or "rsb" in n or "mir" in n):
            return p
    return None


def made_in_rwanda_flags(names: pd.Series, threshold: int = 92) -> tuple[pd.Series, bool]:
    """Flag firms whose name fuzzily matches a company in the RSB logo directory."""
    path = find_mir_file()
    if path is None:
        return pd.Series(False, index=names.index), False
    from rapidfuzz import fuzz, process
    mir = pd.read_excel(path) if path.suffix.lower() != ".csv" else pd.read_csv(path)
    mir = mir[[c for c in mir.columns if not re.search(r"contact|phone|tel|mail", c, re.I)]]
    name_col = next(c for c in mir.columns if re.search(r"company|name|enterprise", c, re.I))
    choices = [n for n in mir[name_col].dropna().map(_norm_name).unique() if len(n) >= 3]
    normed = names.map(_norm_name)
    flags = normed.map(lambda n: bool(n) and len(n) >= 3 and process.extractOne(
        n, choices, scorer=fuzz.token_sort_ratio, score_cutoff=threshold) is not None)
    return flags, True


# ---------------------------------------------------------------- profiles
def _indicator(rows: pd.Series, cols: pd.Series, weights, row_ids, col_ids) -> sparse.csr_matrix:
    ri = pd.Index(row_ids).get_indexer(rows)
    ci = pd.Index(col_ids).get_indexer(cols)
    ok = (ri >= 0) & (ci >= 0)
    return sparse.csr_matrix((np.asarray(weights, float)[ok], (ri[ok], ci[ok])),
                             shape=(len(row_ids), len(col_ids)))


def build_profiles(data: dict | None = None, cutoff_year: int = 2024) -> Profiles:
    data = data or read_processed()
    t, bids, awards = data["tenders"], data["bids"], data["awards"]
    train = t[t.year <= cutoff_year].reset_index(drop=True)
    tender_ids = train.ocid.to_numpy()

    vec = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), min_df=3, max_df=0.4,
                          sublinear_tf=True, max_features=60_000,
                          token_pattern=r"(?u)\b[a-zà-ÿ][a-zà-ÿ0-9\-]{2,}\b")
    X = vec.fit_transform(train.text.fillna(""))

    # supplier profiles: weighted sum of the tenders they bid on / won
    b = bids[bids.ocid.isin(tender_ids)]
    a = awards[awards.ocid.isin(tender_ids)]
    supplier_ids = np.array(sorted(set(b.supplier_id) | set(a.supplier_id)))
    W = (_indicator(b.supplier_id, b.ocid, np.full(len(b), BID_WEIGHT), supplier_ids, tender_ids)
         + _indicator(a.supplier_id, a.ocid, np.full(len(a), WIN_WEIGHT), supplier_ids, tender_ids))
    P_sup = normalize(W @ X)

    # buyer profiles
    buyer_ids = np.array(sorted(train.buyer_id.dropna().unique()))
    Bm = _indicator(train.buyer_id, train.ocid, np.ones(len(train)), buyer_ids, tender_ids)
    P_buy = normalize(Bm @ X)

    # history stats
    a_meta = a.merge(train[["ocid", "buyer_id", "families"]], on="ocid")
    wins_buyer = a_meta.groupby(["supplier_id", "buyer_id"]).size().rename("n")
    fam = a_meta[["supplier_id", "families"]].explode("families").dropna()
    wins_family = fam.groupby(["supplier_id", "families"]).size().rename("n")
    wins_family.index = wins_family.index.set_names(["supplier_id", "family"])

    sup = (data["suppliers"].set_index("supplier_id").reindex(supplier_ids))
    sup["name"] = sup["name"].fillna(
        pd.concat([b, a]).drop_duplicates("supplier_id").set_index("supplier_id").supplier_name)
    sup["n_bids"] = b.groupby("supplier_id").size().reindex(supplier_ids).fillna(0).astype(int)
    sup["n_wins"] = a.groupby("supplier_id").size().reindex(supplier_ids).fillna(0).astype(int)
    sup["n_buyers_won"] = a_meta.groupby("supplier_id").buyer_id.nunique() \
                                .reindex(supplier_ids).fillna(0).astype(int)
    sup["woman_led"] = sup.woman_led.fillna(False).astype(bool)
    sup["made_in_rwanda"], mir_ok = made_in_rwanda_flags(sup["name"])
    sup = sup.reset_index()

    buyers = (train.groupby("buyer_id")
                   .agg(buyer_name=("buyer_name", lambda s: s.mode().iat[0]),
                        n_tenders=("ocid", "size"))
                   .reindex(buyer_ids).reset_index())

    fam_names = dict(zip(data["families"].family, data["families"].family_name))
    return Profiles(cutoff_year, vec, tender_ids, X.tocsr(), supplier_ids, P_sup.tocsr(),
                    buyer_ids, P_buy.tocsr(), sup, buyers, wins_buyer, wins_family,
                    fam_names, mir_ok)


def profiles_path(cutoff_year: int) -> Path:
    return OUT / f"profiles_upto{cutoff_year}.joblib"


def get_profiles(cutoff_year: int = 2024, rebuild: bool = False) -> Profiles:
    path = profiles_path(cutoff_year)
    if path.exists() and not rebuild:
        return joblib.load(path)
    prof = build_profiles(cutoff_year=cutoff_year)
    joblib.dump(prof, path, compress=3)
    return prof


def top_terms(prof: Profiles, row, k: int = 8) -> list[str]:
    """Strongest TF-IDF terms of one profile row (for display/explanations)."""
    row = row.tocsr()
    if row.nnz == 0:
        return []
    terms = prof.vectorizer.get_feature_names_out()
    order = np.argsort(row.data)[::-1][:k]
    return [terms[row.indices[i]] for i in order]


if __name__ == "__main__":
    for cy in (2024, 2025):   # 2024 = evaluation, 2025 = app (uses all history)
        p = get_profiles(cy, rebuild=True)
        print(f"cutoff {cy}: {len(p.tender_ids):,} tenders, vocab {len(p.vectorizer.vocabulary_):,}, "
              f"{len(p.supplier_ids):,} suppliers, {len(p.buyer_ids)} buyers, "
              f"Made-in-Rwanda list found: {p.mir_available}")
    s = p.suppliers.sort_values("n_wins", ascending=False).head(5)
    idx = p.sup_index()
    for _, r in s.iterrows():
        print(f"  {r['name'][:40]:40s} wins={r.n_wins:3d} bids={r.n_bids:3d} "
              f"terms={top_terms(p, p.P_sup[idx[r.supplier_id]], 6)}")
