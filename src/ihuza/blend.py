"""Ihuza v3 scorer: v2 blended with a learned logistic regression (tender -> suppliers).

    final = 0.3 x LR score + 0.7 x v2 score      (each scaled 0-1 within one request)

The logistic regression reads 9 signals per (request, supplier): the 7 v2 features
(text, winsim, cat, buyer, bidbuy, pop, recent) plus
    knn   votes from the winners of the 50 past tenders most similar to the request
    bm25  BM25 word match between the request and everything the supplier bid on or won
It only re-scores the 300 most relevant suppliers of a request (text + winsim + 0.25 x cat);
the others keep a score below every candidate. Suppliers that fail the app's relevance
filter are scaled to 0 before blending, so the filter decides who can be shown.

Trained on 2023 tenders (profiles 2018-2022), full texts and short one-line requests; the
blend share 0.3 was chosen on 2024 among six fixes; tested once on 2025 and 2026
(notebooks/Model_comparison.ipynb, sections 7-9; src/reports/blend.md).
Built by:  python -m ihuza.pipeline.train_blend
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from ihuza.profiles import Profiles
from ihuza.rank import combine

FEATS = ["text", "winsim", "cat", "buyer", "bidbuy", "pop", "recent", "knn", "bm25"]
N_CAND = 300          # suppliers re-scored per request
KNN = 50              # similar past tenders that vote
CAND_CAT = 0.25       # weight of categories when picking candidates
LAM = 0.3             # share of the logistic regression in the blend (chosen on 2024)


def bm25(TF: sparse.csr_matrix, k1: float = 1.2, b: float = 0.75) -> sparse.csr_matrix:
    """BM25 weight of every (document, word): idf * tf*(k1+1) / (tf + k1*(1-b+b*len/avg))."""
    TF = TF.tocsr().astype(np.float32)
    doc_len = np.asarray(TF.sum(1)).ravel()
    avg_len = doc_len.mean()
    df = np.asarray((TF > 0).sum(0)).ravel()
    idf = np.log(1 + (TF.shape[0] - df + 0.5) / (df + 0.5))
    rows = np.repeat(np.arange(TF.shape[0]), np.diff(TF.indptr))
    tf = TF.data
    TF.data = (idf[TF.indices] * tf * (k1 + 1) /
               (tf + k1 * (1 - b + b * doc_len[rows] / avg_len))).astype(np.float32)
    return TF


def counter(prof: Profiles) -> CountVectorizer:
    """Word counts with exactly the TF-IDF vocabulary and tokenizer of the profiles."""
    return CountVectorizer(analyzer=prof.vectorizer.build_analyzer(),
                           vocabulary=prof.vectorizer.vocabulary_)


def build_bm25(prof: Profiles, tender_texts: pd.Series, bidders: pd.DataFrame):
    """BM25 matrices for the profiles' tenders and suppliers (bid on or won)."""
    TF_ten = counter(prof).transform(tender_texts.reindex(prof.tender_ids).fillna(""))
    r = pd.Index(prof.supplier_ids).get_indexer(bidders.supplier_id)
    c = pd.Index(prof.tender_ids).get_indexer(bidders.ocid)
    ok = (r >= 0) & (c >= 0)
    A = sparse.csr_matrix((np.ones(ok.sum(), np.float32), (r[ok], c[ok])),
                          shape=(len(prof.supplier_ids), len(prof.tender_ids)))
    A = ((A + prof.W_win) > 0).astype(np.float32)
    return bm25(TF_ten), bm25(A @ TF_ten)


def _max_norm(M: np.ndarray) -> np.ndarray:
    m = M.max(1, keepdims=True)
    return np.divide(M, m, out=np.zeros_like(M), where=m > 0)


def _top_k_rows(S: np.ndarray, k: int) -> sparse.csr_matrix:
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(S.shape[0]), k)
    vals = np.take_along_axis(S, idx, axis=1).ravel()
    return sparse.csr_matrix((vals, (rows, idx.ravel())), shape=S.shape)


def _scale01(M: np.ndarray, keep: np.ndarray) -> np.ndarray:
    M = np.where(keep, M, 0)
    m = M.max(1, keepdims=True)
    return np.divide(M, m, out=np.zeros_like(M, dtype=np.float64), where=m > 0)


@dataclass
class Blend:
    estimator: object                     # sklearn pipeline: StandardScaler + LogisticRegression
    bm25_tenders: sparse.csr_matrix       # n_tenders x vocabulary
    bm25_suppliers: sparse.csr_matrix     # n_suppliers x vocabulary
    lam: float = LAM
    version: str = "ihuza-v3"

    # ---- signals
    def learned_features(self, prof: Profiles, Q: sparse.csr_matrix, texts, f: dict) -> dict:
        """The 9 signals for a batch of requests (Q = TF-IDF rows, texts = cleaned text)."""
        shape = f["text"].shape
        F = {k: np.broadcast_to(f[k], shape) for k in FEATS[:7]}
        # products written as (big matrix @ small.T).T so the big row-stored matrices are
        # never converted (same numbers, much faster for one request)
        S = (prof.X @ Q.T).T.toarray().astype(np.float32)        # request x past tender
        votes = (prof.W_win @ _top_k_rows(S, KNN).T).T
        F["knn"] = _max_norm(np.asarray(votes.todense(), dtype=np.float32))
        Qc = counter(prof).transform(list(texts)).tocsr().astype(np.float32)
        Qc.data[:] = 1.0                                          # each request word once
        bm = (self.bm25_suppliers @ Qc.T).T
        F["bm25"] = _max_norm(np.asarray(bm.todense(), dtype=np.float32))
        return F

    def lr_scores(self, prof: Profiles, Q, texts, f: dict) -> np.ndarray:
        """Logistic-regression probability for the top-N_CAND candidates of each request;
        every other supplier gets a value below all candidates."""
        F = self.learned_features(prof, Q, texts, f)
        rel = F["text"] + F["winsim"] + CAND_CAT * F["cat"]
        n = min(N_CAND, rel.shape[1] - 1)
        cand = np.argpartition(-rel, n, axis=1)[:, :n]
        out = (rel * 1e-3 - 10).astype(np.float32)
        rows = np.repeat(np.arange(cand.shape[0]), n)
        X = np.column_stack([F[k][rows, cand.ravel()] for k in FEATS]).astype(np.float32)
        out[rows, cand.ravel()] = self.estimator.predict_proba(X)[:, 1]
        return out

    # ---- final score
    def score(self, prof: Profiles, Q, texts, f: dict, weights: dict,
              keep: np.ndarray) -> np.ndarray:
        """Blended score (n_requests x n_suppliers). keep = the app's relevance filter."""
        lr = self.lr_scores(prof, Q, texts, f)
        v2 = combine(f, weights)
        return self.lam * _scale01(lr, keep) + (1 - self.lam) * _scale01(v2, keep)
