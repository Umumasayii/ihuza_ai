"""Ihuza ranking model: score suppliers for a tender, and buyers for a supplier.

Score of supplier s for tender q (weights tuned on 2024):

    relevance = w_text   * cos(q, words of everything s bid on or won)
              + w_winsim * cos(q, words of what s won)
              + w_cat    * cos(categories of q, UNSPSC product categories s bid on or won)
    history   = w_buyer  * log(1 + past wins of s with this buyer)
              + w_bidbuy * log(1 + past bids of s with this buyer)
              + w_pop    * log(1 + past wins of s)
              + w_recent * [s was active in the last 2 years]
    score     = relevance + history

Relevance filter (v2, serving only): a supplier is shown only if it has some word match
AND has bid on or won in at least one of the request's product categories. In v1 a big,
busy supplier with no link to the request could still reach the top 5 through history
alone (e.g. a fuel company for 'paracetamol', pharmacies for 'tablet').
Tested and rejected: score = relevance x (1 + history). It hides those cases too, but
found fewer real 2024 winners (Hit@5 38% -> 33%), see src/reports/model_checks.md.

Baselines: popularity (past wins only) and text-only (no history).
Explanations are template sentences built only from facts in the data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from ihuza.load import clean_text
from ihuza.profiles import Profiles

FEATURES = ["text", "winsim", "cat", "buyer", "bidbuy", "pop", "recent"]
RELEVANCE = ("text", "winsim", "cat")
HISTORY = ("buyer", "bidbuy", "pop", "recent")

# Fixed scorers. "ihuza" weights are replaced by the tuned ones in train_model.py.
BASELINES = {
    "popularity": {"pop": 1.0},
    "text_only": {"text": 1.0},
}
# Words that carry no meaning in a reason sentence ("matches 'original', 'size'")
EXPLAIN_SKIP = {
    "original", "model", "modele", "voir", "specification", "specifications", "spec", "size",
    "set", "format", "bureau", "district", "office", "black", "white", "double", "type",
    "quality", "standard", "new", "box", "unit", "units", "per", "each", "pcs", "piece",
    "minimum", "maximum", "high", "good", "small", "big", "large", "medium", "pack", "required",
    "including", "include", "provide", "provided", "similar", "equivalent", "brand", "colour",
    "color", "capacity", "length", "width", "weight", "kg", "ml", "litre", "liters", "cm", "mm",
    "use", "used", "annual", "district", "sector", "staff", "materials", "material",
    "equipment", "equipments", "tools", "products", "product", "consumables", "accessories",
    "related", "different", "assorted", "according", "attached", "document", "tender",
    "re-advertisement", "readvertisement", "advertisement", "re-advertised", "re-advertise",
    "readvertised", "re-tender", "retender",
    # places and colours say nothing about what is sold
    "rwanda", "rwandan", "kigali", "province", "provincial", "northern", "southern", "eastern",
    "western", "nyarugenge", "gasabo", "kicukiro", "nyanza", "gisagara", "nyaruguru", "huye",
    "nyamagabe", "ruhango", "muhanga", "kamonyi", "karongi", "rutsiro", "rubavu", "nyabihu",
    "ngororero", "rusizi", "nyamasheke", "rulindo", "gakenke", "musanze", "burera", "gicumbi",
    "rwamagana", "nyagatare", "gatsibo", "kayonza", "kirehe", "ngoma", "bugesera",
    "blue", "red", "green", "yellow", "grey", "gray", "brown", "orange", "pink", "purple",
}


def _meaningful(term: str) -> bool:
    toks = term.split()
    return not all(t in EXPLAIN_SKIP for t in toks) and toks[0] not in EXPLAIN_SKIP \
        and toks[-1] not in EXPLAIN_SKIP and len(term) > 3


DEFAULT_WEIGHTS = {"text": 1.0, "winsim": 0.5, "cat": 0.5, "buyer": 0.1, "bidbuy": 0.02,
                   "pop": 0.02, "recent": 0.05}


# ---------------------------------------------------------------- features
def tender_features(prof: Profiles, Q: sparse.csr_matrix, buyer_idx: np.ndarray) -> dict:
    """Feature matrices (n_tenders x n_suppliers) for a batch of tender vectors Q."""
    n = Q.shape[0]
    f = {"text": (Q @ prof.P_sup.T).toarray().astype(np.float32),
         "winsim": (Q @ prof.P_win.T).toarray().astype(np.float32)}
    if getattr(prof, "K", None) is not None:
        from ihuza.profiles import infer_categories
        f["cat"] = (infer_categories(prof, Q) @ prof.P_cat.T).toarray().astype(np.float32)
    else:
        f["cat"] = np.zeros_like(f["text"])
    buyer = np.zeros((n, len(prof.supplier_ids)), np.float32)
    bidbuy = np.zeros_like(buyer)
    known = buyer_idx >= 0
    buyer[known] = np.log1p(prof.WB[:, buyer_idx[known]].T)
    bidbuy[known] = np.log1p(prof.BB[:, buyer_idx[known]].T)
    f["buyer"], f["bidbuy"] = buyer, bidbuy
    # supplier-level priors are 1 x n_suppliers and broadcast across tenders
    f["pop"] = np.log1p(prof.n_wins).astype(np.float32)[None, :]
    f["recent"] = (prof.last_year >= prof.cutoff_year - 1).astype(np.float32)[None, :]
    return f


def _wsum(f: dict, weights: dict, keys) -> np.ndarray | None:
    out = None
    for k in keys:
        w = weights.get(k, 0.0)
        if w:
            term = w * f[k]
            out = term if out is None else out + term
    return out


def combine(f: dict, weights: dict, form: str = "additive") -> np.ndarray:
    """form="additive"   relevance + history          (used by the app)
       form="multiply"   relevance * (1 + history)    (tested alternative, see docstring)
    With no relevance weights (popularity / incumbent baselines) the score is history alone."""
    shape = (f["text"].shape[0], f["text"].shape[1])
    rel, hist = _wsum(f, weights, RELEVANCE), _wsum(f, weights, HISTORY)
    if rel is None and hist is None:
        return np.zeros(shape, np.float32)
    if rel is None:
        out = hist
    elif hist is None:
        out = rel
    elif form == "multiply":
        out = rel * (1.0 + hist)
    else:
        out = rel + hist
    return np.broadcast_to(out, shape).copy()


def relevance(f: dict, weights: dict) -> np.ndarray:
    shape = (f["text"].shape[0], f["text"].shape[1])
    rel = _wsum(f, weights, RELEVANCE)
    return np.zeros(shape, np.float32) if rel is None else np.broadcast_to(rel, shape).copy()


# ---------------------------------------------------------------- model
@dataclass
class IhuzaModel:
    prof: Profiles
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    supplier_names: dict = field(default_factory=dict)     # supplier_id -> display name
    supplier_flags: pd.DataFrame | None = None             # is_company, woman_led by supplier_id
    buyer_names: dict = field(default_factory=dict)
    version: str = "ihuza-v2"

    # ---- helpers
    def _sidx(self) -> dict:
        if not hasattr(self, "_sidx_cache"):
            self._sidx_cache = {s: i for i, s in enumerate(self.prof.supplier_ids)}
        return self._sidx_cache

    def _bidx(self, buyer_id) -> int:
        if buyer_id is None:
            return -1
        hit = np.flatnonzero(self.prof.buyer_ids == buyer_id)
        return int(hit[0]) if len(hit) else -1

    def _buyer_sizes(self) -> np.ndarray:
        if not hasattr(self, "_bsize_cache"):
            tb = self.prof.tender_buyer
            self._bsize_cache = np.bincount(tb[tb >= 0], minlength=len(self.prof.buyer_ids))
        return self._bsize_cache

    def _terms(self) -> np.ndarray:
        if not hasattr(self, "_terms_cache"):
            self._terms_cache = self.prof.vectorizer.get_feature_names_out()
        return self._terms_cache

    def request_text(self, text: str, expand: bool = False) -> str:
        """Cleaned request text. expand=True adds English equivalents of known
        Kinyarwanda / French product words (lexicon.py); used for typed requests only, so
        tender texts are matched exactly as in the evaluation."""
        if expand:
            from ihuza.lexicon import expand as _expand
            text = _expand(text)[0]
        return clean_text(text)

    def vectorize(self, text: str, expand: bool = False) -> sparse.csr_matrix:
        """TF-IDF vector of a request (see request_text)."""
        return self.prof.vectorizer.transform([self.request_text(text, expand)]).tocsr()

    # Optional v3 scorer (ihuza.blend.Blend), attached by the API when
    # src/artifacts/blend.joblib is present; None = v2 scoring.
    blend = None

    # ---- tender -> suppliers
    MODES = ("standard", "new_suppliers")
    MIN_BUYER_TENDERS = 5      # buyers suggested to a supplier need at least 5 goods tenders
    EMERGING_MAX_WINS = 3      # "new suppliers" = 0-3 past wins
    ACTIVE_YEARS = 2           # ... and seen bidding in the last 2 years

    def rank_suppliers(self, text: str, buyer_id: str | None = None, k: int = 5,
                       mode: str = "standard", woman_led_only: bool = False,
                       expand: bool = False) -> list[dict]:
        """Top-k suppliers for a tender text.

        mode="standard"       tuned weights (text + history), all known suppliers; blended
                              with the logistic regression when self.blend is set (v3)
        mode="new_suppliers"  only recently active suppliers with 0-3 past wins (history
                              favours incumbents), scored with EMERGING_WEIGHTS
        """
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        q = self.vectorize(text, expand)
        if q.nnz == 0:
            return []
        p = self.prof
        b = self._bidx(buyer_id)
        f = tender_features(p, q, np.array([b]))
        rel = relevance(f, self.weights)[0]
        keep = self.relevant(rel, f)
        blended = mode == "standard" and self.blend is not None
        if blended:
            # v3: 0.3 x logistic regression + 0.7 x v2 (ihuza/blend.py)
            score = self.blend.score(p, q, [self.request_text(text, expand)], f, self.weights,
                                     keep[None, :])[0]
        elif mode == "standard":
            score = combine(f, self.weights)[0]
        else:
            # emerging firms have little history, so rank on relevance (+ the weights in
            # EMERGING_WEIGHTS, chosen on 2024; see src/reports/evaluation.md)
            ew = self.weights if self.EMERGING_WEIGHTS == "standard" else self.EMERGING_WEIGHTS
            score = combine(f, ew)[0] if ew else rel.copy()
            keep = (p.n_wins <= self.EMERGING_MAX_WINS) & \
                   (p.last_year >= p.cutoff_year - self.ACTIVE_YEARS + 1)
            score[~keep] = -np.inf
        if woman_led_only and self.supplier_flags is not None:
            wl = self.supplier_flags.woman_led.reindex(p.supplier_ids).fillna(False).to_numpy()
            score[~wl] = -np.inf
        score[~keep] = -np.inf
        # v3 scores of weakly related suppliers (outside the 300 re-scored) are negative but
        # still pass the relevance filter, exactly as in the evaluation
        top = [i for i in np.argsort(-score)[:k]
               if np.isfinite(score[i]) and (blended or score[i] > 0)]
        return [self._supplier_result(i, score[i], q, b, f) for i in top]

    # A supplier is shown only if it is about the request (thresholds set on 2024, see
    # src/reports/model_checks.md; the hold-out metrics rank everyone, so the filter cannot
    # flatter them):
    MIN_TEXT = 0.02        # some word match (text or win-text cosine)
    MIN_CAT = 0.02         # some overlap with the request's product categories

    def relevant(self, rel: np.ndarray, f: dict) -> np.ndarray:
        """Mask (n_suppliers,) of suppliers relevant enough to show for one request."""
        text = np.maximum(f["text"][0], f["winsim"][0]) if "text" in f else rel
        ok = text >= self.MIN_TEXT
        cat = f.get("cat")
        if cat is not None and float(cat.max()) > 0:   # categories known for this request
            ok &= cat[0] >= self.MIN_CAT
        return ok

    def _supplier_result(self, i, score, q, b, f) -> dict:
        p = self.prof
        sid = p.supplier_ids[i]
        row = {"supplier_id": sid, "name": self.supplier_names.get(sid, sid),
               "score": round(float(score), 4), "reason": self.explain(i, q, b),
               "past_wins": int(p.n_wins[i]), "past_bids": int(p.n_bids[i]),
               "last_active": int(p.last_year[i])}
        if self.supplier_flags is not None and sid in self.supplier_flags.index:
            fl = self.supplier_flags.loc[sid]
            row.update(woman_led=bool(fl.woman_led), is_company=bool(fl.is_company))
        return row

    def explain(self, i: int, q: sparse.csr_matrix, b: int, max_terms: int = 3) -> str:
        """One line, built only from facts in the data."""
        p = self.prof
        parts = []
        # similar past wins: won tenders whose text is close to this tender
        won = p.W_win[i].indices
        if len(won):
            sims = (p.X[won] @ q.T).toarray().ravel()
            n_sim = int((sims >= 0.2).sum())
            if n_sim:
                parts.append(f"won {n_sim} similar tender{'s' if n_sim > 1 else ''} before")
        if b >= 0 and p.WB[i, b] > 0:
            n = int(p.WB[i, b])
            parts.append(f"won {n} past tender{'s' if n > 1 else ''} from this buyer")
        elif b >= 0 and p.BB[i, b] > 0:
            n = int(p.BB[i, b])
            parts.append(f"bid {n} time{'s' if n > 1 else ''} for this buyer")
        if not parts and p.n_wins[i]:
            parts.append(f"{int(p.n_wins[i])} past win{'s' if p.n_wins[i] > 1 else ''} in total")
        # shared words: strongest terms present in both the tender and the supplier's history
        overlap = q.multiply(p.P_sup[i]).tocsr()
        if overlap.nnz:
            terms = self._terms()
            order = np.argsort(-overlap.data)
            picked: list[str] = []
            for j in order:
                t = terms[overlap.indices[j]]
                if _meaningful(t) and not any(t in x or x in t for x in picked):
                    picked.append(t)
                if len(picked) == max_terms:
                    break
            if picked:
                parts.append("matches " + ", ".join(f"'{t}'" for t in picked) + " in this tender")
        s = "; ".join(parts) or "similar wording to its past bids"
        return s[0].upper() + s[1:] + "."

    # Emerging-supplier view scoring, chosen on 2024 among 5 variants (src/reports/evaluation.md):
    # "standard" = the tuned weights, applied within the emerging pool; None = relevance only.
    # 2025: 23.9% vs 23.3% Hit@5 for relevance only (difference not significant).
    EMERGING_WEIGHTS: dict | str | None = "standard"

    # ---- business description -> buyers (cold start: no procurement history needed)
    # chosen on 2024 (src/reports/evaluation.md): 2025 proxy Hit@5 47.2% vs 11.3% for the
    # buyers with most tenders
    BUSINESS_RELATED_MIN = 0.10   # a buyer must have run at least one past tender this close
    BUSINESS_WEIGHTS = {"sim": 1.0, "cat": 0.0, "related": 0.05}

    def rank_buyers_for_text(self, text: str, k: int = 5, expand: bool = True) -> list[dict]:
        """Public buyers for a business that describes what it supplies. Uses only the
        request words, the product categories guessed from them and the buyers' past
        tenders; no supplier history, location or capacity. A buyer is returned only if it
        ran at least one past goods tender whose wording is close to the description, so
        weak descriptions get fewer (or no) suggestions instead of made-up ones."""
        q = self.vectorize(text, expand)
        if q.nnz == 0:
            return []
        p = self.prof
        w = self.BUSINESS_WEIGHTS
        sim = (p.P_buy @ q.T).toarray().ravel()
        if getattr(p, "K", None) is not None and w.get("cat"):
            from ihuza.profiles import infer_categories
            cq = infer_categories(p, q)
            sim = sim + w["cat"] * (p.P_bcat @ cq.T).toarray().ravel()
        tsim = (p.X @ q.T).toarray().ravel()
        close = tsim >= self.BUSINESS_RELATED_MIN
        tb = p.tender_buyer
        related = np.bincount(tb[close & (tb >= 0)], minlength=len(p.buyer_ids))
        score = sim + w.get("related", 0.0) * np.log1p(related)
        score[(related == 0) | (self._buyer_sizes() < self.MIN_BUYER_TENDERS)] = -np.inf
        top = [j for j in np.argsort(-score)[:k] if np.isfinite(score[j])]
        out = []
        for j in top:
            bid = p.buyer_ids[j]
            out.append({"buyer_id": bid, "name": self.buyer_names.get(bid, bid),
                        "score": round(float(score[j]), 4),
                        "similarity": round(float(sim[j]), 3),
                        "related_tenders": int(related[j]),
                        "terms": self._shared_term_list(p.P_buy[j], q)})
        return out

    # ---- supplier -> buyers
    def rank_buyers(self, supplier_id: str, k: int = 5) -> list[dict]:
        i = self._sidx().get(supplier_id)
        if i is None:
            return []
        p = self.prof
        sim = (p.P_buy @ p.P_sup[i].T).toarray().ravel()
        if getattr(p, "P_bcat", None) is not None:
            sim = sim + self.weights.get("cat", 0.0) * (p.P_bcat @ p.P_cat[i].T).toarray().ravel()
        score = sim + self.weights.get("buyer", 0.1) * np.log1p(p.WB[i].astype(np.float32)) \
                    + self.weights.get("bidbuy", 0.02) * np.log1p(p.BB[i].astype(np.float32))
        # buyers with very few tenders have noisy profiles: only suggest them if already known
        n_tenders = self._buyer_sizes()
        score[(n_tenders < self.MIN_BUYER_TENDERS) & (p.WB[i] == 0)] = -np.inf
        top = np.argsort(-score)[:k]
        out = []
        for j in top:
            bid = p.buyer_ids[j]
            wins, bids = int(p.WB[i, j]), int(p.BB[i, j])
            if wins:
                hist = f"you won {wins} of its past tenders"
            elif bids:
                hist = f"you bid {bids} time{'s' if bids > 1 else ''} but have not won yet"
            else:
                hist = "a new buyer for you"
            n_t = int(n_tenders[j])
            terms = self._shared_terms(p.P_buy[j], p.P_sup[i])
            reason = f"Buys what you sell ({terms}); {n_t} goods tenders so far; {hist}."
            out.append({"buyer_id": bid, "name": self.buyer_names.get(bid, bid),
                        "score": round(float(score[j]), 4), "similarity": round(float(sim[j]), 3),
                        "past_wins": wins, "past_bids": bids, "reason": reason})
        return out

    def _shared_term_list(self, a, b, k: int = 3) -> list[str]:
        """Strongest meaningful words present in both a and b."""
        ov = a.multiply(b).tocsr()
        if not ov.nnz:
            return []
        terms = self._terms()
        picked: list[str] = []
        for j in np.argsort(-ov.data):
            t = terms[ov.indices[j]]
            if _meaningful(t) and not any(t in x or x in t for x in picked):
                picked.append(t)
            if len(picked) == k:
                break
        return picked

    def _shared_terms(self, a, b, k: int = 3) -> str:
        picked = self._shared_term_list(a, b, k)
        return ", ".join(f"'{t}'" for t in picked) or "related items"

    def __getstate__(self):   # don't pickle caches
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_cache")}
