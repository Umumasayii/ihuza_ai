"""Quick checks on the processed tables -> src/reports/data_summary.md (also printed)."""
from __future__ import annotations

import pandas as pd

from ihuza.load import ROOT, read_table

REPORT = ROOT / "src" / "reports" / "data_summary.md"
SHORT_TEXT = 25   # characters; below this a tender text is too thin to match on


def _md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def summarise() -> str:
    t, w, b = read_table("tenders"), read_table("winners"), read_table("bidders")
    s, by, sp = read_table("suppliers"), read_table("buyers"), read_table("split")
    t = t.assign(n_bidders=t.ocid.map(b.groupby("ocid").size()).fillna(0).astype(int),
                 n_winners=t.ocid.map(w.groupby("ocid").size()).fillna(0).astype(int),
                 text_len=t.text.str.len())
    L = ["# Data summary (goods tenders, 2018-2025)", "",
         "Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.", ""]

    # per year
    per_year = (t.groupby("year")
                 .agg(tenders=("ocid", "size"),
                      with_winner=("n_winners", lambda x: int((x > 0).sum())),
                      avg_bidders=("n_bidders", "mean"),
                      avg_winners=("n_winners", lambda x: x[x > 0].mean()),
                      empty_text=("text_len", lambda x: int((x == 0).sum())),
                      short_text=("text_len", lambda x: int(((x > 0) & (x < SHORT_TEXT)).sum())),
                      median_text_chars=("text_len", "median"))
                 .round(2).reset_index())
    L += ["## Goods tenders per year", "", _md(per_year), ""]
    has_w = t[t.n_winners > 0]
    L += [f"- All years: **{len(t):,}** tenders, **{len(has_w):,}** with at least one winner "
          f"({len(has_w)/len(t):.0%}).",
          f"- Average bidders per tender: **{t.n_bidders.mean():.2f}** "
          f"(tenders with any bidder: {t[t.n_bidders > 0].n_bidders.mean():.2f}).",
          f"- Average winners per tender (tenders with a winner): **{has_w.n_winners.mean():.2f}**; "
          f"{(has_w.n_winners > 1).mean():.0%} have more than one winner.",
          f"- Text: {(t.text_len == 0).mean():.1%} empty, "
          f"{((t.text_len > 0) & (t.text_len < SHORT_TEXT)).mean():.1%} under {SHORT_TEXT} chars, "
          f"median {t.text_len.median():.0f} chars.", ""]

    # top buyers / suppliers
    L += ["## Top 10 buyers by number of goods tenders", "",
          _md(by.head(10)[["buyer_name", "n_tenders"]]), ""]
    top_s = s.sort_values("n_wins", ascending=False).head(10)
    tot_w = len(w)
    top_s = top_s.assign(share_of_wins=(top_s.n_wins / tot_w * 100).round(2).astype(str) + "%")
    L += ["## Top 10 suppliers by wins", "",
          _md(top_s[["display_name", "is_company", "woman_led", "n_wins", "n_bids",
                     "share_of_wins"]]), "",
          f"- Total tender-winner pairs: {tot_w:,}. Top supplier holds "
          f"{s.n_wins.max()/tot_w:.1%}; top 10 hold {top_s.n_wins.sum()/tot_w:.1%}.", ""]

    # supplier mix
    n = len(s)
    winners_ = s[s.n_wins > 0]
    L += ["## Suppliers", "",
          f"- {n:,} suppliers (bid or won). Companies: **{s.is_company.sum():,} "
          f"({s.is_company.mean():.0%})**; likely individuals: **{(~s.is_company).sum():,} "
          f"({(~s.is_company).mean():.0%})**.",
          f"- Among the {len(winners_):,} suppliers that won at least once: companies "
          f"{winners_.is_company.mean():.0%}, individuals {(~winners_.is_company).mean():.0%}; "
          f"individuals hold {w.supplier_id.isin(s.supplier_id[~s.is_company]).mean():.0%} "
          f"of all wins.",
          f"- Woman-led: **{s.woman_led.sum():,} ({s.woman_led.mean():.0%})** of suppliers, "
          f"{winners_.woman_led.mean():.0%} of winners.", ""]

    # split + cold start
    train_ids = set(sp.ocid[sp.set == "train"])
    test_ids = set(sp.ocid[sp.set == "test"])
    seen = set(w.supplier_id[w.ocid.isin(train_ids)]) | set(b.supplier_id[b.ocid.isin(train_ids)])
    seen_won = set(w.supplier_id[w.ocid.isin(train_ids)])
    tw = w[w.ocid.isin(test_ids)]
    tender_any_seen = tw.assign(seen=tw.supplier_id.isin(seen)).groupby("ocid").seen.any()
    cold_pairs = 1 - tw.supplier_id.isin(seen).mean()
    test_t = t[t.ocid.isin(test_ids)]
    L += ["## Train / test split", "",
          f"- Train: **{len(train_ids):,}** tenders (2018-2024). "
          f"Test: **{len(test_ids):,}** tenders from 2025 with a winner "
          f"({len(tw):,} tender-winner pairs).",
          f"- 2025 winners seen in train (bid or won before): **{1 - cold_pairs:.1%}** of pairs "
          f"-> cold-start **{cold_pairs:.1%}**.",
          f"- Seen as a *past winner*: {tw.supplier_id.isin(seen_won).mean():.1%} of pairs.",
          f"- Test tenders where at least one winner was seen in train: "
          f"**{tender_any_seen.mean():.1%}** (upper bound for Hit@k).",
          f"- Distinct 2025 winning firms that are new: "
          f"{1 - pd.Series(tw.supplier_id.unique()).isin(seen).mean():.1%}.",
          f"- Test tenders with empty text: {(test_t.text_len == 0).sum()}, "
          f"under {SHORT_TEXT} chars: {((test_t.text_len > 0) & (test_t.text_len < SHORT_TEXT)).sum()}.",
          ""]
    return "\n".join(L)


def write_report() -> str:
    md = summarise()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(md, encoding="utf-8")
    return md


if __name__ == "__main__":
    print(write_report())
