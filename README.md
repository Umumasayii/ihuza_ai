# Ihuza AI: find buyers for what you sell

*Ihuza* means "to connect" in Kinyarwanda. Ihuza AI helps a Rwandan business find the public
institutions that have bought products like its own, and helps a buyer find suppliers with a
track record in similar tenders. Every suggestion comes with the real past tenders behind it.
Built for the Government of Rwanda "AI for Public Good Challenge", use case #13 (MINICOM).

> Suggestions only. Ihuza ranks and shows evidence; it does not predict who will win. A person decides.

Live demo: https://ihuzaai.streamlit.app/ · Full write-up: [src/reports/Ihuza_ai_Project_Report.pdf](src/reports/Ihuza_ai_Project_Report.pdf)

## 1. Executive summary

- **Problem.** Public buyers in Rwanda publish thousands of goods tenders a year on Umucyo, but
  small and new firms rarely know which institutions buy what they sell, and buyers see the
  same few bidders.
- **What Ihuza does.** Two directions, one model:
  - *Find buyers* (supplier side): describe your products in English, French or Kinyarwanda,
    with no procurement history needed, or pick your registered business. Get up to 5 public
    buyers, each with its related past tenders, its most recent related purchase and a
    suggested next step.
  - *Find suppliers* (buyer side): describe a need or explore 2026 tenders. Get suppliers with
    evidence ("took part in 9 related tenders, won 3"), plus *emerging suppliers* and
    *woman-led* views.
- **Evidence it works** (tested once on data the model never saw; all figures below come from
  [`src/artifacts/metadata.json`](src/artifacts/metadata.json), [src/reports/evaluation.md](src/reports/evaluation.md)):

| Test | Ihuza | Best simple baseline |
|---|---|---|
| 2025 tenders: real winner in top 5 (1,584 tenders, ~4,400 candidates) | **35.3%** (v2: 33.5% [31.1, 35.9]) | 12.9% (buyer's usual winners) |
| Same, short one-line request | 28.6% (v2: 27.5%) | |
| 2026 tenders, deployed model (1,180 tenders) | **30.3%** (v2: 28.6%) | 5.0% (most popular firms) |
| Registered supplier: a real 2025 buyer in its top 5 (611 suppliers) | **47.6%** | |
| Describe my business (no history): the tender's real buyer in top 5, 2025 (1,904) | **47.2%** [44.9, 49.4] | 11.3% (buyers with most tenders) |
| Top-5 suggestions from the wrong trade, 2025, as shown in the app (lower is better) | **3.0%** (short requests 8.5%; v2 7.7%) | 30.3% (most popular firms) |

The live model is **v3**: v2 blended with a logistic regression (see section 3); v3 figures are
with the app's relevance filter on. Square brackets: 95% bootstrap intervals. Picking 5
suppliers at random finds the winner about 0.1% of the time.

## 2. Data

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0
(https://data.open-contracting.org/en/publication/145). Non-commercial use, with attribution.

- Goods tenders 2018-2025 for the model (18,367 tenders, 4,909 suppliers, 231 public buyers);
  2026 goods tenders (1,629, of which 1,180 awarded in the release) are kept unseen for checking.
- Used: tender descriptions, lot and item titles, UNSPSC item codes, procurement-plan lines,
  bidders, awards and award dates, supplier country.
- Not used: contract amounts (unreliable), and any contact data. Contact names, emails and phone
  numbers in the source are never read.
- Raw and processed data are never committed (`src/data/` is git-ignored). Tables and known data
  issues: [docs/data_dictionary.md](docs/data_dictionary.md).

## 3. How it works

1. **Profiles.** Each past tender becomes a TF-IDF word profile (description, plan line, lots,
   items) and a set of UNSPSC product categories. Each supplier gets the profile of the tenders
   it bid on (x1) and won (x3); each buyer the profile of the tenders it ran.
2. **Find suppliers.** Score = word match with all past tenders + word match with won tenders
   + 0.25 x category match + small history bonuses (bids for this buyer, past wins, recent
   activity). Weights were tuned on 2024 and fixed before the 2025 test. A supplier is shown
   only if it shares words *and* product categories with the request (no "pharmacy for
   computers"). This is **v2**.
   **v3 (live):** final score = 0.3 x a logistic regression + 0.7 x the v2 score (each scaled
   0-1 per request). The logistic regression was trained on 2023 winners (full texts and short
   requests) and reads v2's signals plus a BM25 word match and votes from the winners of the 50
   most similar past tenders; it re-scores the 300 most relevant suppliers
   (`src/ihuza/blend.py`). The emerging-supplier view and the buyer searches use v2 scoring.
   Rollback: `IHUZA_SCORER=v2`.
3. **Find buyers, registered business.** The supplier's profile is matched against the buyer
   profiles, plus the business's own history with each buyer.
4. **Find buyers, describe my business (cold start).** The description is matched against
   buyer profiles; a buyer is shown only if it ran at least one past goods tender whose wording
   is close (cosine >= 0.10). Weak descriptions therefore get fewer than 5 buyers, or a clear
   message, never filler. Business name, district and capacity are accepted but **not used for
   ranking**: the records hold no reliable buyer locations or contract sizes.
5. **Evidence.** For every suggestion, the real related past tenders (year, title, won or took
   part) are listed. Company profiles are built only from records, e.g. *"Won tenders that
   included notebook computers and tablet computers; 20 wins from 96 tenders taken part in
   since 2018; won most often from RISA and FONERWA; last active 2025"*.
6. **Languages.** A tested list of common Kinyarwanda and French product words is mapped to the
   English words used in tenders (`src/ihuza/lexicon.py`), e.g. *ibigori* -> maize.

Scores order suggestions; they are not probabilities and the app shows none.

## 4. Evaluation

Train on tenders up to year *t*-1, tune on *t*, test once on *t*+1: profiles 2018-2023 to tune
on 2024; profiles 2018-2024 to test on 2025; deployed profiles 2018-2025 checked on 2026.

- **Measures:** Hit@5/10, MRR, NDCG@5, Recall@5, Precision@5, off-category rate, coverage and
  exposure, with 95% bootstrap intervals and paired comparisons
  ([src/reports/evaluation.md](src/reports/evaluation.md), `python -m ihuza.pipeline.evaluate_extended`).
- **v2 vs v1:** no significant difference in Hit@5 (paired difference -0.8 points
  [-1.7, 0.2]); v2 cuts wrong-trade suggestions from 4.7% to 3.4% (unfiltered) and is the one
  that passes the wrong-trade regression tests.
- **v3 vs v2** ([src/reports/blend.md](src/reports/blend.md), notebooks/Model_comparison.ipynb):
  15 models from five families were compared (tune on 2024, test once on 2025); a learned
  logistic regression ranked first but showed more wrong-trade suggestions on short requests.
  Six fixes were compared on 2024 and the 0.3 blend kept. Paired difference v3 - v2, Hit@5:
  +1.8 points [+0.8, +2.7] on 2025 full texts, +1.1 [+0.1, +2.1] on short requests,
  +1.7 [+0.6, +2.7] on 2026. Trade-off: emerging firms fill 8.9% of top-5 slots instead of
  10.0% (-1.1 points [-1.4, -0.8]); the emerging-supplier view is unchanged.
- **Leakage check:** profiles are cut by tender start year, so 1.5% of training wins were
  awarded after the cutoff. Rebuilding the profiles without them changes Hit@5 by 0.2 points
  [-0.1, 0.5]: no material leakage.
- **Groups (2025 Hit@5, v2; v3 in brackets):** woman-led winners 21.1% [23.0%] (492 tenders);
  emerging winners (0-3 past wins) 6.9% [7.3%] (592); winners seen before 38.0% [40.0%]
  (1,396). 11.9% of tenders were won by firms with no past record, which no history-based ranker can suggest. "Emerging" means few past wins in
  the records, not firm size: the data has no SME status.
- **Emerging-supplier view:** among recently active firms with 0-3 wins, the real emerging
  winner is in the top 5 for 23.9% of such 2025 tenders (331). Five scoring variants were
  compared on 2024 and the best kept; the differences are within the intervals.
- **Exposure (v2):** emerging firms hold 9.8% of top-5 slots in the standard view (79.4% of
  suppliers); woman-led firms 23.0% (25.0% of suppliers).

## 5. Run it

```powershell
pip install -r requirements.txt
pip install -e .                        # the ihuza package from src/
python -m ihuza.pipeline.build_data            # raw CSVs -> src/data/processed (~4 min; needs src/data/raw/)
python -m ihuza.pipeline.train_model           # tune 2024, test 2025, save src/artifacts/ (~11 min)
python -m ihuza.pipeline.train_blend           # v3: logistic regression + blend, src/artifacts/blend.joblib (~2 min)
python -m ihuza.pipeline.build_db              # reference database: suppliers, buyers, 2026 tenders
python -m ihuza.pipeline.build_evidence        # evidence index for the explanations (~10 s)
python -m ihuza.pipeline.evaluate_extended     # intervals, leakage, cold start, 2026 (~1 min)
streamlit run src/ihuza/dashboard/streamlit_app.py      # dashboard at http://localhost:8501
uvicorn ihuza.api.main:app --reload           # API docs at http://127.0.0.1:8000/docs
python -m pytest -q                     # 108 tests
```

The dashboard runs the API in the same process. To call a separate API set
`IHUZA_API_URL=http://127.0.0.1:8000`.

## 6. API

| Endpoint | What it does |
|---|---|
| `GET /health`, `GET /version` | Status; model version, data counts, every published metric, measured latency |
| `GET /stats/overview` | Market overview: past tenders per year, busiest buyers, supplier counts, 2026 tenders by status and month (counts only) |
| `GET /suppliers?q=`, `GET /buyers?q=` | Search registered companies (likely individuals are not listed) and buyers |
| `GET /tenders/2026?q=` | 2026 goods tenders with their published status (`/tenders/open` kept as an alias) |
| `POST /match/business` | Business description -> up to 5 buyers with evidence and a next step |
| `POST /match/opportunities` | Products a business supplies -> the closest 2026 goods tenders, with shared words and published status; `status=not_awarded` filter |
| `POST /match/supplier` | Registered supplier -> buyers with its history and evidence |
| `POST /match/tender` | Tender (`ocid` or `text`) -> suppliers with evidence; `mode`, `woman_led_only` |
| `POST /feedback`, `GET /feedback/summary` | Helpful / not helpful; counts are public, comments admin-only |
| `GET /feedback/export`, `GET /monitoring` | Admin only (`X-Admin-Token` header) |

```json
POST /match/business
{"products": "Ifu y'ibigori, ibishyimbo n'amavuta yo guteka", "district": "Musanze"}
```

## 7. Privacy, security and governance

- **No contact data** is read or stored. 60 suppliers whose names look like individual persons
  are shown as *"Individual supplier (name withheld)"* and are not searchable by name.
- **Feedback is separate from the shipped data:** `src/artifacts/ihuza.db` is read-only reference
  data; feedback and request logs go to `src/data/runtime/feedback.db` (git-ignored, path set by
  `IHUZA_FEEDBACK_DB`). Comments, export and monitoring need `IHUZA_ADMIN_TOKEN`; with no token
  set they stay closed.
- **Rate limit:** `IHUZA_RATE_LIMIT` requests per minute per client (default off).
- Only the project's own `.joblib` files are loaded (pickle files can run code).
- Human oversight: suggestions only; no automatic decision, and no chance of winning is shown.
- CI: `.github/workflows/tests.yml` runs all tests on every push.

## 8. Deployment

Streamlit Community Cloud runs `src/ihuza/dashboard/streamlit_app.py` from this repository (needs the committed
`src/artifacts/`: model, metadata, `ihuza.db`, `evidence.joblib`). Set `IHUZA_ADMIN_TOKEN` as a
secret. The Docker image (`Dockerfile`) serves the dashboard or, with `SERVICE=api`, the API;
see [docs/deployment.md](docs/deployment.md). A free host resets the feedback file on restart:
download it from *Feedback -> Administrator* after each test session.

## 9. Limits

- A rank is not a chance of winning. Eligibility, prices, stock and capacity are not checked.
- Firms with no record cannot be suggested as suppliers (11.9% of 2025 tenders); *Describe my
  business* helps them find buyers instead.
- History favours established firms: emerging winners are found far less often (6.9%).
- The Kinyarwanda / French list covers common goods only; it is not a translator.
- 2026 status is as published in the data release; check Umucyo for the current status.
- Goods only; works and services tenders are not covered.
- The *describe my business* figure is a proxy (a tender's own first line used as the
  description); real business descriptions may be shorter or vaguer.
- No user-testing results are reported here yet; see [docs/user_feedback.md](docs/user_feedback.md).

## 10. Demo, pitch and pilot

- [docs/demo_script.md](docs/demo_script.md): 3-minute demo, 30-second pitch, opening and closing lines.
- [docs/judge_qa.md](docs/judge_qa.md): 15 likely questions with answers grounded in the results.
- [docs/pilot_plan.md](docs/pilot_plan.md): pilot design and impact indicators.

## 11. Future work

Multilingual sentence embeddings; services and works tenders; buyer procurement plans as
forward-looking signals; calibrated "worth a look" scores tested with users; alerts when a
matching tender is published; a fuller Kinyarwanda vocabulary built with users.

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
