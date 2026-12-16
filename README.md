# Ihuza_ai: matching Rwandan SMEs with buyers

*Ihuza* means "to connect" in Kinyarwanda. Ihuza_ai ranks and explains suitable public buyers for each
supplier (SME), and suitable suppliers for each tender, using Rwanda's open procurement data.
Built for the Government of Rwanda "AI for Public Good Challenge", use case #13 (MINICOM).

> The AI only suggests; a person decides.

**Status:** model v2, evaluation, API, dashboard and 63 tests working; Docker deployment ready (see [docs/deployment.md](docs/deployment.md)); demo script and user-testing plan in [docs/](docs/).
Full write-up: [reports/Ihuza_ai_Project_Report.pdf](reports/Ihuza_ai_Project_Report.pdf).

## Data
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0
(https://data.open-contracting.org/en/publication/145). Raw data is not in this repo.

Put the bulk file `rwanda_bulk_full.csv.tar.gz` in `data/raw/`, then:

```powershell
pip install -r requirements.txt
pip install -e .               # installs the ihuza package from src/
python scripts/build_data.py   # raw CSVs -> data/processed/*.parquet + reports/data_summary.md (~4 min)
python scripts/train_model.py  # tune on 2024, test on 2025, save artifacts/ + reports/results.md (~11 min)
python scripts/build_db.py     # SQLite: suppliers, buyers, unseen 2026 tenders, feedback (~40 s)
python scripts/check_2026.py   # deployed model on unseen 2026 tenders -> reports/check_2026.md
python scripts/make_report_pdf.py   # -> reports/Ihuza_ai_Project_Report.pdf
```

## Dashboard

```powershell
streamlit run app/streamlit_app.py     # opens http://localhost:8501
```

Four tabs:
- **Tender → suppliers:** pick an unseen 2026 tender (✅ = already awarded, so the real winner is shown after matching) or describe what is needed. Get the top suppliers with one-line reasons and 👍/👎 feedback. Options: *New suppliers (0–3 past wins)* and *Woman-led only*.
- **Supplier → buyers:** pick a supplier and get the public buyers that buy what it sells, with its history with each.
- **Results & how it works:** the 2025 test results and the method in plain language.
- **Feedback & monitoring:** feedback received; requests and latency per endpoint.

By default the dashboard runs the API in the same process (simplest to deploy). To call a separately running API instead:

```powershell
$env:IHUZA_API_URL = "http://127.0.0.1:8000"; streamlit run app/streamlit_app.py
```

## API

```powershell
uvicorn api.main:app --reload      # then open http://127.0.0.1:8000/docs
python -m pytest -q                # 63 tests: API, edge cases, wrong-trade suggestions
```

| Endpoint | What it does |
|---|---|
| `GET /health`, `GET /version` | Service status; model version, weights and test metrics |
| `GET /suppliers?q=`, `GET /buyers?q=`, `GET /tenders/open?q=` | Search suppliers, buyers and unseen 2026 tenders |
| `POST /match/tender` | Tender (`ocid` or free `text`, optional `buyer_id`) -> top-k suppliers, each with a one-line reason. `mode: "new_suppliers"` ranks only active firms with 0-3 past wins; `woman_led_only` filters |
| `POST /match/supplier` | Supplier -> top-k public buyers, each with a reason |
| `POST /feedback`, `GET /feedback/summary` | Officer marks a suggestion helpful / not helpful (stored in SQLite) |
| `GET /feedback/export` | All feedback with readable names (to save it before a free host restarts) |
| `GET /monitoring` | Requests, latency and errors per endpoint |

Example:

```json
POST /match/tender
{"text": "supply of maize flour and beans for prisoners", "k": 5, "mode": "standard"}
```

The API is a local demo service. A public deployment would also need TLS, authentication
and rate limits. It only loads its own model file: never load `.joblib` files from unknown sources.

Results (2025 hold-out, 1,584 goods tenders, model v2): Ihuza puts the real winner in its top 5
for 34% of tenders from the full tender text and 27% from a short request, against 6% for a
popularity baseline and 13% for "past winners with this buyer". On 1,180 goods tenders from
2026 that the deployed model has never seen, it is 28% against 5% and 12%
([reports/check_2026.md](reports/check_2026.md)). Details in
[reports/results.md](reports/results.md).

v2 adds product categories (UNSPSC codes from `tender_items.csv`) and a relevance filter, so a
busy supplier from another trade can no longer appear on its history alone (v1 suggested
pharmacies for 'tablet'). It also uses the procurement-plan line of each tender, counts bids on
re-advertised tenders once, and gives every supplier a one-line description built from its
records. Errors found, fixes and trade-offs:
[reports/model_checks.md](reports/model_checks.md).

Scope: goods tenders, 2018-2025 (train 2018-2024, test 2025). Tables and known data issues
are described in [docs/data_dictionary.md](docs/data_dictionary.md); quick statistics in
[reports/data_summary.md](reports/data_summary.md).

Contact names, emails and phone numbers in the source are never read.

## Deployment

One Docker container serves the dashboard (default) or the API (`SERVICE=api`). Hugging Face
Spaces builds it for free:

```powershell
python scripts/make_space.py                               # -> dist/hf_space/ (40 MB, no raw data)
python scripts/deploy_space.py YOUR-HF-USERNAME/ihuza-ai   # after `hf auth login`
```

Full steps, local Docker commands, test evidence and limits: [docs/deployment.md](docs/deployment.md).

## Demo and user testing

- [docs/demo_script.md](docs/demo_script.md): the 2-minute demo, with checked examples and likely questions.
- [docs/user_feedback.md](docs/user_feedback.md): who to test with, the session script, and the
  feedback log (feedback -> decision -> change).
- Save feedback from the app: *Feedback & monitoring* tab -> **Download all feedback (CSV)**, then
  `python scripts/export_feedback.py --csv ihuza_feedback.csv` -> `reports/feedback_log.md`.
