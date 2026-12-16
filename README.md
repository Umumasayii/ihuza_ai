# Ihuza_ai: matching Rwandan SMEs with buyers

*Ihuza* means "to connect" in Kinyarwanda. Ihuza_ai ranks and explains suitable public buyers for each
supplier (SME), and suitable suppliers for each tender, using Rwanda's open procurement data.
Built for the Government of Rwanda "AI for Public Good Challenge", use case #13 (MINICOM).

> The AI only suggests; a person decides.

**Status:** model, evaluation, API and dashboard working; Docker deployment ready (see [docs/deployment.md](docs/deployment.md)).

## Data
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0
(https://data.open-contracting.org/en/publication/145). Raw data is not in this repo.

Put the bulk file `rwanda_bulk_full.csv.tar.gz` in `data/raw/`, then:

```powershell
pip install -r requirements.txt
pip install -e .               # installs the ihuza package from src/
python scripts/build_data.py   # raw CSVs -> data/processed/*.parquet + reports/data_summary.md (~1 min)
python scripts/train_model.py  # tune on 2024, test on 2025, save artifacts/ + reports/results.md (~4 min)
python scripts/build_db.py     # SQLite: suppliers, buyers, unseen 2026 tenders, feedback (~40 s)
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
python -m pytest -q                # 26 functional and edge-case tests
```

| Endpoint | What it does |
|---|---|
| `GET /health`, `GET /version` | Service status; model version, weights and test metrics |
| `GET /suppliers?q=`, `GET /buyers?q=`, `GET /tenders/open?q=` | Search suppliers, buyers and unseen 2026 tenders |
| `POST /match/tender` | Tender (`ocid` or free `text`, optional `buyer_id`) -> top-k suppliers, each with a one-line reason. `mode: "new_suppliers"` ranks only active firms with 0-3 past wins; `woman_led_only` filters |
| `POST /match/supplier` | Supplier -> top-k public buyers, each with a reason |
| `POST /feedback`, `GET /feedback/summary` | Officer marks a suggestion helpful / not helpful (stored in SQLite) |
| `GET /monitoring` | Requests, latency and errors per endpoint |

Example:

```json
POST /match/tender
{"text": "supply of maize flour and beans for prisoners", "k": 5, "mode": "standard"}
```

The API is a local demo service. A public deployment would also need TLS, authentication
and rate limits. It only loads its own model file: never load `.joblib` files from unknown sources.

Results (2025 hold-out, 1,584 goods tenders): Ihuza puts the real winner in its top 5 for
34% of tenders, against 6% for a popularity baseline and 13% for "past winners with this
buyer". Details in [reports/results.md](reports/results.md).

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
