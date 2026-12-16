# Ihuza_ai: matching Rwandan SMEs with buyers

*Ihuza* means "to connect" in Kinyarwanda. Ihuza_ai ranks and explains suitable public buyers for each
supplier (SME), and suitable suppliers for each tender, using Rwanda's open procurement data.
Built for the Government of Rwanda "AI for Public Good Challenge", use case #13 (MINICOM).

> The AI only suggests; a person decides.

**Status:** work in progress (data loading and profiles done; ranking, evaluation and app next).

## Data
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0
(https://data.open-contracting.org/en/publication/145). Raw data is not in this repo.

Put the bulk file `rwanda_bulk_full.csv.tar.gz` in `data/raw/`, then:

```powershell
pip install -r requirements.txt
python scripts/build_data.py   # raw CSVs -> data/processed/*.parquet + reports/data_summary.md (~1 min)
```

Scope: goods tenders, 2018-2025 (train 2018-2024, test 2025). Tables and known data issues
are described in [docs/data_dictionary.md](docs/data_dictionary.md); quick statistics in
[reports/data_summary.md](reports/data_summary.md).

Contact names, emails and phone numbers in the source are never read.
