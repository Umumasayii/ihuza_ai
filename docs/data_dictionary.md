# Data dictionary

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
(https://data.open-contracting.org/en/publication/145, bulk CSV release of 2026-12-03)

Raw files live in `src/data/raw/full/` and processed tables in `src/data/processed/`. **Both are git-ignored and never committed.**
Rebuild everything with `python -m ihuza.pipeline.build_data` (about 1 minute once the CSVs are extracted).

## Inputs used

| Raw file | Columns read |
|---|---|
| `main.csv` | ocid, buyer_id, buyer_name, tender_description, tender_title, tender_mainProcurementCategory, tender_tenderPeriod_startDate |
| `tender_lots.csv` | main_ocid, title, description |
| `tender_items.csv` | main_ocid, description, unit_name (read in chunks; ~650 MB) |
| `awards_suppliers.csv` | id, name, main_ocid |
| `tender_tenderers.csv` | id, name, main_ocid |
| `parties_details_classifications.csv` | parties_id, description (only the "Woman-Lead Business" tag) |

All tables join on the tender ID: `ocid` in `main.csv` = `main_ocid` in the other files.
`parties.csv` is **not** read. It holds contact names, emails and phone numbers, and none of these appear in any output.

## Filters

1. Goods tenders only: `tender_mainProcurementCategory == "goods"`. This leaves 22,821 tenders of the 51,998 in the release.
2. Year = year of `tender_tenderPeriod_startDate`. Keep 2018–2025; 2026 is incomplete.
   - 1,729 goods tenders have no start date and are dropped.
3. Result: **18,367 goods tenders** from **231 buyers**.

## Tables

### `tenders.parquet`: 18,367 rows, one per tender
| Column | Meaning |
|---|---|
| ocid | Open Contracting ID of the tender (primary key) |
| year | Year the tender period opened (2018–2025) |
| buyer_id | ID of the public body buying |
| buyer_name | Name of the public body |
| text | Cleaned tender description, lot titles and item lines (see below). Used for TF-IDF |

How `text` is built:
- Parts, in this order:
  - the tender description;
  - each lot title and description;
  - each item line, up to 150 unique lines per tender. An item line is the item `description`, or the UNSPSC commodity name in `unit_name` when the description is empty, as in older tenders.
- Duplicate parts are dropped and the rest are joined with ` \| `.
- Cleaning: lowercased, with extra spaces removed.
- Removed: tender reference codes (e.g. `000001/C/NCB/2017/2018/MINECOFIN`) and lot labels ("LOT14", "lot ii:").
- Placeholder descriptions ("WWWWWWWW", "na", "gggg") become empty.

### `winners.parquet`: 18,225 rows, one per (tender, winning supplier)
| Column | Meaning |
|---|---|
| ocid | Tender ID |
| supplier_id | ID of a supplier that won an award on this tender (the **label**) |
| name | Supplier name as written in the source (used to build `suppliers`) |

Duplicates from several lots or awards on one tender are dropped. 13% of tenders with a winner have more than one, mostly framework contracts.

### `bidders.parquet`: 74,391 rows, one per (tender, bidding supplier)
Same columns as `winners`, built from `tender_tenderers.csv`. 99% of winners also appear as bidders.

### `suppliers.parquet`: 4,909 rows, one per supplier that bid or won
| Column | Meaning |
|---|---|
| supplier_id | Supplier ID (RRA-based, `RW-RRA-SUPLR-…`) |
| display_name | Most common original spelling. Use this for display |
| clean_name | Uppercased, punctuation stripped; LTD/LIMITED/LTD., SARL/S.A.R.L., COMPANY/CO., COOPERATIVE/COOP, ETS/ETABLISSEMENT unified |
| is_company | True if the name has a legal-form or business word (LTD, CO, COOP, SARL, GROUP, INDUSTRIES, GMBH, LLC, …), digits, a cooperative-style name, or is a single word or acronym. False = **likely individual** |
| woman_led | Tagged "Woman-Lead Business" in the source |
| n_bids | Number of goods tenders bid on, 2018–2025 |
| n_wins | Number of goods tenders won, 2018–2025 |
| first_year, last_year | First and last year the supplier bid or won |

### `buyers.parquet`: 231 rows
| Column | Meaning |
|---|---|
| buyer_id | Buyer ID |
| buyer_name | Most common spelling of the buyer name |
| n_tenders | Number of goods tenders 2018–2025 |

### `split.parquet`: 18,029 rows
| Column | Meaning |
|---|---|
| ocid | Tender ID |
| set | `train` = year ≤ 2024 (16,445 tenders, with or without a winner); `test` = 2025 tenders with at least one winner (1,584) |

2025 tenders without a winner are in neither set.

### `profiles_upto2024.joblib` / `profiles_upto2025.joblib`
These are TF-IDF buyer and supplier profiles plus past wins per (supplier, buyer).
- The 2024 version uses only training years and is used for evaluation.
- The 2025 version uses all history and is used by the app.

## Known data issues

- **Amounts are unreliable.** There are placeholder and zero values in tender and award amounts, so we use none of them. We use who bought what and who bid or won.
- **Placeholder text.** Some descriptions are junk ("WWWWWWWW", "gggggg", "na"). These are blanked; the item lines usually fill in. Under 0.1% of tenders have empty text and 0.3% have under 25 characters.
- **Short text without items.** Lot descriptions are always empty in this release, and half the lot titles repeat the tender description. That is why item lines are added: median text goes from about 65 to about 350 characters.
- **Item text is messy.** It is a mix of English and French, has some broken accents (shown as �), and some lines are very specific (sizes, models).
- **Individuals among suppliers.** Some suppliers are sole traders listed under a person's name. `is_company` is a name heuristic: 60 suppliers (1%) are flagged as likely individuals, of whom roughly half are real people and half are oddly named firms. They hold about 1% of wins.
- **Missing start dates.** 1,729 goods tenders (7.6%) have no `tender_tenderPeriod_startDate` and are excluded.
- **Several winners per tender.** For framework agreements, any winner counts as correct in evaluation.
- **Cold start.** 13.4% of 2025 tender–winner pairs are suppliers never seen in 2018–2024. No history-based method can rank them.
- **Licence.** CC BY-NC-SA 4.0 means non-commercial use, with attribution, and share-alike for derived data.
