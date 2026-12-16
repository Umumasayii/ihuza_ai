# Model checks: errors found in v1 and how v2 fixes them

Date: 16 December 2026. Source: Rwanda Public Procurement Authority, Umucyo OCDS open data,
CC BY-NC-SA 4.0. All numbers come from `scripts/train_model.py` (`artifacts/metadata.json`)
and `scripts/check_2026.py`.

## 1. What went wrong in v1

User testing found suppliers from the wrong trade in the suggestions (for example a pharmacy
for a computer request). We reproduced it and found four causes.

| # | Error | Example (v1) | Cause |
|---|---|---|---|
| 1 | History outweighs relevance | 'paracetamol' → SOCIETE PETROLIERE (fuel) in the top 5 with **zero** word match | Score = match + history bonus. Popularity + recent activity add up to ~0.6 for busy firms, more than a weak word match |
| 2 | Words with two meanings | 'tablet' → KIPHARMA and 2 pharmacy depots (medicine *tablets*) | The model knew only words, not product types |
| 3 | Weak profiles in the *New suppliers* view | 'computers, laptops and tablets for schools' → KIREHE RICE COMPANY; 'computer accessories' → a car garage | Firms with 1-3 tenders, often one big mixed tender, and no relevance check |
| 4 | Mixed tenders blur profiles | A pharmacy that won the medicines lot of a hospital tender is also linked to its computers | Awards do not say which lot each winner won (checked: award descriptions are identical for all winners of a tender) |

v1 was also only ever tested on full tender texts (description + lots + up to 150 item lines),
never on short requests like the ones people type.

## 2. What changed in v2

**More of `tender_items.csv`.** v1 read only `description` and `unit_name`. v2 also reads
`classification_id`, the 8-digit UNSPSC product code (2019 onwards: 99% of items; 2018 rows hold
the product title, and 98.5% of these are mapped back to a code through the title).

- Each item line now carries its standard product name (e.g. 'Notebook computers').
- Each tender gets a product-category profile (6-digit classes + 4-digit families).
- Each supplier gets a category profile from what it bid on (×1) and won (×3).
- The categories of a request are inferred from its words: item-word profiles of each class
  plus the real categories of the 25 most similar past tenders. The top inferred family is a
  real family of the tender 89% of the time for full texts. For short requests the item-word
  method alone was right 26% of the time and the similar-tenders method 51% (2024 check);
  v2 sums the two methods.

**Score.** `match (words + won-words + categories) + history`, weights tuned on 2024 using both
full texts and short requests.

**Relevance filter (what the app shows).** A supplier is shown only if it has some word match
(≥ 0.02) **and** has bid on or won in at least one of the request's product categories
(overlap ≥ 0.02). This removes errors 1-3. Thresholds were set on 2024: the filter did not lower
Hit@5 (38.2% → 38.2% full, 29.8% → 30.2% short), because the winners it hides were never near
the top 5.

**New suppliers view** ranks on match (words + categories) and uses the same filter.

**Tested and rejected:** multiplying history by relevance (`match × (1 + history)`). It also
removes the errors but loses real winners: 2024 Hit@5 38.1% → 33.4% (full) and
28.7% → 20.4% (short). Category weights above 0.25 also lost winners.

## 3. Results (2025 hold-out, 1,584 tenders; history 2018-2024)

| Method | Full text Hit@5 | Short request Hit@5 | Off-category in top 5 (full / short) |
|---|---:|---:|---:|
| Popularity | 6.4% | 6.4% | 30.3% / 30.3% |
| Incumbent | 12.9% | 12.9% | 17.9% / 17.9% |
| v1 | **34.2%** | 25.9% | 4.5% / 11.6% |
| v2 (ranking) | 33.0% | **27.3%** | 5.5% / 11.3% |
| v2 as shown in the app (with filter) | 33.3% | 28.1% | **4.1% / 10.8%** |

- **Off-category** = share of the top 5 with no past bid or win in any of the tender's real
  product families. This is a lenient check: busy general traders who bid on many mixed
  tenders count as on-topic.
- On full tender texts v2 is 0.9 points below v1 (33.3% vs 34.2%); on short requests, which is
  what people type, it is 2.2 points better (28.1% vs 25.9%).
- Woman-led winners: 21.7% (v2) vs 20.5% (v1).
- Supplier → buyer suggestions: 50.4% vs 46.6% (a buyer the supplier really won from is in its
  top 5).

**2026 out-of-time check** (1,180 awarded tenders the model never saw): v2 **28.9%** Hit@5 vs
v1 28.0%, popularity 5.0%, incumbent 11.6%.

## 4. Everyday requests, before and after

| Request | v1 top 5 included | v2 |
|---|---|---|
| tablet | KIPHARMA, 2 pharmacy depots | IT firms only |
| paracetamol | SOCIETE PETROLIERE (fuel), with zero word match | pharmaceutical firms only |
| computers … for schools (new suppliers) | KIREHE RICE COMPANY | IT / general suppliers only |
| computer accessories (new suppliers) | a car garage | IT / general suppliers only |
| cement | AMAHIRWE MEZA (7% match, history only) | cement and building suppliers |

`tests/test_model_quality.py` runs these requests on every test run (33 checks), so the
errors cannot come back unnoticed. Full suite: 60 tests passing.

## 5. Remaining limits

- **Mixed tenders (error 4) are reduced, not solved.** The data does not link winners to
  lots, so a firm that won one lot is still linked to the whole tender.
- **Very short or vague requests** ('supply of goods for the district') have no clear
  category. The filter then uses words only. More words give better suggestions.
- **The filter hides some real winners** that matched poorly (12% for full texts, 26% for
  short requests). Most were ranked far down anyway, so Hit@5 did not drop.
- **New firms and the 13% cold start** (winners never seen before) are still out of reach.
- The AI only suggests; a procurement officer decides.
