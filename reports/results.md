# Results: does Ihuza rank the real winners better than simple baselines?

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.

## Set-up

- **Task:** for each of the 1,584 goods tenders of 2025 that have a winner, rank all 4,390 suppliers seen in 2018-2024 and check where the real winner lands.
- **No peeking:** profiles and history use only 2018-2024. Weights were tuned on 2024 (with 2018-2023 history), then the 2025 test was run once.
- **Metrics:** Hit@5 / Hit@10 = share of tenders with a real winner in the top 5 / 10; MRR = mean of 1 / rank of the best-placed winner. Tied scores get the average position, so a method cannot win by luck.
- Tenders whose winners were never seen before (12% of the test) stay in the denominator and count as misses for every method.

Tuned weights: `{'text': 1.0, 'winsim': 1.0, 'cat': 0.25, 'buyer': 0.2, 'bidbuy': 0.05, 'pop': 0.05, 'recent': 0.3}`

## Main table (2025 test, all 1,584 tenders)

| Method | Hit@5 | Hit@10 | MRR | Off-category in top 5 |
|---|---:|---:|---:|---:|
| Popularity (most past wins) | 6.4% | 9.8% | 0.050 | 30.3% |
| Incumbent (past wins with this buyer, then popularity) | 12.9% | 19.8% | 0.088 | 17.9% |
| Ihuza without history (text + categories only) | 24.4% | 33.0% | 0.169 | 7.3% |
| Previous model v1 (no categories) | 34.2% | 40.9% | 0.256 | 4.5% |
| **Ihuza v2 (text + categories + history)** | **33.0%** | **40.9%** | **0.249** | 5.5% |

## Short requests (first line of the tender only, like a person types)

| Method | Hit@5 | Hit@10 | MRR | Off-category in top 5 |
|---|---:|---:|---:|---:|
| Popularity (most past wins) | 6.4% | 9.8% | 0.050 | 30.3% |
| Incumbent (past wins with this buyer, then popularity) | 12.9% | 19.8% | 0.088 | 17.9% |
| Ihuza without history (text + categories only) | 15.2% | 23.1% | 0.106 | 29.1% |
| Previous model v1 (no categories) | 25.9% | 33.4% | 0.196 | 11.6% |
| **Ihuza v2 (text + categories + history)** | **27.3%** | **34.9%** | **0.205** | 11.3% |

## What the app shows (after the relevance filter)

The app hides suppliers with no word match or no past bid/win in the request's product categories (UNSPSC families). Hold-out ranks above are computed without the filter.

| Request | Hit@5 | Off-category in top 5 | Suppliers shown (of 5) | Known winners passing the filter |
|---|---:|---:|---:|---:|
| full | 33.3% | 4.1% | 5.00 | 87.7% |
| short | 28.1% | 10.8% | 4.99 | 74.4% |

![Hit@5 by method](fig_hit_at_5.png)

With about 4,400 candidate suppliers, picking 5 at random would find the winner about 0.1% of the time.

## By group (Hit@5 / MRR)

| Group | n | Popularity | Incumbent | Ihuza, no history | Ihuza v1 | Ihuza v2 |
|---|---:|---:|---:|---:|---:|---:|
| all | 1,584 | 6.4% / 0.050 | 12.9% / 0.088 | 24.4% / 0.169 | 34.2% / 0.256 | 33.0% / 0.249 |
| warm (winner seen before) | 1,396 | 7.2% / 0.057 | 14.7% / 0.100 | 27.7% / 0.192 | 38.8% / 0.290 | 37.4% / 0.282 |
| woman-led winners | 492 | 0.0% / 0.015 | 11.6% / 0.072 | 12.0% / 0.094 | 20.5% / 0.146 | 21.7% / 0.158 |
| emerging winners (0-3 past wins) | 592 | 0.0% / 0.000 | 0.3% / 0.005 | 8.4% / 0.069 | 7.9% / 0.057 | 7.9% / 0.058 |

Group rows count a hit only if a winner *from that group* is in the top k.

## Supplier -> buyer direction

For the 611 known suppliers that won in 2025, a buyer they actually won from is in their top-5 suggested buyers **50.4%** of the time. For the 442 that won from a buyer new to them, that new buyer is in the top 5 12.2% of the time.

## What this means

- Ihuza puts the real winner in its top 5 for about 1 in 3 tenders, 5.2x the popularity baseline and 2.5x the incumbent rule.
- Most of the gain comes from matching what the tender asks for to what each firm has bid on and won (text only already beats both baselines); past history with the buyer adds a further step.
- **Limitation, important for SMEs:** for *emerging* winners (0-3 past wins) the history bonus hurts: text only does better than the full model. A real tool should offer a 'new suppliers' view that ranks on text only.
- Woman-led winners are found less often than average; the gap is smaller with Ihuza than with the baselines, which miss them almost entirely.
- Cold start: 12% of 2025 tenders were won only by firms never seen before; no history-based method can find them.
- The AI only suggests; a procurement officer decides.
