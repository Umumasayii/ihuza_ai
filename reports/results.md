# Results: does Ihuza rank the real winners better than simple baselines?

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.

## Set-up

- **Task:** for each of the 1,584 goods tenders of 2025 that have a winner, rank all 4,390 suppliers seen in 2018-2024 and check where the real winner lands.
- **No peeking:** profiles and history use only 2018-2024. Weights were tuned on 2024 (with 2018-2023 history), then the 2025 test was run once.
- **Metrics:** Hit@5 / Hit@10 = share of tenders with a real winner in the top 5 / 10; MRR = mean of 1 / rank of the best-placed winner. Tied scores get the average position, so a method cannot win by luck.
- Tenders whose winners were never seen before (12% of the test) stay in the denominator and count as misses for every method.

Tuned weights: `{'text': 1.0, 'winsim': 0.5, 'buyer': 0.05, 'bidbuy': 0.02, 'pop': 0.05, 'recent': 0.3}`

## Main table (2025 test, all 1,584 tenders)

| Method | Hit@5 | Hit@10 | MRR |
|---|---:|---:|---:|
| Popularity (most past wins) | 6.4% | 9.8% | 0.050 |
| Incumbent (past wins with this buyer, then popularity) | 12.9% | 19.8% | 0.088 |
| Ihuza without history (text similarity only) | 27.3% | 35.9% | 0.183 |
| **Ihuza (text + history)** | **34.3%** | **42.0%** | **0.258** |

![Hit@5 by method](fig_hit_at_5.png)

With about 4,400 candidate suppliers, picking 5 at random would find the winner about 0.1% of the time.

## By group (Hit@5 / MRR)

| Group | n | Popularity | Incumbent | Ihuza, text only | Ihuza |
|---|---:|---:|---:|---:|---:|
| all | 1,584 | 6.4% / 0.050 | 12.9% / 0.088 | 27.3% / 0.183 | 34.3% / 0.258 |
| warm (winner seen before) | 1,396 | 7.2% / 0.057 | 14.7% / 0.100 | 31.0% / 0.208 | 38.9% / 0.293 |
| woman-led winners | 492 | 0.0% / 0.015 | 11.6% / 0.072 | 15.9% / 0.097 | 22.0% / 0.149 |
| emerging winners (0-3 past wins) | 592 | 0.0% / 0.000 | 0.3% / 0.005 | 10.6% / 0.071 | 7.6% / 0.059 |

Group rows count a hit only if a winner *from that group* is in the top k.

## Supplier -> buyer direction

For the 611 known suppliers that won in 2025, a buyer they actually won from is in their top-5 suggested buyers **46.6%** of the time. For the 442 that won from a buyer new to them, that new buyer is in the top 5 12.0% of the time.

## What this means

- Ihuza puts the real winner in its top 5 for about 1 in 3 tenders, 5.4x the popularity baseline and 2.6x the incumbent rule.
- Most of the gain comes from matching what the tender asks for to what each firm has bid on and won (text only already beats both baselines); past history with the buyer adds a further step.
- **Limitation, important for SMEs:** for *emerging* winners (0-3 past wins) the history bonus hurts: text only does better than the full model. A real tool should offer a 'new suppliers' view that ranks on text only.
- Woman-led winners are found less often than average; the gap is smaller with Ihuza than with the baselines, which miss them almost entirely.
- Cold start: 12% of 2025 tenders were won only by firms never seen before; no history-based method can find them.
- The AI only suggests; a procurement officer decides.
