# Out-of-time check on 2026 tenders

The deployed model (history 2018-2025, weights tuned on 2024) ranks the real winner of **1,180 goods tenders from 2026** that already have a winner. None of them was used to build or tune the model. 12.9% were won only by firms never seen before 2026 (counted as misses).

| Method | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| Popularity (most past wins) | 5.0% | 8.1% | 0.045 |
| Incumbent (past wins with this buyer, then popularity) | 11.6% | 17.5% | 0.084 |
| Ihuza without history (text + categories only) | 17.2% | 24.4% | 0.115 |
| Previous model v1 (no categories) | 28.0% | 33.7% | 0.193 |
| Ihuza v2 (text + categories + history) | 28.9% | 36.0% | 0.200 |

Hit@5 by group:

| Group | Tenders | Popularity (most past wins) | Incumbent (past wins with this buyer, then popularity) | Ihuza without history (text + categories only) | Previous model v1 (no categories) | Ihuza v2 (text + categories + history) |
|---|---|---|---|---|---|---|
| all | 1,180 | 5.0% | 11.6% | 17.2% | 28.0% | 28.9% |
| warm (winner seen before) | 1,028 | 5.7% | 13.3% | 19.7% | 32.1% | 33.2% |
| woman-led winners | 331 | 0.0% | 11.8% | 12.1% | 23.6% | 26.0% |
| emerging winners (0-3 past wins) | 456 | 0.0% | 0.0% | 9.4% | 7.2% | 7.2% |

2026 is a partial year: some tenders are still being awarded.

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
