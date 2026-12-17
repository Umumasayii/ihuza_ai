# Ihuza v3: v2 blended with a logistic regression

Built 2026-12-17. Model version `ihuza-v3`; v2 is kept as the rollback (`IHUZA_SCORER=v2`).

## What changed

For tender -> suppliers (standard view), the score is now **0.3 x logistic regression + 0.7 x v2**, each scaled 0-1 within the request after the relevance filter. The logistic regression reads v2's seven signals plus k-NN votes (winners of the 50 most similar past tenders) and a BM25 word match, and re-scores the 300 most relevant suppliers. The emerging-supplier view, supplier -> buyers and describe-my-business are unchanged.

## How it was chosen (no peeking at the test years)

- Logistic regression trained on 2023 tenders (profiles 2018-2022), full texts and short requests.
- Six fixes for its wrong-trade rate compared on 2024; the blend share 0.3 was chosen there (notebooks/Model_comparison.ipynb, section 9).
- 2025 and 2026 used once, below. Hit@5 = real winner in the top 5, with the app's relevance filter on; intervals are 95% paired bootstrap (2,000 resamples).

## Results

| Test | v2 Hit@5 | v3 Hit@5 | v3 - v2 (points) | v2 MRR | v3 MRR | v2 wrong trade | v3 wrong trade |
|---|---|---|---|---|---|---|---|
| 2025, full tender text | 33.5% | 35.3% | +1.8 [+0.8, +2.7] | 0.254 | 0.261 | 3.0% | 3.0% |
| 2025, one-line request | 27.5% | 28.6% | +1.1 [+0.1, +2.1] | 0.204 | 0.215 | 7.7% | 8.5% |
| 2026 (1,180 tenders) | 28.6% | 30.3% | +1.7 [+0.6, +2.7] | 0.209 | 0.222 | - | - |

## Emerging suppliers (0-3 past wins)

- Tenders won by an emerging firm, Hit@5: v2 6.9%, v3 7.3%.
- Emerging firms among the top-5 suggestions: v2 10.0%, v3 8.9% (difference -1.1 [-1.4, -0.8] points). This is the one check v3 did not pass: it shows slightly fewer emerging firms in the main list. The separate emerging-supplier view is not affected.

## Cost

- Extra file: `src/artifacts/blend.joblib`, 31 MB.
- Full search with explanations, on the build computer: about 377 ms (v2: 381 ms).

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0. Suggestions only; a procurement officer decides.
