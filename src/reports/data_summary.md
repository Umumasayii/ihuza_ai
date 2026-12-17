# Data summary (goods tenders, 2018-2025)

Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.

## Goods tenders per year

|   year |   tenders |   with_winner |   avg_bidders |   avg_winners |   empty_text |   short_text |   median_text_chars |
|-------:|----------:|--------------:|--------------:|--------------:|-------------:|-------------:|--------------------:|
|   2018 |      1919 |          1505 |          3.53 |          1.3  |            0 |            1 |                 197 |
|   2019 |      2563 |          1954 |          3.34 |          1.28 |            0 |            2 |                 233 |
|   2020 |      2674 |          2164 |          3.99 |          1.25 |            0 |            0 |                 598 |
|   2021 |      2201 |          1781 |          4.29 |          1.24 |            0 |            1 |                 680 |
|   2022 |      2370 |          1917 |          3.79 |          1.21 |            0 |            0 |                 755 |
|   2023 |      2483 |          2017 |          4.04 |          1.24 |            0 |            0 |                 706 |
|   2024 |      2235 |          1787 |          4.57 |          1.22 |            0 |            2 |                 845 |
|   2025 |      1922 |          1584 |          5.06 |          1.18 |            0 |            2 |                 692 |

- All years: **18,367** tenders, **14,709** with at least one winner (80%).
- Average bidders per tender: **4.05** (tenders with any bidder: 4.48).
- Average winners per tender (tenders with a winner): **1.24**; 13% have more than one winner.
- Text: 0.0% empty, 0.0% under 25 chars, median 478 chars.

## Top 10 buyers by number of goods tenders

| buyer_name                                             |   n_tenders |
|:-------------------------------------------------------|------------:|
| Rwanda Correctional Services (RCS)                     |         923 |
| Rwanda Agricultural and Animal Development Board (RAB) |         424 |
| RWANDA BIO-MEDICAL CENTER(RBC)                         |         350 |
| RWANDA REVENUE AUTHORITY(RRA)                          |         308 |
| RULINDO DISTRICT                                       |         297 |
| GICUMBI DISTRICT                                       |         292 |
| UNIVERSITY OF RWANDA                                   |         283 |
| KIREHE DISTRICT                                        |         267 |
| NGORORERO DISTRICT                                     |         233 |
| National Rehabilitation Service                        |         230 |

## Top 10 suppliers by wins

| display_name                                  | is_company   | woman_led   |   n_wins |   n_bids | share_of_wins   |
|:----------------------------------------------|:-------------|:------------|---------:|---------:|:----------------|
| SOCIETE PETROLIERE LTD                        | True         | False       |      257 |      300 | 1.41%           |
| INYANGE INDUSTRIES LTD                        | True         | False       |      177 |      195 | 0.97%           |
| TRIAL SERVICES COMPANY LTD                    | True         | False       |      177 |      370 | 0.97%           |
| SOCIETE RWANDAISE DES PNEUMATIQUES BANDAG LTD | True         | False       |      174 |      233 | 0.95%           |
| AMAHIRWE MEZA LTD                             | True         | False       |      153 |      620 | 0.84%           |
| UASC COMPANY LTD                              | True         | True        |      148 |      630 | 0.81%           |
| CONNECT GLOBAL BUSINESS COMPANY Ltd           | True         | False       |      134 |      384 | 0.74%           |
| GARDEN STAR SERVICES Ltd                      | True         | False       |      133 |      460 | 0.73%           |
| LU SUPPLY COMPANY LTD                         | True         | True        |      132 |      767 | 0.72%           |
| SHOPPERS STOP LTD                             | True         | False       |      128 |      380 | 0.7%            |

- Total tender-winner pairs: 18,225. Top supplier holds 1.4%; top 10 hold 8.9%.

## Suppliers

- 4,909 suppliers (bid or won). Companies: **4,849 (99%)**; likely individuals: **60 (1%)**.
- Among the 2,790 suppliers that won at least once: companies 99%, individuals 1%; individuals hold 1% of all wins.
- Woman-led: **1,258 (26%)** of suppliers, 24% of winners.

## Train / test split

- Train: **16,445** tenders (2018-2024). Test: **1,584** tenders from 2025 with a winner (1,867 tender-winner pairs).
- 2025 winners seen in train (bid or won before): **86.6%** of pairs -> cold-start **13.4%**.
- Seen as a *past winner*: 79.9% of pairs.
- Test tenders where at least one winner was seen in train: **88.1%** (upper bound for Hit@k).
- Distinct 2025 winning firms that are new: 20.6%.
- Test tenders with empty text: 0, under 25 chars: 1.
