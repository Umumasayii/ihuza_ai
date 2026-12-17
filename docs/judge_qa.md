# Likely judge questions and grounded answers

Figures: `src/artifacts/metadata.json` and `src/reports/evaluation.md` (2025 test unless stated).

1. **How accurate is it?** On 1,584 unseen 2025 goods tenders the real winner is in Ihuza's top
   5 for 33.5% (95% interval 31.1-35.9%), out of about 4,400 candidate firms. Random picking:
   about 0.1%; the buyer's usual winners: 12.9%; the most popular firms: 6.4%.
2. **Why should a business trust a suggestion?** Every suggestion lists the real past tenders
   behind it (year, title, won or took part) and the words that matched. Nothing is generated.
3. **Is 33.5% good enough?** It is a shortlist tool, not an award predictor. It narrows 4,400
   firms to 5 with evidence. Short one-line requests reach 27.2%.
4. **Does it work on new data, not just the test year?** The deployed model, checked on 1,180
   awarded 2026 tenders it never saw, gets 28.3% (25.8-30.9%) vs 5.0% for popularity.
5. **What about businesses with no procurement history?** *Describe my business* needs no
   history. In a proxy test (a 2025 tender's first line as the description), the real buyer is
   in the top 5 for 47.2% vs 11.3% for the biggest buyers. As suppliers, firms with no record
   cannot be suggested (11.9% of 2025 tenders): that is a stated limit.
6. **Is it fair to small, new or women-led firms?** Not yet equally: in the standard view
   emerging winners (0-3 past wins) are found 6.9% of the time and woman-led winners 21.1%.
   That is why the app has an *Emerging suppliers* view (23.9% top-5 within that pool) and a
   woman-led filter. We do not label firms "SMEs": the data has no firm size.
7. **Could the test be leaking the future?** Training uses tenders by start year. 1.5% of
   training wins were awarded after the cutoff; rebuilding without them changes Hit@5 by 0.2
   points (interval -0.1 to 0.5). Weights were tuned on 2024 only, before testing on 2025.
8. **Why not a large language model or deep learning?** TF-IDF and product codes are
   transparent, run on a laptop CPU (median about 0.2 s per search measured locally), and
   every reason can be traced to a record. Sentence embeddings are the next step.
9. **Does it understand Kinyarwanda?** A tested list of common Kinyarwanda and French product
   words maps to the English used in tenders (e.g. *ibigori* -> maize). It is not a full
   translator; coverage will grow with users.
10. **What about privacy?** No names, phones or emails are read. 60 likely individuals are
    shown as "Individual supplier (name withheld)". Feedback is stored apart from the shipped
    data; comments and monitoring are admin-only.
11. **Can it be gamed?** Suggestions come from awarded and bid records, not self-declared
    profiles, so a firm cannot raise its rank by describing itself. Abuse of the service is
    limited by a rate limit.
12. **What is the licence?** Umucyo OCDS open data, CC BY-NC-SA 4.0: non-commercial, with
    attribution. A commercial service would need a separate agreement with RPPA.
13. **Who uses it and how?** SMEs (and business support officers at MINICOM, BDF or district
    offices) to find buyers; procurement officers to see who could supply a need. A person
    always decides.
14. **What does it cost to run?** It runs on a free hosting tier: one process, about 55 MB of
    model and data, no GPU.
15. **What would you do with funding?** A three-month pilot (see `pilot_plan.md`): real users,
    tender alerts, a larger Kinyarwanda vocabulary, works and services tenders, and measuring
    whether suggestions lead to bids.
