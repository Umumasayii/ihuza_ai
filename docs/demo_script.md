# 2-minute demo script

About 270 spoken words. **Bold** = what to click. Every example below was checked against the
real 2026 winner (see `reports/check_2026.md`).

## Before you start (not part of the 2 minutes)
- Open the app: the Hugging Face Space link, or locally `streamlit run app/streamlit_app.py`.
- Run each example once so it is fast (the first match loads the model, ~2 s).
- Back-up if there is no internet: run it locally; last resort, the screenshots in
  `reports/Ihuza_ai_Project_Report.pdf`.

## Script

**0:00-0:20 · Problem**
> "Rwandan public bodies buy goods every day, but finding suppliers still depends on who
> knows whom. Small firms miss tenders and officers see the same few bidders. Ihuza, which
> means 'to connect', uses Rwanda's open procurement data, eighteen thousand goods tenders
> from 2018 to 2025, to suggest and explain matches. It only suggests; a person decides."

**0:20-0:55 · Tender → suppliers** (tab 1)
- In the tender search type **`PCR`**, pick *Equipment for PCR and ELISA for vet
  laboratories* (Rwanda Dairy Development Project), click **Find suppliers**.
> "This is a 2026 tender the model has never seen. Here are the top five suppliers, each
> with a reason built only from facts: past similar wins, history with this buyer, and
> matching words. The green banner shows the firm that really won: Inter Business, and
> Ihuza ranked it number one."
- Click **👍 Helpful** on the first one.
> "Officers can mark suggestions; feedback is stored with the model version."

**0:55-1:15 · Fairness views**
- Under *Who to suggest* choose **New suppliers (0–3 past wins)**, click **Find suppliers** again.
> "History favours big incumbents. This view shows only active firms with up to three
> wins, so newcomers get seen. There is also a woman-led filter."

**1:15-1:35 · Supplier → buyers** (tab 2)
- Search **`LU SUPPLY`**, click **Find buyers**.
> "The other direction: for a supplier, which public buyers buy what it sells. Here, a
> woman-led firm: Rwanda Correctional Services buys its steel, iron and construction goods,
> and it has won 15 of its tenders. Each line says why, and each firm gets a one-line
> profile from its records."

**1:35-2:00 · Proof** (tab 3, *Results*)
> "Does it work? We tuned on 2024 and tested once on 2025: the real winner is in Ihuza's
> top five for 34% of tenders, out of 4,400 suppliers. Popularity gets 6%, and 'this
> buyer's usual winners' gets 13%. On 2026 tenders, never seen, it is 28% against 12%.
> User testing showed a pharmacy suggested for 'tablet', so version 2 adds product
> categories and a relevance check. It runs as a FastAPI service with a database and
> 63 tests, in one Docker container online. Thank you."

## Likely questions (short answers)
| Question | Answer |
|---|---|
| Why only 34%? | One tender, ~4,400 possible firms; random picking gets 0.1%. 12% of tenders are won by firms never seen before, which no history-based method can find. |
| How is it explained? | Template sentences from data facts only: similar past wins, history with the buyer, shared words. Nothing is generated. |
| Personal data? | Contact names, emails and phones are never read. The API rejects unknown fields. |
| Bias? | Measured: emerging firms are found less often, so the *New suppliers* view exists; woman-led results are reported separately. |
| Why not deep learning? | Small, explainable, runs on a laptop CPU in 0.3 s. Next step: multilingual sentence embeddings. |
| Licence? | RPPA Umucyo open data, CC BY-NC-SA 4.0, non-commercial, credited on every screen. |
