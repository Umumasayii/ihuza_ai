# 3-minute demo script, pitch and key lines

Every number below comes from `src/artifacts/metadata.json` / `src/reports/evaluation.md` (model
ihuza-v2) and every example was checked against the current app on 16 Dec 2026.
**Bold** = what to click.

## Before you start (not part of the 3 minutes)
- Open https://ihuzaai.streamlit.app/ (or locally `streamlit run src/ihuza/dashboard/streamlit_app.py`).
- Run each example once so it answers instantly (the first search loads the model).
- Back-up without internet: run locally; last resort, the screenshots in the project report.

## 30-second pitch
> "Every year Rwanda's public institutions buy thousands of goods through Umucyo, but small
> businesses rarely know who buys what they sell. Ihuza, 'to connect', reads eight years of
> open procurement records and tells a business which public institutions have bought
> products like its own, with the real past tenders as proof. Tested on 2025 tenders it had
> never seen, it put the real buyer in the top five for 47% of short business descriptions,
> against 11% for simply listing the biggest buyers. It only suggests; a person decides."

## Opening line
> "A woman in Musanze sells maize flour and beans. Which of Rwanda's 231 public buyers should
> she talk to first? Today she has no way to know. Ihuza shows her in seconds, with proof."

## Script (about 3 minutes)

**0:00-0:20 · Problem**
> Opening line above. "Ihuza uses Rwanda's open procurement data, 18,367 goods tenders from
> 2018 to 2025. It ranks and explains; it never decides."

**0:20-1:10 · Find buyers: a business with no procurement history** (tab *Find buyers*)
- *Describe my business* is selected. Click the example **Kinyarwanda**
  (*Ifu y'ibigori, ibishyimbo n'amavuta yo guteka*), then **Find buyers**.
> "She can write in Kinyarwanda. Ihuza understood ibigori, ibishyimbo, amavuta: maize, beans,
> oil. No past bids are needed."
- Point at card 1: *Rwanda Correctional Services (RCS)*, *78 related tenders since 2018*,
  *latest 2025*. Open **Show more: evidence and next step**.
> "Each buyer comes with proof: the real past tenders with close wording, the most recent one,
> and a next step: check its plan on Umucyo and register. There is no percentage, because a
> rank is not a chance of winning."
- (Optional) Type a district: the results disappear until you search again.
> "District and capacity are accepted, but not used for ranking: the records have no reliable
> buyer locations. And results never go stale when you change the input."

**1:10-1:55 · Find suppliers: a real 2026 tender** (tab *Find suppliers*)
- **Explore 2026 tenders**, search **`maidenii`**, pick *[awarded] Production of 10,000
  seedlings of Eucalyptus maidenii — NYABIHU DISTRICT*, click **Find suppliers**.
> "This tender is from 2026; the model has never seen it. The real winner was N.J.N Company,
> and Ihuza ranks it fourth. It took part in 9 related tenders and won 3, and already won
> once from Nyabihu. Ihuza builds a shortlist with reasons; it is not a crystal ball."
- Switch **Emerging suppliers (0–3 wins)**, click **Find suppliers**.
> "History favours incumbents, so this view shows active firms with at most three wins,
> to widen the field. There is also a woman-led filter."

**1:55-2:35 · Does it work?** (tab *How it works*)
> "We trained on 2018 to 2024 and tested once on 1,584 tenders of 2025: the real winner is in
> the top five 33.5% of the time, out of about 4,400 firms. Just suggesting each buyer's
> usual winners gets 12.9%. On 2026 tenders the deployed model gets 28.3% against 5% for the
> most popular firms. Only 3% of suggestions come from the wrong trade."
> "We checked for leakage with award dates: no material effect. Individuals' names are
> withheld, no contact data is stored, and feedback stays private to administrators."

**2:35-3:00 · Close**
> Closing line below.

## Closing line
> "Ihuza turns open procurement data into a first conversation between a small business and
> a public buyer. We are asking for a three-month pilot with MINICOM and a few districts to
> measure whether that conversation turns into bids."

## Honest answers to keep ready
- It is a shortlist, not a prediction: 33.5% top-5 on 2025 means two times in three the
  winner is not in the top five.
- Firms with no record cannot be suggested as suppliers (11.9% of 2025 tenders).
- Emerging winners are found much less often (6.9% top-5 in the standard view).
- No user-testing results yet: the pilot plan is how we will get them.
More: [judge_qa.md](judge_qa.md), [pilot_plan.md](pilot_plan.md).
