# User testing and feedback

The rubric asks for **at least one real feedback item and the change made because of it**.
This page is the plan for getting that, and the log where it is written down.
Only write down what testers really said.

## Who to ask (3-5 people, about 10 minutes each)

| Tester | Why | Records as |
|---|---|---|
| A procurement officer, or anyone who has prepared a public tender | Main user of "Tender → suppliers" | Role only, e.g. "procurement officer, district" |
| An SME owner or staff member who has bid on Umucyo | Main user of "Supplier → buyers" | "SME owner, food supply" |
| 1-3 classmates / lecturer | Usability, clarity of the reasons | "classmate", "lecturer" |

Do **not** write names, phone numbers or emails anywhere (the app and this log hold none).
Tell testers the tool only suggests; a person decides.

## Session script

1. **Context (1 min).** "Ihuza suggests suppliers for a public tender, and public buyers for a
   supplier, from Rwanda's open procurement data. It only suggests."
2. **Task A - tender (3 min).** Open *Tender → suppliers*, search `PCR` and match the tender
   *Equipment for PCR and ELISA for vet laboratories*. Ask the tester to read the 5
   suggestions and their reasons, then press 👍 / 👎 on at least two of them (with a short
   comment if they want).
3. **Task B - their own need (2 min).** Let them type something they really buy or sell,
   in their own words.
4. **Task C - supplier (2 min).** *Supplier → buyers*: search a firm they know; read the
   suggested buyers.
5. **Questions (2 min).** Ask and note the answers:
   - Q1. Would you use this when preparing a tender / looking for buyers? (yes / maybe / no) Why?
   - Q2. Were the reasons clear and believable? Which one was not?
   - Q3. Was any suggestion clearly wrong? Which, and why?
   - Q4. What is missing or confusing on the screen?
   - Q5. One thing to change first?

After each session, open *Feedback & monitoring* and click **Download all feedback (CSV)**
(on the free host the list resets when the Space restarts), then:

```powershell
python -m ihuza.pipeline.export_feedback --csv ihuza_feedback.csv   # -> src/reports/feedback_log.md
```

## Feedback log (fill in)

| # | Date | Tester (role) | What they said or did | Decision | Change made (file / commit) | Checked how |
|---|---|---|---|---|---|---|
| 1 | | | | change / later / no change (why) | | |
| 2 | | | | | | |
| 3 | | | | | | |

Rules for the log:
- One row per distinct point. Quote short phrases where possible.
- "Decision" is yours: not every comment needs a change, but say why.
- For at least one row, make the change, re-run `python -m pytest -q`, and show it in the demo.

## Changes already made from own testing (before user sessions)

These came from clicking through the app ourselves; they are not user feedback, but show the
same loop:

| Found | Change |
|---|---|
| Tiny buyers (1-2 tenders) ranked first for a fuel firm | Buyers need at least 5 goods tenders unless the firm already works with them |
| Reasons quoted filler words ("original", "re-advertisement") | Filler-word list in `src/ihuza/rank.py` |
| Buyer reasons quoted places and colours ("rwanda", "nyarugenge", "blue") | Place names and colours added to the same list |
| Emerging firms (0-3 wins) found less often than average | *New suppliers* view (text match only, active firms with 0-3 wins) |
| Buttons cut off, "1 past wins" | Wider columns, correct plural |
| Pharmacies (KIPHARMA) suggested for 'tablet' / computer requests; a fuel company for 'paracetamol'; a rice company in the *New suppliers* view for computers | Model v2: UNSPSC product categories from `tender_items.csv` and a relevance filter (word match + category overlap); 33 regression tests in `src/tests/test_model_quality.py`. Details: `src/reports/model_checks.md` |
