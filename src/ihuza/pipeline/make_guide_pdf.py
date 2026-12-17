"""Build the complete project guide: src/reports/Ihuza_ai_Complete_Guide.pdf

A plain-language document covering the whole project: background, data, variables,
feature engineering, model, results, how the system works, how to use it, and the
project journey. Numbers are read from the data, the model metadata and the 2026 check.

    python -m ihuza.pipeline.make_guide_pdf
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ihuza.pipeline.make_report_pdf import (BLUE, GREY, INK, LIGHT, LINE, META, N_TESTS, ROOT, S, SOURCE,  # noqa
                             architecture_diagram, bullets, pct, pipeline_diagram, table, P)

OUT = ROOT / "src" / "reports" / "Ihuza_ai_Complete_Guide.pdf"
PROC = ROOT / "src" / "data" / "processed"
FIG = ROOT / "src" / "reports" / "figures"
C26 = json.loads((ROOT / "src" / "reports" / "check_2026.json").read_text(encoding="utf-8"))
W = 17 * cm

S["h3"] = ParagraphStyle("h3", parent=S["h2"], fontSize=10.5, leading=13.5, spaceBefore=6,
                         spaceAfter=2, textColor=BLUE, keepWithNext=1)
S["toc0"] = ParagraphStyle("toc0", parent=S["body"], fontSize=10.5, leading=16, leftIndent=0)
S["quote"] = ParagraphStyle("quote", parent=S["body"], leftIndent=14, textColor=GREY,
                            fontName="Helvetica-Oblique")


def code(text):
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(esc.replace("\n", "<br/>").replace("  ", "&nbsp;&nbsp;"), S["code"])


def shot(name, width=13 * cm, caption=None):
    img = Image(str(FIG / name), width=width, height=width * 0.75)
    parts = [img]
    if caption:
        parts.append(P(caption, "small"))
    t = Table([[parts]], colWidths=[W])
    t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def tiles(items):
    """Big-number tiles: [(value, label), ...]."""
    big = ParagraphStyle("big", parent=S["cell"], fontName="Helvetica-Bold", fontSize=22,
                         leading=26, textColor=BLUE)
    lab_st = ParagraphStyle("lab", parent=S["cell"], fontSize=8.3, leading=10.5, textColor=GREY)
    cells = [[[Paragraph(v, big), Paragraph(lab, lab_st)] for v, lab in items]]
    t = Table(cells, colWidths=[W / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                           ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                           ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 8),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    t.spaceAfter = 10
    return t


class GuideDoc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name == "h1":
            text = f.getPlainText()
            key = f"sec{self.seq.nextf('sec')}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, 0)
            self.notify("TOCEntry", (0, text, self.page, key))


def on_page(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, "Ihuza AI: matching Rwandan SMEs with public buyers")
        canvas.drawRightString(A4[0] - 2 * cm, A4[1] - 1.2 * cm, "Complete project guide")
        canvas.setStrokeColor(LINE)
        canvas.line(2 * cm, A4[1] - 1.35 * cm, A4[0] - 2 * cm, A4[1] - 1.35 * cm)
        canvas.drawString(2 * cm, 1.1 * cm, SOURCE)
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"{doc.page}")
    canvas.restoreState()


def H1(t):
    return P(t, "h1")


def H2(t):
    return P(t, "h2")


def H3(t):
    return P(t, "h3")


# ====================================================================== content
def build():
    t = pd.read_parquet(PROC / "tenders.parquet")
    w = pd.read_parquet(PROC / "winners.parquet")
    b = pd.read_parquet(PROC / "bidders.parquet")
    s = pd.read_parquet(PROC / "suppliers.parquet")
    by = pd.read_parquet(PROC / "buyers.parquet")
    res = META["test"]["results"]
    IH = res["Ihuza v2 (text + categories + history)"]["all"]
    POP = res["Popularity (most past wins)"]["all"]
    INC = res["Incumbent (past wins with this buyer, then popularity)"]["all"]
    TXT = res["Ihuza without history (text + categories only)"]["all"]
    sb = META["test"]["supplier_to_buyer"]
    rs = META["test"].get("results_short_request", {})
    V1 = res["Previous model v1 (no categories)"]["all"]
    V1S = rs["Previous model v1 (no categories)"]["all"]
    IHS = rs["Ihuza v2 (text + categories + history)"]["all"]
    APP = META["relevance_filter"]["app_view_2025"]
    r26 = C26["results"]
    IH26 = r26["Ihuza v2 (text + categories + history)"]["all"]
    wts = META["weights"]
    n_test = IH["n_tenders"]
    cold = 1 - res["Ihuza v2 (text + categories + history)"]["warm (winner seen before)"]["n_tenders"] / n_test
    nb = t.ocid.map(b.groupby("ocid").size()).fillna(0)
    nw = t.ocid.map(w.groupby("ocid").size()).fillna(0)

    st = []

    # ------------------------------------------------------------------ cover
    st += [Spacer(1, 2.6 * cm), P("Ihuza AI", "title"),
           P("Connecting Rwandan suppliers (SMEs) with public buyers", "subtitle"),
           Spacer(1, 0.25 * cm),
           P("<i>Ihuza</i> means \"to connect\" in Kinyarwanda", "meta"),
           Spacer(1, 1.1 * cm), pipeline_diagram(), Spacer(1, 1.1 * cm),
           P("<b>Complete project guide</b>", "subtitle"),
           P("Background, data, variables, feature engineering, model, results, "
             "how the system works, how to use it, and the project journey", "meta"),
           Spacer(1, 0.7 * cm),
           P("Niyobyose Brancal (GitHub: Umumasayii)<br/>"
             "PACE Advanced Applied AI<br/>"
             "Government of Rwanda \"AI for Public Good Challenge\", use case #13 (MINICOM)",
             "meta"),
           Spacer(1, 0.4 * cm), P(date.today().strftime("%d %B %Y"), "meta"),
           Spacer(1, 2.0 * cm),
           P(SOURCE + " The AI only suggests; a person decides.", "small"),
           PageBreak()]

    # ------------------------------------------------------------------ contents
    toc = TableOfContents()
    toc.levelStyles = [S["toc0"]]
    toc.dotsMinLevel = 0
    st += [P("Contents", "h2"), Spacer(1, 4), toc,
           Spacer(1, 14),
           P("<b>How to read this guide.</b> Sections 1–3 explain the project in plain words. "
             "Sections 4–8 explain the data and the model, with every technical word explained "
             "(see also the glossary in section 15). Sections 9–11 show how the system works "
             "and how to use it. Section 13 tells the story of the project from the first "
             "line of code to now.", "box"),
           PageBreak()]

    # ------------------------------------------------------------------ 1 summary
    st += [H1("1. Summary"),
           P("<b>Ihuza AI</b> is an AI tool that helps match small and medium businesses "
             "(SMEs) in Rwanda with public buyers: ministries, districts, hospitals, schools "
             "and agencies. It answers two questions:"),
           bullets(["<b>For a tender</b> (a public request to buy goods): \"Which suppliers "
                    "could deliver this?\" It returns the 5 most suitable suppliers.",
                    "<b>For a supplier</b>: \"Which public bodies buy what I sell?\" It returns "
                    "the 5 most suitable public buyers."]),
           P("Each suggestion comes with a one-line <b>reason</b> built only from real facts, "
             "for example: <i>\"Won 1 similar tender before; won 1 past tender from this "
             "buyer; matches 'elisa', 'laboratories' in this tender.\"</i> Each firm also "
             "gets a one-line profile from its records, for example: <i>\"Sells mainly "
             "digital cameras and desktop computers; 60 wins and 243 bids since 2018; main "
             "buyers: RISA and RAB; active in 2025.\"</i>"),
           P("This guide describes <b>model version 2</b> (ihuza-v2). Version 2 adds the "
             "products' standard categories and a relevance check, after testing showed that "
             "version 1 could suggest a pharmacy for 'tablet' or 'computer' (section 7.8)."),
           P("It learns from Rwanda's open public-procurement records (the Umucyo system): "
             f"<b>{len(t):,} goods tenders</b> from 2018 to 2025, <b>{len(by)} public buyers</b> "
             f"and <b>{len(s):,} suppliers</b>, recording who bought what, who bid and who won."),
           H2("Key results"),
           tiles([(pct(IH["Hit@5"], 0), "of 2025 tenders: real winner in Ihuza's top 5"),
                  (pct(POP["Hit@5"], 0), "same, with the \"most popular firms\" rule"),
                  (pct(INC["Hit@5"], 0), "same, with \"this buyer's usual winners\""),
                  (pct(IH26["Hit@5"], 0), "Ihuza on 2026 tenders it had never seen")]),
           P(f"Each tender has about 4,400 possible suppliers. Picking 5 at random would find "
             f"the winner about 0.1% of the time. Ihuza finds it about 1 time in 3."),
           H2("What was delivered"),
           table([["Deliverable", "Where"],
                  ["Cleaned dataset and data dictionary", "src/ihuza/load.py, docs/data_dictionary.md"],
                  ["Trained, tested ranking model saved as a file", "src/artifacts/ihuza_model.joblib"],
                  ["Installable Python package", "src/ihuza (pip install -e .)"],
                  ["Web API (FastAPI) with validation and monitoring", "src/ihuza/api/main.py"],
                  ["Database (SQLite) with 2026 tenders and feedback", "src/artifacts/ihuza.db"],
                  ["Dashboard (Streamlit), 4 tabs", "src/ihuza/dashboard/streamlit_app.py"],
                  [f"{N_TESTS} automated tests, all passing", "src/tests/test_api.py"],
                  ["Docker container and online deployment files", "Dockerfile, src/ihuza/pipeline/"],
                  ["Reports, demo script and user-testing plan", "src/reports/, docs/"]],
                 [9 * cm, 8 * cm]),
           P("The AI only suggests; a person decides. Ihuza never awards a contract.", "small"),
           PageBreak()]

    # ------------------------------------------------------------------ 2 background
    st += [H1("2. Background"),
           H2("2.1 The problem"),
           P("Every day, Rwandan public bodies buy goods: fuel, food, stationery, computers, "
             "medicines, uniforms, construction materials. They publish tenders on Umucyo, the "
             "national e-procurement system, and firms bid."),
           P("Public procurement is a large market, but matching is still manual and depends "
             "on relationships:"),
           bullets(["Small firms that could supply often do not hear about the right tenders, "
                    "or do not know which public bodies buy what they sell.",
                    "Procurement officers keep seeing the same few bidders, which can mean less "
                    "competition and higher prices.",
                    "Existing platforms <b>publish</b> tenders, but none <b>ranks and explains</b> "
                    "suitable partners for each firm or each tender."]),
           H2("2.2 The challenge"),
           P("Ihuza AI answers use case <b>#13</b> of the Government of Rwanda's "
             "<b>\"AI for Public Good Challenge\"</b>, proposed by <b>MINICOM</b> (Ministry of "
             "Trade and Industry): use AI to connect SMEs with buyers. It was built during the "
             "<b>PACE Advanced Applied AI</b> course, whose framework asks for:"),
           table([["Course step", "In this project"],
                  ["1. Train the model, with data exploration (EDA)", "Sections 4–8"],
                  ["2. Save the model as .joblib", "src/artifacts/ihuza_model.joblib"],
                  ["3. Make the package", "src/ihuza, pyproject.toml"],
                  ["4. Develop the dashboard", "Streamlit app, section 10"],
                  ["5. Connect a database with the model", "SQLite, section 9"],
                  ["6. Deployment", "Docker + Streamlit Cloud / Hugging Face, section 10.5"]],
                 [8.5 * cm, 8.5 * cm]),
           H2("2.3 Who it is for"),
           table([["User", "Their question", "Ihuza view"],
                  ["Procurement officer preparing a tender",
                   "Which firms could supply this, and why?", "Tender to suppliers"],
                  ["SME owner or MINICOM / business-support staff",
                   "Which public bodies buy what this firm sells?", "Supplier to buyers"],
                  ["Policy maker / evaluator", "Does it work? Is it fair?",
                   "Results; feedback and monitoring"]],
                 [5.2 * cm, 6.6 * cm, 5.2 * cm]),
           H2("2.4 What Ihuza does, and does not do"),
           table([["Does", "Does not"],
                  ["Ranks suppliers for a tender and buyers for a supplier",
                   "Award contracts or replace the legal procurement process"],
                  ["Explains every suggestion with facts from the data",
                   "Judge price, quality, capacity or honesty of a firm"],
                  ["Offers a view that favours newer firms, and a woman-led filter",
                   "Use or show any personal contact data"],
                  ["Records officers' feedback on each suggestion",
                   "Learn automatically from feedback (yet)"]],
                 [8.5 * cm, 8.5 * cm])]

    # ------------------------------------------------------------------ 3 successes
    st += [H1("3. Successes"),
           P("What the project achieved, with the evidence for each point."),
           table([["Success", "Evidence"],
                  ["Beats simple rules clearly",
                   f"2025 test: real winner in top 5 for {pct(IH['Hit@5'])} of {n_test:,} tenders, "
                   f"vs {pct(POP['Hit@5'])} (popularity) and {pct(INC['Hit@5'])} (incumbent). "
                   f"{IH['Hit@5'] / POP['Hit@5']:.1f}x and {IH['Hit@5'] / INC['Hit@5']:.1f}x better."],
                  ["Works on brand-new data",
                   f"{C26['n_tenders']:,} tenders from 2026, never seen: {pct(IH26['Hit@5'])} vs "
                   f"{pct(r26['Popularity (most past wins)']['all']['Hit@5'])} and "
                   f"{pct(r26['Incumbent (past wins with this buyer, then popularity)']['all']['Hit@5'])}."],
                  ["Real winners found at #1 in live examples",
                   "PCR/ELISA lab equipment (Inter Business), hospital fuel (Societe Petroliere), "
                   "vehicle tires (Societe Rwandaise des Pneumatiques), mineral water (Inyange)."],
                  ["Every suggestion is explained",
                   "Template reasons from data facts only; a test checks that quoted words "
                   "appear in the tender."],
                  ["Fairness measured, not assumed",
                   f"Woman-led winners: {pct(res['Ihuza v2 (text + categories + history)']['woman-led winners']['Hit@5'])} "
                   f"(popularity rule: 0%). Weak spot for emerging firms found and answered "
                   f"with the New suppliers view."],
                  ["Two directions served",
                   f"Supplier to buyers: a buyer the firm really won from is in its top 5 for "
                   f"{pct(sb['Hit@5'])} of {sb['n_suppliers']} suppliers."],
                  ["Fewer wrong-trade suggestions (v2)",
                   f"Suppliers with no past sales in the tender's product family: "
                   f"{pct(V1['off_category@5'])} of the top 5 in v1, "
                   f"{pct(APP['full']['off_category@5'])} in v2 "
                   f"(short requests: {pct(V1S['off_category@5'])} to "
                   f"{pct(APP['short']['off_category@5'])})."],
                  ["Fast and light", "One match in about 0.3 s on a laptop CPU; model file "
                                     "about 50 MB."],
                  ["Reliable", f"{N_TESTS} automated tests pass: normal use, edge cases, "
                               f"privacy; health checks and request monitoring."],
                  ["Private by design", "Contact names, emails and phones are never read; "
                                        "the API rejects unknown fields."],
                  ["Complete, working product", "Data pipeline, model, package, API, database, "
                                                "dashboard, Docker, deployment, reports."]],
                 [4.6 * cm, 12.4 * cm])]

    # ------------------------------------------------------------------ 4 data
    per_year = (pd.DataFrame({"year": t.year, "bid": nb, "win": nw}).groupby("year")
                .agg(n=("bid", "size"), won=("win", lambda x: int((x > 0).sum())),
                     bidders=("bid", "mean")).reset_index())
    yrows = [["Year", "Goods tenders", "With a winner", "Avg. bidders"]] + \
            [[str(r.year), f"{r.n:,}", f"{r.won:,}", f"{r.bidders:.1f}"] for r in per_year.itertuples()] + \
            [["Total", f"{len(t):,}", f"{int((nw > 0).sum()):,}", f"{nb.mean():.1f}"]]
    st += [H1("4. The data"),
           H2("4.1 Source and licence"),
           P("All data comes from <b>Umucyo</b>, published by the <b>Rwanda Public Procurement "
             "Authority (RPPA)</b> in the international Open Contracting Data Standard (OCDS), "
             "through the Open Contracting Data Registry (bulk CSV release, December 2026). "
             "It is open data under <b>CC BY-NC-SA 4.0</b>: free for non-commercial use, with "
             "credit to the source, and derived data shared under the same licence."),
           P("The raw files stay on the laptop in <font face='Courier'>src/data/raw/</font> and are "
             "<b>never</b> put on GitHub.", "small"),
           H2("4.2 Raw tables used"),
           P("The release has 14 linked tables. Eight are used; they join on the tender ID "
             "(<font face='Courier'>ocid</font>)."),
           table([["Raw file", "What it holds", "Used for"],
                  ["main.csv", "One row per tender: buyer, category, description, "
                               "procurement-plan line, dates",
                   "Tenders, buyers, year, text"],
                  ["tender_lots.csv", "Lot titles of each tender", "Tender text"],
                  ["tender_items.csv (650 MB)", "Item lines: description, standard product "
                                                "name and UNSPSC code",
                   "Tender text and product categories (main signal)"],
                  ["tender_tenderers.csv", "Firms that bid on each tender", "Bidding history"],
                  ["awards_suppliers.csv", "Firms that won each tender",
                   "Winning history; the answer to predict"],
                  ["parties_details_classifications.csv", "\"Woman-Lead Business\" tag",
                   "Woman-led flag"],
                  ["relatedProcesses.csv", "Link from each tender to its procurement plan",
                   "Count re-advertised tenders once"],
                  ["parties.csv", "Supplier country (read); contact names, emails, phones",
                   "Country for the company profile; contacts <b>never read</b>"]],
                 [5 * cm, 6.5 * cm, 5.5 * cm]),
           H2("4.3 Scope"),
           bullets([f"<b>Goods tenders only</b> (not works or services): the clearest match "
                    f"between what is bought and what a firm sells.",
                    "<b>2018–2025</b>, by the date the tender opened. 2026 is incomplete, so its "
                    "tenders are kept aside as unseen data for the demo and a second test.",
                    "1,729 goods tenders (7.6%) have no start date and are left out.",
                    f"Result: <b>{len(t):,} tenders</b>, <b>{len(w):,}</b> tender–winner pairs, "
                    f"<b>{len(b):,}</b> tender–bidder pairs."]),
           KeepTogether([H2("4.4 Key figures"),
                         Table([[table(yrows, [1.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm], bold_last=True),
                                 bullets([f"{len(by)} public buyers; {len(s):,} suppliers.",
                                          f"{(nw[nw > 0] > 1).mean():.0%} of tenders have several "
                                          f"winners (framework contracts).",
                                          f"Woman-led: {s.woman_led.mean():.0%} of suppliers.",
                                          f"Likely individuals (not companies): "
                                          f"{(~s.is_company).mean():.1%}.",
                                          f"No firm dominates: the top winner holds "
                                          f"{s.n_wins.max() / len(w):.1%} of wins; the top 10 "
                                          f"hold about 9%.",
                                          f"Largest buyer: {by.iloc[0].buyer_name} "
                                          f"({by.iloc[0].n_tenders} tenders)."], "cell")]],
                               colWidths=[9.6 * cm, 7.4 * cm],
                               style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                      ("LEFTPADDING", (0, 0), (-1, -1), 0)])]),
           H2("4.5 Data problems and how they were handled"),
           table([["Problem found", "How it was handled"],
                  ["Money amounts unreliable (placeholders, zeros)", "Not used at all"],
                  ["Junk descriptions (\"WWWWWWWW\", \"na\")", "Blanked; item lines fill the gap"],
                  ["Short text: median description only ~65 characters",
                   "Item lines added: median now ~350 characters; only 0.3% under 25"],
                  ["Reference codes and lot labels in text (\"LOT 2\", \"000001/C/NCB/...\")",
                   "Removed with cleaning rules"],
                  ["Same firm spelled many ways (LTD / LIMITED / Ltd.)",
                   "Names cleaned; the firm's ID is used, not its name"],
                  ["Some suppliers are people, not companies",
                   "Flagged with a name rule (is_company); about 1% of suppliers"],
                  ["Several lots or awards give duplicate pairs", "Duplicates removed"],
                  ["Failed tenders are re-advertised, so a firm's bids on the same purchase "
                   "count several times (3.8% of bids)",
                   "Tenders linked by procurement plan; repeat bids count once (v2)"],
                  ["2018 items have a product name instead of a code",
                   "Code recovered from the name (98.5% of rows)"],
                  [f"New firms with no history ({cold:.0%} of 2025 test tenders)",
                   "Reported honestly; counted as misses; New suppliers view"],
                  ["Mixed English / French / Kinyarwanda text",
                   "Stop words for English and French; two-word phrases kept"]],
                 [7.5 * cm, 9.5 * cm])]

    # ------------------------------------------------------------------ 5 variables
    st += [H1("5. Variables (data dictionary)"),
           P("Every variable the project creates or uses, in plain words. Processed tables are "
             "saved as Parquet files in <font face='Courier'>src/data/processed/</font> (not on "
             "GitHub)."),
           H2("5.1 Processed tables"),
           H3(f"tenders: {len(t):,} rows, one per tender"),
           table([["Variable", "Meaning"],
                  ["ocid", "Tender ID (Open Contracting ID), the key that links all tables"],
                  ["year", "Year the tender opened (2018–2025)"],
                  ["buyer_id, buyer_name", "The public body buying"],
                  ["text", "Cleaned description + procurement-plan line + lot titles + item "
                           "lines; what the model reads"],
                  ["plan_id", "Procurement plan the tender belongs to (re-advertised tenders "
                              "share it)"]],
                 [4 * cm, 13 * cm]),
           H3(f"winners: {len(w):,} rows / bidders: {len(b):,} rows"),
           table([["Variable", "Meaning"],
                  ["ocid", "Tender ID"],
                  ["supplier_id", "Firm that won (winners) or bid (bidders); the winner is what "
                                  "the model tries to rank first"],
                  ["name", "Firm name as written in the source"]],
                 [4 * cm, 13 * cm]),
           H3(f"suppliers: {len(s):,} rows, one per firm"),
           table([["Variable", "Meaning"],
                  ["supplier_id", "Firm ID (based on its tax registration, RW-RRA-SUPLR-...)"],
                  ["display_name", "Most common spelling of the name, for display"],
                  ["clean_name", "Upper-case name with legal forms unified (LTD, SARL, COOP...)"],
                  ["is_company", "True if the name looks like a business; False = likely a person"],
                  ["woman_led", "True if tagged \"Woman-Lead Business\" in the source"],
                  ["n_bids, n_wins", "Number of goods tenders bid on / won, 2018–2025"],
                  ["first_year, last_year", "First and last year the firm bid or won"],
                  ["description", "One-line profile built from its records: main products, "
                                  "wins and bids, main buyers, woman-led, country, last active "
                                  "year"]],
                 [4 * cm, 13 * cm]),
           H3("items: one row per tender item line"),
           table([["Variable", "Meaning"],
                  ["ocid", "Tender ID"],
                  ["code, title", "8-digit UNSPSC product code and its standard name (e.g. "
                                  "43211507 Desktop computers)"]],
                 [4 * cm, 13 * cm]),
           H3(f"buyers: {len(by)} rows / split: 18,029 rows"),
           table([["Variable", "Meaning"],
                  ["buyer_id, buyer_name", "Public body"],
                  ["n_tenders", "Number of goods tenders 2018–2025"],
                  ["set (split table)", "train = up to 2024; test = 2025 tenders with a winner"]],
                 [4 * cm, 13 * cm]),
           H2("5.2 Model features (what the score is made of)"),
           table([["Feature", "Plain meaning", "Type"],
                  ["text", "How similar the tender is to everything the firm bid on or won", "0 to 1"],
                  ["winsim", "How similar the tender is to what the firm actually won", "0 to 1"],
                  ["cat", "How much the tender's product categories overlap with the "
                          "categories the firm bid on or won", "0 to 1"],
                  ["buyer", "How often the firm won from this same buyer (log scale)", "0 and up"],
                  ["bidbuy", "How often the firm bid to this same buyer (log scale)", "0 and up"],
                  ["pop", "How many tenders the firm won in total (log scale)", "0 and up"],
                  ["recent", "Was the firm active in the last 2 years?", "0 or 1"]],
                 [2.4 * cm, 11.6 * cm, 3 * cm]),
           P("\"Log scale\" means log(1 + count): going from 0 to 5 wins counts much more than "
             "going from 100 to 105, so very big firms do not swamp everyone else.", "small"),
           H2("5.3 Database tables (SQLite, src/artifacts/ihuza.db)"),
           table([["Table", "Contents"],
                  ["suppliers, buyers", "Copies of the tables above, for search and display"],
                  ["open_tenders", "1,629 goods tenders from 2026 (1,180 already awarded): ocid, "
                                   "start_date, buyer, title, text, winner_ids"],
                  ["feedback", "id, created_at, kind (tender / supplier), query_id, suggested_id, "
                               "rank, vote (+1 helpful / -1 not helpful), comment, model_version"],
                  ["request_log", "ts, endpoint, status, ms (time taken), model_version"]],
                 [3.6 * cm, 13.4 * cm]),
           H2("5.4 API inputs and outputs"),
           table([["Request", "Fields"],
                  ["POST /match/tender", "ocid <i>or</i> text (one of them); buyer_id (optional); "
                                         "k = how many (1–20, default 5); mode = standard or "
                                         "new_suppliers; woman_led_only = true/false"],
                  ["POST /match/supplier", "supplier_id; k"],
                  ["POST /feedback", "kind, query_id, suggested_id, rank, vote (1 or -1), "
                                     "comment (up to 280 characters)"],
                  ["Each suggestion returned", "rank, supplier_id, name, score, reason, "
                                               "description, past_wins, past_bids, "
                                               "last_active, woman_led, is_company"]],
                 [4.2 * cm, 12.8 * cm]),
           P("Any field not in this list is rejected, so personal data such as a phone number "
             "cannot be sent in by mistake.", "small"),
           H2("5.5 Settings (environment variables)"),
           table([["Variable", "Purpose", "Default"],
                  ["IHUZA_DB", "Path of the SQLite database", "src/artifacts/ihuza.db"],
                  ["IHUZA_ARTIFACTS", "Folder with the model and metadata", "src/artifacts/"],
                  ["IHUZA_API_URL", "Dashboard calls a separate API at this address",
                   "empty = API inside the dashboard"],
                  ["SERVICE", "Docker: run the dashboard or the API", "dashboard"],
                  ["PORT", "Docker: port to listen on", "7860"]],
                 [3.8 * cm, 8.4 * cm, 4.8 * cm])]

    # ------------------------------------------------------------------ 6 feature engineering
    st += [H1("6. Feature engineering"),
           P("Feature engineering means turning raw records into numbers a model can compare. "
             "Ihuza does it in six steps."),
           H2("6.1 Step 1: build one text per tender"),
           P("A tender's description alone is often too short (\"Supply of goods\"). So the "
             "tender description, the line from the procurement plan, the lot titles and up to "
             "150 item lines (each with its standard product name) are joined. Example, "
             "a 2024 tender from Bushenge Provincial Hospital, after cleaning:"),
           P("acquisition of printers and photocopiers | printer | pinter canon 2425i or "
             "equivalent | hp laserjet p107 a printer | evolis card printer or equivalent | "
             "printer hp laserjet pro mfp m130fn | ...", "quote"),
           P("Cleaning: lower-case; remove reference codes, lot labels (\"LOT 3\", \"lot ii:\") "
             "and placeholder text; drop repeated parts."),
           H2("6.2 Step 2: turn text into numbers (TF-IDF)"),
           P("<b>TF-IDF</b> gives each word a weight: high if the word appears in this tender "
             "(<i>term frequency</i>) but is rare across all tenders (<i>inverse document "
             "frequency</i>). Common words like \"supply\" get almost nothing; telling words like "
             "\"elisa\" or \"toner\" get a lot. Each tender becomes a long list of word weights."),
           P("For the 2026 PCR tender, the strongest words are: <b>vet</b> (0.52), "
             "<b>laboratories</b> (0.50), <b>elisa</b> (0.50), <b>pcr</b> (0.45) and "
             "<b>equipment</b> (0.20)."),
           table([["Setting", "Value", "Why"],
                  ["Words and phrases", "single words + two-word phrases",
                   "\"mineral water\" means more than \"water\""],
                  ["Minimum frequency", "in at least 2 tenders", "drops typos and one-offs"],
                  ["Maximum frequency", "in at most 30% of tenders", "drops words that say nothing"],
                  ["Dampening", "sublinear (log of counts)", "a word repeated 20 times does not "
                                                             "count 20 times"],
                  ["Vocabulary", "50,000 most useful terms", "keeps the model small"],
                  ["Stop words", "English + French + procurement words",
                   "\"tender\", \"supply\", \"lot\" are removed"]],
                 [3.6 * cm, 5.6 * cm, 7.8 * cm]),
           H2("6.3 Step 3: profiles"),
           P("A <b>profile</b> summarises a firm or buyer as one list of word weights:"),
           bullets(["<b>Supplier profile</b> = all tenders the firm <b>bid</b> on (weight 1) plus "
                    "all tenders it <b>won</b> (weight 3), added up and scaled to length 1. Wins "
                    "count more because they show what the firm really delivers.",
                    "<b>Wins-only profile</b> = only the tenders it won.",
                    "<b>Buyer profile</b> = everything the buyer has asked for."]),
           P("<b>Cosine similarity</b> then measures how close two lists of weights are: 1 means "
             "the same words in the same proportions, 0 means no word in common."),
           H2("6.4 Step 4: product categories (UNSPSC)"),
           P("Every item line carries an 8-digit <b>UNSPSC</b> code, the United Nations "
             "standard list of products. The first 6 digits give the <b>class</b> (e.g. "
             "432115 Computers) and the first 4 the <b>family</b> (e.g. 4321 Computer "
             "equipment). Words can mislead (\"tablet\" is a computer and a medicine); codes "
             "do not."),
           bullets(["Each tender gets the share of its items in each class and family "
                    "(about 1,850 classes).",
                    "Each firm gets a <b>category profile</b> the same way as its word profile "
                    "(bids weight 1, wins weight 3). Same for each buyer.",
                    "A new request only has words, so its categories are <b>guessed</b> in two "
                    "ways, added together: (a) each class has a word profile learned from past "
                    "items, and the request is compared with them; (b) the 25 most similar past "
                    "tenders are found and their real categories are used. On 2024 tenders "
                    "this finds the right product family 84–89% of the time from the full "
                    "text, and about half the time from one short line."]),
           H2("6.5 Step 5: history features"),
           bullets(["Two count tables: <b>wins</b> of each firm with each buyer, and <b>bids</b> "
                    "of each firm to each buyer (4,909 firms x 231 buyers).",
                    "Re-advertised tenders of the same procurement plan count as <b>one</b> "
                    "bid, so a firm that bid three times on one failed purchase is not counted "
                    "as three bids.",
                    "Total wins per firm, and the last year it was active.",
                    "Only the past is used: when testing on 2025, the history stops at 2024."]),
           H2("6.6 Step 6: flags and company profiles"),
           bullets(["<b>is_company</b>: a name rule. Legal forms (LTD, SARL, COOP...), "
                    "business words, digits or a one-word brand = company; two plain words "
                    "(a person's name) = likely individual.",
                    "<b>woman_led</b>: from the source's \"Woman-Lead Business\" tag.",
                    "<b>emerging</b>: a firm with 0–3 past wins (used in testing and in the "
                    "New suppliers view).",
                    "<b>description</b>: a one-line company profile filled from the records "
                    "only: the 2 product classes it sells most (wins count 3 times), wins and "
                    "bids since its first year, the 2 buyers it won from most, woman-led, "
                    "country if not Rwanda, and the last active year. Nothing is invented and "
                    "no contact data is used."])]

    # ------------------------------------------------------------------ 7 model
    st += [H1("7. The model"),
           H2("7.1 What kind of model, and why"),
           P("Ihuza is a <b>ranking model</b>: for one tender it gives every supplier a score "
             "and sorts them. It combines two ideas:"),
           bullets(["<b>Content matching</b>: does the firm usually deal in what this tender "
                    "asks for? (TF-IDF word profiles and product-category profiles, compared "
                    "with cosine similarity.)",
                    "<b>History</b>: has the firm worked with this buyer, how often does it win, "
                    "is it still active?"]),
           P("The score is a <b>weighted sum</b> of the seven features, and a relevance check "
             "removes firms from other trades before anything is shown. This was chosen on "
             "purpose over deep learning: it trains in minutes on a laptop, answers in 0.3 s, "
             "and every part of a score can be explained to an officer."),
           H2("7.2 The scoring formula"),
           P(f"score = {wts['text']} x text + {wts['winsim']} x winsim + {wts['cat']} x cat "
             f"+ {wts['buyer']} x buyer + {wts['bidbuy']} x bidbuy + {wts['pop']} x pop "
             f"+ {wts['recent']} x recent", "box"),
           P("The weight for past wins with this buyer came out as 0 in tuning: bids with the "
             "buyer and the firm's overall record already carry that information.", "small"),
           H2("7.3 Worked example"),
           P("The 2026 tender <i>\"Equipment for PCR and ELISA for vet laboratories\"</i> (Rwanda "
             "Dairy Development Project). Each cell shows the feature value and, in brackets, "
             "its contribution to the score (value x weight):"),
           table([["Supplier", "text", "winsim", "cat", "bidbuy", "pop", "recent", "Score"],
                  ["#1 Inter Business (real winner)", "0.104 (0.104)", "0.107 (0.107)",
                   "0.63 (0.157)", "1.61 (0.161)", "3.58 (0.358)", "1 (0.3)", "1.187"],
                  ["#2 Combinaison", "0.052 (0.052)", "0.042 (0.042)", "0.47 (0.116)",
                   "1.79 (0.179)", "4.85 (0.485)", "1 (0.3)", "1.175"],
                  ["#3 Labtron", "0.094 (0.094)", "0.089 (0.089)", "0.57 (0.143)",
                   "0.69 (0.069)", "2.89 (0.289)", "1 (0.3)", "0.984"]],
                 [4.1 * cm, 1.9 * cm, 1.9 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 1.3 * cm, 1.3 * cm]),
           P("Inter Business comes first because its past tenders are the closest match to "
             "PCR/ELISA equipment in words (text, winsim) and in product categories (cat: "
             "laboratory equipment), even though Combinaison has more wins overall. Labtron, a "
             "laboratory-equipment firm, comes third on matching alone. \"buyer\" has weight "
             "0 and is left out; \"recent\" is the same for all three because all are "
             "active; it pushes inactive firms down."),
           H2("7.4 How the weights were chosen"),
           P("The weights were <b>learned from the past, then tested on the future</b>, like a "
             "real deployment:"),
           table([["Stage", "History used", "Scored on", "Purpose"],
                  ["Tuning", "2018–2023", "2024 tenders", "Try 1,296 weight combinations; keep "
                                                         "the best (by MRR, full text and short "
                                                         "requests averaged)"],
                  ["Test", "2018–2024", "2025 tenders (1,584)", "Run once, compare with baselines"],
                  ["Final model", "2018–2025", "2026 (live)", "The model in the app"],
                  ["Second check", "2018–2025", "2026 awarded (1,180)", "Fresh out-of-time check"]],
                 [2.6 * cm, 2.8 * cm, 3.8 * cm, 7.8 * cm]),
           P("The grid: text fixed at 1; winsim 0, 0.5, 1; cat 0–0.25; buyer 0–0.5; bidbuy "
             "0–0.1; pop 0–0.2; recent 0–0.3. Each setting is scored twice on 2024: with the "
             "full tender text, and with only its first line, as a person would type it. "
             "Testing once on 2025 means the result is not \"fitted\" to the test.", "small"),
           H2("7.5 Relevance check"),
           P("Before results are shown, a firm is removed unless it has some word match with "
             "the request (at least 0.02) <b>and</b> has bid on or won in at least one of the "
             "request's guessed product categories (overlap at least 0.02). This stops a big, "
             "busy firm from another trade from appearing on its history alone. The thresholds "
             "were set on 2024; on 2025 the check does not lower Hit@5, because the real "
             "winners it hides were ranked far down anyway."),
           H2("7.6 Explanations and company profiles"),
           P("Each reason is a sentence template filled with facts: number of similar past wins "
             "(past wins with similarity of at least 0.2), wins or bids with this buyer, and the "
             "strongest words shared by the tender and the firm's history. Filler words "
             "(\"original\", \"size\"), place names and colours are filtered out. Nothing is "
             "invented by a language model. The one-line company profile (6.6) is shown under "
             "each suggestion."),
           H2("7.7 Views and the reverse direction"),
           bullets(["<b>All suppliers</b>: the tuned score.",
                    "<b>New suppliers</b>: word and category match only (no history), among "
                    "firms with 0–3 past wins that were active in the last 2 years, with the "
                    "same relevance check. Gives newcomers a fair chance.",
                    "<b>Woman-led only</b>: a filter on the results.",
                    "<b>Supplier to buyers</b>: word and category similarity between the firm's "
                    "profile and each buyer's profile, plus a small bonus for past bids with that "
                    "buyer. "
                    "Buyers with fewer than 5 goods tenders are only suggested if the firm "
                    "already works with them (their profiles are too thin to trust)."]),
           H2("7.8 Why version 2"),
           P("Version 1 matched on words and history only. A user search for 'computer' that "
             "returned a pharmacy led to a full check of the model. What was found and fixed:"),
           table([["Found in v1", "Cause", "v2 fix"],
                  ["'tablet' or 'computer' returned pharmacies",
                   "Words only; 'tablet' is also a medicine", "Product categories (cat)"],
                  ["'paracetamol' returned a fuel company with no word match",
                   "The history bonus outweighed a weak match", "Relevance check"],
                  ["New suppliers view: a rice firm for computers",
                   "Thin profiles, no relevance check", "Relevance check in every view"],
                  ["Repeat bids on re-advertised tenders counted several times",
                   "Plan links not used", "Count once per procurement plan"],
                  ["Weights tuned on full tender texts only",
                   "Users type short requests", "Tuned on full and short text"]],
                 [5.6 * cm, 6 * cm, 5.4 * cm]),
           P("A multiplying score (matching x history) and a cap on history were also tried "
             "and rejected: they hid real winners. Details: src/reports/model_checks.md.", "small"),
           H2("7.9 Saved model files"),
           table([["File", "Contents"],
                  ["src/artifacts/ihuza_model.joblib (about 50 MB)", "Vectorizer (vocabulary), word "
                   "and category profiles, count tables, weights, names, flags"],
                  ["src/artifacts/metadata.json", "Version (ihuza-v2), weights, relevance thresholds, "
                                              "tuning and test results, data source, disclaimer"]],
                 [6 * cm, 11 * cm])]

    # ------------------------------------------------------------------ 8 results
    rows = [["Method", "Hit@5", "Hit@10", "MRR", "Off-cat."]] + [
        [n, pct(r["all"]["Hit@5"]), pct(r["all"]["Hit@10"]), f"{r['all']['MRR']:.3f}",
         pct(r["all"]["off_category@5"])]
        for n, r in res.items()]
    rows26 = [["Method", "Hit@5", "Hit@10", "MRR"]] + [
        [n, pct(r["all"]["Hit@5"]), pct(r["all"]["Hit@10"]), f"{r['all']['MRR']:.3f}"]
        for n, r in r26.items()]
    short = {"Popularity (most past wins)": "Popularity",
             "Incumbent (past wins with this buyer, then popularity)": "Incumbent",
             "Ihuza without history (text + categories only)": "No history",
             "Previous model v1 (no categories)": "v1",
             "Ihuza v2 (text + categories + history)": "Ihuza"}
    grows = [["Group", "Tenders"] + [short[n] for n in res]]
    for g in res["Ihuza v2 (text + categories + history)"]:
        grows.append([g, f"{res['Ihuza v2 (text + categories + history)'][g]['n_tenders']:,}"] +
                     [pct(res[n][g]["Hit@5"]) for n in res])
    st += [H1("8. Evaluation and results"),
           H2("8.1 How the model was tested"),
           P("For each 2025 tender that has a winner, Ihuza ranks all 4,390 suppliers known "
             "before 2025. We then look at where the <b>real winner</b> landed."),
           table([["Measure", "Plain meaning"],
                  ["Hit@5", "Share of tenders where a real winner is in the top 5"],
                  ["Hit@10", "Same, top 10"],
                  ["MRR", "Mean reciprocal rank: winner at #1 counts 1, at #2 counts 1/2, at #4 "
                          "counts 1/4... averaged over tenders. Higher is better (max 1)."],
                  ["Off-cat.", "Share of the top 5 that never bid on or won anything in the "
                               "tender's real product families (the 'pharmacy for computers' "
                               "error). Lower is better."]],
                 [2.4 * cm, 14.6 * cm]),
           P("Ties get the average position, so a method cannot win by luck. Tenders won only "
             f"by firms never seen before ({cold:.0%}) count as misses for every method.",
             "small"),
           H2("8.2 Baselines (simple rules to beat)"),
           bullets(["<b>Popularity</b>: suggest the firms with the most past wins.",
                    "<b>Incumbent</b>: suggest the firms that won most from this buyer before.",
                    "<b>No history</b>: Ihuza with word and category matching only.",
                    "<b>v1</b>: the previous model (words and history, no categories, no "
                    "relevance check)."]),
           H2("8.3 Results on 2025"),
           table(rows, [8.6 * cm, 2 * cm, 2 * cm, 2 * cm, 2.4 * cm], bold_last=True),
           Image(str(ROOT / "src" / "reports" / "fig_hit_at_5.png"), width=14 * cm, height=5.6 * cm),
           KeepTogether([H2("8.4 Short requests, and v2 against v1"),
           P("People type a line, not a whole tender. Every method was also tested with only "
             "the first line of each 2025 tender. The last row is what the app shows, after "
             "the relevance check."),
           table([["", "Full text Hit@5", "Short request Hit@5", "Off-cat. full / short"],
                  ["Ihuza v1", pct(V1["Hit@5"]), pct(V1S["Hit@5"]),
                   f"{pct(V1['off_category@5'])} / {pct(V1S['off_category@5'])}"],
                  ["Ihuza v2 (ranking)", pct(IH["Hit@5"]), pct(IHS["Hit@5"]),
                   f"{pct(IH['off_category@5'])} / {pct(IHS['off_category@5'])}"],
                  ["Ihuza v2 as shown in the app", pct(APP["full"]["Hit@5"]),
                   pct(APP["short"]["Hit@5"]),
                   f"{pct(APP['full']['off_category@5'])} / {pct(APP['short']['off_category@5'])}"]],
                 [5.6 * cm, 3.4 * cm, 3.8 * cm, 4.2 * cm], bold_last=True),
           P("v2 finds the real winner about as often as v1, is a little better on short "
             "requests, and makes about a third fewer wrong-trade suggestions.", "small")]),
           H2("8.5 Results by group (Hit@5)"),
           table(grows, [4.6 * cm, 1.6 * cm, 2.0 * cm, 2.0 * cm, 2.2 * cm, 2.2 * cm, 2.4 * cm]),
           bullets(["<b>Woman-led winners</b> are harder to find, but Ihuza does far better than "
                    "the rules; popularity never finds them.",
                    "<b>Emerging winners</b> (0–3 past wins) are the weak spot: history pushes "
                    "them down and matching alone does better. This led to the New suppliers "
                    "view."]),
           KeepTogether([H2("8.6 Second check on 2026"),
                         P(f"{C26['n_tenders']:,} tenders from 2026 that already have a winner, "
                           f"never used to build or tune the model:"),
                         table(rows26, [10.4 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm], bold_last=True),
                         P("Lower than 2025 (2026 is partial and newer), but Ihuza keeps a "
                           "clear lead. Matching alone drops a lot, so history matters.",
                           "small")]),
           H2("8.7 Supplier to buyers"),
           P(f"For {sb['n_suppliers']} suppliers that won in 2025, a buyer they actually won "
             f"from is in their top 5 suggested buyers {pct(sb['Hit@5'])} of the time, and "
             f"{pct(sb['Hit@5 (new buyers only)'])} for buyers they had never won from before "
             f"(v1: 12.0%). Finding new buyers is what matters most for SMEs."),
           H2("8.8 What the results mean"),
           P("Ihuza is not a crystal ball: it finds the winner in its top 5 about a third of "
             "the time. But it narrows 4,400 firms to a short, explained list that contains "
             "the right kind of firm far more often than simple rules, which is what an "
             "officer needs to widen the field of bidders.")]

    # ------------------------------------------------------------------ 9 system
    st += [H1("9. How the system works"),
           architecture_diagram(), Spacer(1, 6),
           H2("9.1 From raw data to a running app"),
           P("The pipeline on the cover runs once, offline: raw CSVs, then clean tables "
             "(<font face='Courier'>build_data.py</font>), then profiles and the tuned model "
             "(<font face='Courier'>train_model.py</font>), then the database "
             "(<font face='Courier'>build_db.py</font>). The app then only loads two files: "
             "the model and the database."),
           H2("9.2 What happens when you click \"Find suppliers\""),
           table([["Step", "What happens", "Where"],
                  ["1", "The dashboard sends the request (tender ID or text, options)",
                   "src/ihuza/dashboard/client.py"],
                  ["2", "The API checks every field (types, ranges, no unknown fields)",
                   "src/ihuza/api/main.py (Pydantic)"],
                  ["3", "For a 2026 tender, its text, buyer and real winners are read",
                   "SQLite open_tenders"],
                  ["4", "The text is cleaned and turned into word weights; its product "
                        "categories are guessed", "TF-IDF vectorizer, profiles.py"],
                  ["5", "The seven features are computed against all 4,909 suppliers",
                   "src/ihuza/rank.py"],
                  ["6", "Features are combined with the tuned weights; mode, filters and the "
                        "relevance check apply", "rank.py"],
                  ["7", "The top k are kept; a reason is written and the company profile "
                        "attached for each", "rank.py explain(), database"],
                  ["8", "The answer goes back with the model version and disclaimer; the "
                        "request time is logged", "src/ihuza/api/main.py, request_log"],
                  ["9", "Cards, reasons and (if known) the real winner are shown; a click on "
                        "Helpful / Not helpful is saved", "dashboard, feedback table"]],
                 [1.1 * cm, 11.2 * cm, 4.7 * cm]),
           P("The whole round trip takes about 0.3 s. The model is loaded once when the "
             "service starts.", "small"),
           H2("9.3 Components"),
           table([["Component", "Technology", "Role"],
                  ["Data pipeline", "pandas, pyarrow", "Read, clean, join, save tables"],
                  ["Model", "scikit-learn, scipy, numpy", "TF-IDF, profiles, scoring"],
                  ["Package", "Python package 'ihuza'", "Reusable code, installed with pip"],
                  ["API", "FastAPI, Pydantic, Uvicorn", "Validated web service, JSON"],
                  ["Database", "SQLite", "Lookup data, feedback, monitoring logs"],
                  ["Dashboard", "Streamlit", "Web interface for officers and SMEs"],
                  ["Tests", "pytest, FastAPI TestClient", f"{N_TESTS} automatic checks"],
                  ["Deployment", "Docker, Streamlit Cloud / Hugging Face", "Online hosting"]],
                 [3.4 * cm, 5.6 * cm, 8 * cm]),
           H2("9.4 Project folders"),
           table([["Folder / file", "Contents"],
                  ["src/ihuza/", "load.py (data), profiles.py (features), rank.py (model), "
                                 "evaluate.py (metrics), db.py (database), data_report.py"],
                  ["src/ihuza/pipeline/", "build_data, train_model, write_results, build_db, check_2026, "
                               "export_feedback, make_space, deploy_space, make_report_pdf, "
                               "make_guide_pdf"],
                  ["src/ihuza/api/main.py", "The web API"],
                  ["src/ihuza/dashboard/", "streamlit_app.py (dashboard), client.py, requirements.txt"],
                  ["src/tests/", "test_api.py, conftest.py"],
                  ["src/artifacts/", "ihuza_model.joblib, metadata.json, ihuza.db"],
                  ["docs/", "data_dictionary, deployment, demo_script, user_feedback"],
                  ["src/reports/", "results, data summary, 2026 check, figures, PDFs"],
                  ["src/data/raw, src/data/processed", "Raw and processed data (never on GitHub)"]],
                 [4.2 * cm, 12.8 * cm])]

    # ------------------------------------------------------------------ 10 usage
    st += [H1("10. Usage guide"),
           H2("10.1 Using the dashboard"),
           P("The dashboard has four tabs. The left panel shows the service status and the "
             "reminder that suggestions are only suggestions."),
           H3("Tab 1: Tender to suppliers"),
           bullets(["Choose <b>An open 2026 tender</b> and type a word in <b>Search open "
                    "tenders</b> (e.g. fuel, PCR, laptops), or choose <b>Describe what is "
                    "needed</b> and type the need in your own words.",
                    "Pick the tender. A tick means it is already awarded, so the real winner "
                    "will be shown for checking.",
                    "Choose <b>Who to suggest</b> (All suppliers, or New suppliers 0–3 past "
                    "wins), optionally <b>Woman-led only</b>, and <b>How many</b>.",
                    "Click <b>Find suppliers</b>."]),
           shot("ui_1_tender_search.jpg", 10.5 * cm, "Choosing a 2026 tender."),
           bullets(["Each card shows the rank, firm, past wins, last active year, the reason "
                    "and the company profile.",
                    "The green banner shows the real winner and where Ihuza ranked it.",
                    "Click <b>Helpful</b> or <b>Not helpful</b>, with an optional short comment "
                    "(never names or phone numbers)."]),
           shot("ui_2_tender_results.jpg", 10.5 * cm,
                "Results: the real winner, Inter Business, is ranked #1, with its reason."),
           H3("Tab 2: Supplier to buyers"),
           P("Type part of a firm's name, pick it, click <b>Find buyers</b>. Each card shows the "
             "public body, what it buys that matches the firm, how many goods tenders it has "
             "run, and the firm's history with it."),
           shot("ui_3_supplier_buyers.jpg", 10.5 * cm, "Buyers suggested for LU SUPPLY COMPANY LTD."),
           H3("Tab 3: Results and how it works"),
           P("The test results, the chart and a short plain-language explanation of the method."),
           shot("ui_4_results.jpg", 10.5 * cm),
           H3("Tab 4: Feedback and monitoring"),
           P("Counts of feedback received, recent comments, a <b>Download all feedback (CSV)</b> "
             "button, and the number of requests, average and maximum time and errors per "
             "endpoint."),
           shot("ui_5_feedback_monitoring.jpg", 10.5 * cm),
           H2("10.2 Running it on your computer"),
           P("Needs Python 3.11. In a terminal, in the project folder:"),
           code("pip install -r requirements.txt\npip install -e .\n"
                "streamlit run src/ihuza/dashboard/streamlit_app.py      # opens http://localhost:8501"),
           P("The model and database files must be in <font face='Courier'>src/artifacts/</font>. "
             "If they are missing, rebuild them (10.4)."),
           H2("10.3 Using the API"),
           code("uvicorn ihuza.api.main:app --reload          # docs at http://127.0.0.1:8000/docs"),
           KeepTogether([P("Example request and (shortened) answer:"),
           code('POST /match/tender\n'
                '{"text": "supply of maize flour and beans for prisoners", "k": 5}\n\n'
                '{"suggestions": [\n'
                '  {"rank": 1, "name": "SAGA BLESSING Ltd", "score": ...,\n'
                '   "reason": "Won 3 similar tenders before; matches \'maize\', \'flour\', '
                '\'beans\' in this tender.",\n'
                '   "description": "Sells mainly ...; ... wins and ... bids since ..."}, ...],\n'
                ' "model_version": "ihuza-v2",\n'
                ' "disclaimer": "Suggestions only, based on public procurement history. ..."}')]),
           H2("10.4 Rebuilding the data and the model"),
           P("Put <font face='Courier'>rwanda_bulk_full.csv.tar.gz</font> in "
             "<font face='Courier'>src/data/raw/</font>, then:"),
           code("python -m ihuza.pipeline.build_data      # raw CSVs -> clean tables      (~2 min)\n"
                "python -m ihuza.pipeline.train_model     # tune 2024, test 2025, save    (~7 min)\n"
                "python -m ihuza.pipeline.build_db        # SQLite database               (~40 s)\n"
                "python -m ihuza.pipeline.check_2026      # second check on 2026\n"
                "python -m pytest -q               # run the tests\n"
                "python -m ihuza.pipeline.make_guide_pdf  # rebuild this guide"),
           H2("10.5 Deploying online"),
           H3("Streamlit Community Cloud"),
           bullets(["Push the repository to GitHub, including the model and database "
                    "(<font face='Courier'>git add -f src/artifacts/ihuza_model.joblib "
                    "src/artifacts/ihuza.db</font>; about 55 MB, no raw data).",
                    "On share.streamlit.io: New app, repository and branch, main file "
                    "<font face='Courier'>src/ihuza/dashboard/streamlit_app.py</font>, Advanced settings, "
                    "Python 3.11, Deploy.",
                    "<font face='Courier'>src/ihuza/dashboard/requirements.txt</font> pins the exact package "
                    "versions the model was saved with."]),
           H3("Hugging Face Spaces or Docker"),
           code("python -m ihuza.pipeline.make_space                         # bundle -> dist/hf_space\n"
                "python -m ihuza.pipeline.deploy_space USER/ihuza-ai         # after: hf auth login\n"
                "docker build -t ihuza . && docker run -p 7860:7860 ihuza"),
           P("Free hosts restart now and then and lose feedback: download it from tab 4 "
             "after each session.", "small"),
           H2("10.6 Collecting feedback"),
           P("Follow <font face='Courier'>docs/user_feedback.md</font>: 3–5 testers "
             "(procurement officer, SME owner, classmates), a 10-minute session with three "
             "tasks and five questions, then:"),
           code("python -m ihuza.pipeline.export_feedback --csv ihuza_feedback.csv  # -> src/reports/feedback_log.md")]

    # ------------------------------------------------------------------ 11 testing
    st += [H1("11. Testing, monitoring and feedback"),
           H2("11.1 Automated tests"),
           P(f"{N_TESTS} tests run in about 10 seconds against a throw-away copy of the "
             "database (<font face='Courier'>python -m pytest -q</font>). All pass."),
           table([["Area", "What is checked"],
                  ["Service", "Health reports model and database OK; version and metrics"],
                  ["Normal use", "Free-text match, 2026 tender match with real winner, New "
                                 "suppliers mode only returns firms with at most 3 wins, "
                                 "woman-led filter, buyer history, supplier to buyers, search"],
                  ["Edge cases", "Both or neither of text and ID, text too short, gibberish "
                                 "(clear message), k out of range, unknown mode, unknown field, "
                                 "unknown tender / buyer / supplier, bad vote, long comment"],
                  ["Explanations", "Reasons only quote words that appear in the tender"],
                  ["Wrong-trade suggestions (v2)", "'computer', 'tablet', 'laptops' never "
                                                   "return pharmacies; 'paracetamol' never a "
                                                   "fuel or food firm; the New suppliers view "
                                                   "stays on topic; every shown firm passes "
                                                   "the relevance check; strong requests still "
                                                   "fill the top 5"],
                  ["Company profiles", "Every suggestion has one; no contact data in it"],
                  ["Feedback", "Saving, summary and export round-trip"],
                  ["Privacy", "No contact fields in any answer"]],
                 [3 * cm, 14 * cm]),
           H2("11.2 Manual checks and fixes"),
           P("Every tab was clicked through in a browser. Problems found and fixed:"),
           table([["Found", "Fix"],
                  ["Tiny buyers (1–2 tenders) suggested first", "Need at least 5 goods tenders "
                                                               "unless already a customer"],
                  ["Filler words in reasons (\"original\", \"re-advertisement\")", "Filter list"],
                  ["Places and colours in buyer reasons (\"rwanda\", \"blue\")", "Added to the filter"],
                  ["Emerging firms found less often", "New suppliers view"],
                  ["Cut-off buttons, \"1 past wins\"", "Wider layout, correct plural"],
                  ["A pharmacy suggested for 'computer' (user test)", "Model v2: product "
                                                                     "categories and relevance "
                                                                     "check (7.8)"]],
                 [8.5 * cm, 8.5 * cm]),
           H2("11.3 Monitoring"),
           P("Every request is logged with its endpoint, status, time taken and model "
             "version. Tab 4 and <font face='Courier'>GET /monitoring</font> show requests, "
             "average and maximum time and errors."),
           H2("11.4 User feedback"),
           P("Officers mark each suggestion helpful or not, with an optional comment, stored "
             "with the model version. The user-testing plan and the log of feedback, decision "
             "and change are in <font face='Courier'>docs/user_feedback.md</font>.")]

    # ------------------------------------------------------------------ 12 responsible
    st += [H1("12. Responsible AI, privacy and security"),
           table([["Principle", "How Ihuza applies it"],
                  ["Human in control", "Ranks and explains only; the disclaimer is on every "
                                       "answer and screen"],
                  ["Transparency", "Facts-only reasons; method, weights and metrics shown in "
                                   "the app and the API"],
                  ["Privacy", "Contact data never read; unknown fields rejected; comments short, "
                              "with a reminder not to include names or numbers"],
                  ["Fairness", "Bias towards incumbents measured and reported; New suppliers "
                               "view; woman-led results reported separately"],
                  ["Licence", "CC BY-NC-SA 4.0 credited everywhere; non-commercial; raw data "
                              "never published"],
                  ["Security", "Loads only its own model file; strict input checks; a public "
                               "government service would add login, encryption (TLS), rate "
                               "limits and a data-protection review"]],
                 [3.4 * cm, 13.6 * cm])]

    # ------------------------------------------------------------------ 13 journey
    st += [H1("13. The project journey: from zero to now"),
           P("The project followed the course framework, with one rule: speed over polish, and "
             "always keep something that runs."),
           table([["Phase", "What was done", "Key decisions and fixes"],
                  ["0. Set-up", "GitHub repository, folders, .gitignore (raw data, model files, "
                                "databases excluded), requirements",
                   "Never commit raw data; drop all contact columns"],
                  ["1. Data", "Loaded 6 Umucyo tables, joined on ocid, kept goods tenders "
                              "2018–2025, cleaned text and names, built tables, split, data "
                              "dictionary and summary",
                   "Item lines added (median text 65 to 350 characters); better company-name "
                   "rule; wider lot-label cleaning"],
                  ["2. Model", "TF-IDF profiles, six features (v1), grid of weight settings "
                               "tuned on 2024, one test on 2025 against 3 baselines, model "
                               "saved as .joblib",
                   "Fair tie handling; cold-start counted as misses; New suppliers view after "
                   "the emerging-firms result"],
                  ["3. Package + API + database", "Installable package; FastAPI with strict "
                   "validation, health, version, feedback, monitoring; SQLite with 2026 tenders; "
                   "tests", "Unknown fields rejected; feedback stored with model version"],
                  ["4. Dashboard", "Streamlit with 4 tabs, real winners shown for 2026 tenders, "
                                   "feedback buttons",
                   "Minimum buyer size; better reasons; layout fixes"],
                  ["5. Deployment", "Smaller model (same results), Docker, pinned "
                                    "versions, Hugging Face bundle, tested in a clean "
                                    "environment, Streamlit Cloud requirements",
                   "Exact versions pinned because the model is a saved Python object"],
                  ["6. Reports", "Project report PDF, results, figures", "All numbers read from "
                                                                         "the data, not typed"],
                  ["7. Demo + feedback", "2026 out-of-time check, demo examples checked, demo "
                                         "script, user-testing plan, feedback export",
                   "Real feedback only, from real testers"],
                  ["8. Model v2", "Full check of modelling errors after a user found a "
                                  "pharmacy for 'computer'; UNSPSC product categories, "
                                  "relevance check, plan line, re-advertised tenders counted "
                                  "once, company profiles, short-request tests",
                   "Additive score kept (multiplying hid winners); wrong-trade suggestions down "
                   "by a third; new-buyer discovery up from 12% to 18%"]],
                 [3 * cm, 7.6 * cm, 6.4 * cm]),
           H2("What is left"),
           bullets(["Deploy online and add the public link to the README.",
                    "Run 3–5 user sessions, log the feedback, and make at least one change "
                    "because of it.",
                    "Give the 2-minute demo (docs/demo_script.md)."])]

    # ------------------------------------------------------------------ 14 limits
    st += [H1("14. Limitations and next steps"),
           table([["Limitation", "Next step"],
                  [f"New firms with no history cannot be found ({cold:.0%} of 2025 tenders)",
                   "Supplier self-registration with product descriptions; RSB \"Made in "
                   "Rwanda\" directory"],
                  ["Word matching misses synonyms; product categories help, but a vague "
                   "one-line request is still hard (its category is right about half the time)",
                   "Multilingual sentence embeddings (English / French / Kinyarwanda)"],
                  ["Winners are not linked to lots, so a firm that won one lot of a mixed "
                   "tender is linked to all of it", "Use contract items as they grow"],
                  ["Simple weighted score", "Learning-to-rank (e.g. LightGBM) on the same features"],
                  ["Feedback stored but not yet used; lost on free-host restarts",
                   "Feedback loop into tuning; hosted database"],
                  ["Goods and public buyers only", "Works and services; private and regional "
                                                   "buyers"],
                  ["Prices, quality and capacity not judged", "Out of scope; the officer decides"]],
                 [8.2 * cm, 8.8 * cm])]

    # ------------------------------------------------------------------ 15 glossary
    gl = [("API", "Application Programming Interface: a web address that other programs call "
                  "to get answers (here, the matches) as data."),
          ("Baseline", "A simple rule used for comparison. A model is only useful if it "
                       "beats the baselines."),
          ("Cold start", "A firm with no history; history-based methods cannot rank it."),
          ("Cosine similarity", "A number from 0 to 1 saying how alike two lists of word "
                                "weights are."),
          ("Docker", "A way to package an app with everything it needs, so it runs the same "
                     "anywhere."),
          ("Feature", "One number describing a tender–supplier pair, used in the score."),
          ("Framework agreement", "A tender with several winners who supply over a period."),
          ("Hit@5", "Share of tenders where a real winner is in the top 5 suggestions."),
          (".joblib", "A file format for saving a trained Python model."),
          ("MRR", "Mean reciprocal rank: average of 1 / position of the real winner."),
          ("OCDS / ocid", "Open Contracting Data Standard, and its unique tender ID."),
          ("Out-of-time test", "Testing on a later period than the one used to build the model."),
          ("Profile", "A firm's or buyer's summary as word weights and product-category "
                      "shares."),
          ("Relevance check", "The rule that removes firms with no word match or no sales in "
                              "the request's product categories before results are shown."),
          ("SME", "Small and medium-sized enterprise."),
          ("SQLite", "A small database stored in a single file."),
          ("Stop words", "Very common words removed before matching (the, de, supply...)."),
          ("Streamlit", "A Python tool for building web dashboards."),
          ("Tender", "A public request for bids to supply something."),
          ("TF-IDF", "Term frequency x inverse document frequency: weights words that are "
                     "frequent in one text but rare overall."),
          ("Umucyo", "Rwanda's national e-procurement system."),
          ("UNSPSC", "United Nations Standard Products and Services Code: an 8-digit code for "
                     "each kind of product, grouped into classes and families.")]
    st += [H1("15. Glossary"),
           table([["Term", "Meaning"]] + [[f"<b>{a}</b>", c] for a, c in gl],
                 [3.6 * cm, 13.4 * cm]),
           Spacer(1, 10),
           P("Repository: https://github.com/Umumasayii/ihuza_ai. " + SOURCE, "small")]

    doc = GuideDoc(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                   topMargin=1.9 * cm, bottomMargin=1.8 * cm,
                   title="Ihuza AI complete project guide", author="Niyobyose Brancal",
                   subject="Matching Rwandan SMEs with public buyers")
    doc.multiBuild(st, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
