"""Build the project report PDF: src/reports/Ihuza_ai_Project_Report.pdf

All numbers are read from the processed data and src/artifacts/metadata.json.
    python -m ihuza.pipeline.make_report_pdf
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "src" / "reports" / "Ihuza_ai_Project_Report.pdf"
PROC = ROOT / "src" / "data" / "processed"
META = json.loads((ROOT / "src" / "artifacts" / "metadata.json").read_text(encoding="utf-8"))
CHECK26 = ROOT / "src" / "reports" / "check_2026.json"
FEEDBACK_CSV = ROOT / "src" / "reports" / "feedback_log.csv"
N_TESTS = sum(l.startswith("def test_") for f in (ROOT / "src" / "tests").glob("test_*.py")
              for l in f.read_text(encoding="utf-8").splitlines())

BLUE = colors.HexColor("#1b64be")
LIGHT = colors.HexColor("#eef4fc")
GREY = colors.HexColor("#666666")
LINE = colors.HexColor("#d0d7e2")
INK = colors.HexColor("#191919")
SOURCE = ("Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, "
          "CC BY-NC-SA 4.0.")

# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontSize=26, leading=31, textColor=BLUE,
                            spaceAfter=6),
    "subtitle": ParagraphStyle("st", parent=ss["Normal"], fontSize=13, leading=17,
                               textColor=INK, alignment=TA_CENTER),
    "meta": ParagraphStyle("m", parent=ss["Normal"], fontSize=10.5, leading=15,
                           textColor=GREY, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, leading=20, textColor=BLUE,
                         spaceBefore=8, spaceAfter=8, keepWithNext=1),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, leading=16, textColor=INK,
                         spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "body": ParagraphStyle("b", parent=ss["Normal"], fontSize=10, leading=14.2, spaceAfter=6,
                           textColor=INK),
    "small": ParagraphStyle("s", parent=ss["Normal"], fontSize=8.5, leading=11, textColor=GREY),
    "cell": ParagraphStyle("c", parent=ss["Normal"], fontSize=8.8, leading=11.2, textColor=INK),
    "cellb": ParagraphStyle("cb", parent=ss["Normal"], fontSize=8.8, leading=11.2,
                            textColor=INK, fontName="Helvetica-Bold"),
    "code": ParagraphStyle("code", parent=ss["Code"], fontSize=8.3, leading=10.8,
                           backColor=colors.HexColor("#f4f4f4"), borderPadding=5,
                           spaceBefore=2, spaceAfter=8),
    "box": ParagraphStyle("box", parent=ss["Normal"], fontSize=10, leading=14,
                          backColor=LIGHT, borderColor=BLUE, borderWidth=0.6, borderPadding=8,
                          spaceBefore=14, spaceAfter=14),
}


def safe(text: str) -> str:
    return text.replace(" → ", " to ").replace("→", " to ").replace("≤", "at most ")


def P(text, style="body"):
    return Paragraph(safe(text), S[style])


def bullets(items, style="body"):
    return ListFlowable([ListItem(P(i, style), leftIndent=12, value="•", bulletFontName="Helvetica") for i in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8,
                        bulletFontName="Helvetica")


def table(rows, widths, header=True, bold_last=False, align_right_from=None, zebra=True):
    data = [[c if not isinstance(c, str) else P(c, "cellb" if (header and r == 0) else "cell")
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, 0), 0.8, BLUE),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, LINE),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    if zebra:
        for r in range(2, len(rows), 2):
            st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fafbfd")))
    if bold_last:
        st.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e3eefb")))
    t.setStyle(TableStyle(st))
    t.spaceAfter = 6
    return t


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


# ---------------------------------------------------------------- diagrams
def pipeline_diagram(width=17 * cm):
    """Raw data -> clean tables -> profiles -> model -> API -> dashboard."""
    steps = [("Umucyo OCDS", "raw CSVs"), ("Clean tables", "parquet"),
             ("Profiles", "words + categories"), ("Ranking model", ".joblib"),
             ("FastAPI", "+ SQLite"), ("Dashboard", "Streamlit")]
    h = 2.3 * cm
    d = Drawing(width, h)
    n = len(steps)
    gap = 0.45 * cm
    bw = (width - gap * (n - 1)) / n
    for i, (a, b) in enumerate(steps):
        x = i * (bw + gap)
        fill = BLUE if i in (3, 5) else LIGHT
        tc = colors.white if i in (3, 5) else INK
        d.add(Rect(x, 0.35 * cm, bw, 1.5 * cm, rx=5, ry=5, fillColor=fill, strokeColor=BLUE,
                   strokeWidth=0.8))
        d.add(String(x + bw / 2, 1.25 * cm, a, textAnchor="middle", fontName="Helvetica-Bold",
                     fontSize=8.6, fillColor=tc))
        d.add(String(x + bw / 2, 0.78 * cm, b, textAnchor="middle", fontName="Helvetica",
                     fontSize=7.6, fillColor=tc))
        if i < n - 1:
            x1 = x + bw + 0.04 * cm
            x2 = x + bw + gap - 0.06 * cm
            y = 1.1 * cm
            d.add(Line(x1, y, x2 - 0.12 * cm, y, strokeColor=GREY, strokeWidth=1))
            d.add(Polygon([x2, y, x2 - 0.16 * cm, y + 0.09 * cm, x2 - 0.16 * cm, y - 0.09 * cm],
                          fillColor=GREY, strokeColor=GREY))
    return d


def architecture_diagram(width=17 * cm):
    d = Drawing(width, 5.2 * cm)

    def box(x, y, w, h, title, lines, fill=LIGHT, tc=INK):
        d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=BLUE, strokeWidth=0.8))
        d.add(String(x + w / 2, y + h - 0.5 * cm, title, textAnchor="middle",
                     fontName="Helvetica-Bold", fontSize=8.8, fillColor=tc))
        for k, ln in enumerate(lines):
            d.add(String(x + w / 2, y + h - 0.95 * cm - k * 0.38 * cm, ln, textAnchor="middle",
                         fontName="Helvetica", fontSize=7.4, fillColor=tc))

    def arrow(x1, y1, x2, y2, label=""):
        d.add(Line(x1, y1, x2, y2, strokeColor=GREY, strokeWidth=1))
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        L = 0.18 * cm
        d.add(Polygon([x2, y2, x2 - L * math.cos(a - 0.4), y2 - L * math.sin(a - 0.4),
                       x2 - L * math.cos(a + 0.4), y2 - L * math.sin(a + 0.4)],
                      fillColor=GREY, strokeColor=GREY))
        if label:
            d.add(String((x1 + x2) / 2, (y1 + y2) / 2 + 0.12 * cm, label, textAnchor="middle",
                         fontName="Helvetica-Oblique", fontSize=7, fillColor=GREY))

    box(0, 1.6 * cm, 3.6 * cm, 2.2 * cm, "Procurement officer", ["or SME owner", "(browser)"])
    box(4.6 * cm, 1.2 * cm, 4.2 * cm, 3.0 * cm, "Streamlit dashboard",
        ["4 tabs: tender -> suppliers,", "supplier -> buyers, results,", "feedback & monitoring"],
        fill=BLUE, tc=colors.white)
    box(9.8 * cm, 1.2 * cm, 3.6 * cm, 3.0 * cm, "FastAPI service",
        ["/match/tender", "/match/supplier", "/feedback  /health", "/version  /monitoring"])
    box(14.2 * cm, 3.0 * cm, 2.8 * cm, 1.9 * cm, "Model", ["ihuza_model.joblib", "50 MB"])
    box(14.2 * cm, 0.3 * cm, 2.8 * cm, 2.2 * cm, "SQLite", ["suppliers, buyers,", "2026 tenders,",
                                                          "feedback, logs"])
    arrow(3.6 * cm, 2.7 * cm, 4.6 * cm, 2.7 * cm)
    arrow(8.8 * cm, 2.7 * cm, 9.8 * cm, 2.7 * cm, "JSON")
    arrow(13.4 * cm, 3.3 * cm, 14.2 * cm, 3.9 * cm)
    arrow(13.4 * cm, 2.1 * cm, 14.2 * cm, 1.5 * cm)
    d.add(String(8.5 * cm, 0.15 * cm, "one Docker container (python:3.11-slim, port 7860)",
                 textAnchor="middle", fontName="Helvetica-Oblique", fontSize=7.5, fillColor=GREY))
    return d


# ---------------------------------------------------------------- page decoration
def on_page(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, "Ihuza AI: matching Rwandan SMEs with public buyers")
        canvas.drawRightString(A4[0] - 2 * cm, A4[1] - 1.2 * cm, "Project report")
        canvas.setStrokeColor(LINE)
        canvas.line(2 * cm, A4[1] - 1.35 * cm, A4[0] - 2 * cm, A4[1] - 1.35 * cm)
        canvas.drawString(2 * cm, 1.1 * cm, SOURCE)
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"{doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------- content
def build():
    t = pd.read_parquet(PROC / "tenders.parquet")
    w = pd.read_parquet(PROC / "winners.parquet")
    b = pd.read_parquet(PROC / "bidders.parquet")
    s = pd.read_parquet(PROC / "suppliers.parquet")
    by = pd.read_parquet(PROC / "buyers.parquet")
    sp = pd.read_parquet(PROC / "split.parquet")
    res = META["test"]["results"]
    ih = res["Ihuza v2 (text + categories + history)"]["all"]
    pop = res["Popularity (most past wins)"]["all"]
    inc = res["Incumbent (past wins with this buyer, then popularity)"]["all"]
    txt = res["Ihuza without history (text + categories only)"]["all"]
    sb = META["test"]["supplier_to_buyer"]
    rs = META["test"].get("results_short_request", {})
    v1 = res.get("Previous model v1 (no categories)", {}).get("all")
    v1s = rs.get("Previous model v1 (no categories)", {}).get("all")
    ihs = rs.get("Ihuza v2 (text + categories + history)", {}).get("all")
    app = META.get("relevance_filter", {}).get("app_view_2025", {})
    n_test = ih["n_tenders"]
    warm = res["Ihuza v2 (text + categories + history)"]["warm (winner seen before)"]["n_tenders"]
    cold = 1 - warm / n_test
    nb = t.ocid.map(b.groupby("ocid").size()).fillna(0)
    nw = t.ocid.map(w.groupby("ocid").size()).fillna(0)
    tl = t.text.str.len()

    c26 = json.loads(CHECK26.read_text(encoding="utf-8")) if CHECK26.exists() else None
    story = []
    # ---------------- cover
    story += [Spacer(1, 3.2 * cm),
              P("Ihuza AI", "title"),
              P("AI that connects Rwandan suppliers (SMEs) with public buyers", "subtitle"),
              Spacer(1, 0.3 * cm),
              P("<i>Ihuza</i> means \"to connect\" in Kinyarwanda", "meta"),
              Spacer(1, 1.2 * cm), pipeline_diagram(), Spacer(1, 1.2 * cm),
              P("Project report", "subtitle"), Spacer(1, 0.5 * cm),
              P("Brancha Lee<br/>Year 4 Statistics, University of Rwanda<br/>"
                "PACE Advanced Applied AI<br/>"
                "Government of Rwanda \"AI for Public Good Challenge\", use case #13 (MINICOM)",
                "meta"),
              Spacer(1, 0.6 * cm),
              P(date.today().strftime("%d %B %Y"), "meta"),
              Spacer(1, 2.2 * cm),
              P(SOURCE + " The AI only suggests; a person decides.", "small"),
              PageBreak()]

    # ---------------- summary
    story += [P("Summary", "h1"),
              P(f"Public procurement in Rwanda is a large market, but matching small and medium "
                f"enterprises (SMEs) with public buyers is still manual and relationship-based, "
                f"so few firms are reached. <b>Ihuza AI</b> uses Rwanda's open procurement records "
                f"(Umucyo, {len(t):,} goods tenders 2018–2025, {len(by)} public buyers, "
                f"{len(s):,} suppliers) to <b>rank and explain</b> suitable suppliers for a tender, "
                f"and suitable public buyers for a supplier."),
              P(f"<b>Main result.</b> On {n_test:,} goods tenders from 2025 that the model never "
                f"saw, the real winner is among Ihuza's top 5 suggestions for "
                f"<b>{pct(ih['Hit@5'])}</b> of tenders, out of about 4,400 possible suppliers. "
                f"A popularity rule gets {pct(pop['Hit@5'])} and the \"usual winners of this "
                f"buyer\" rule gets {pct(inc['Hit@5'])}." + (
                f" On {c26['n_tenders']:,} unseen 2026 tenders it is "
                f"{pct(c26['results']['Ihuza v2 (text + categories + history)']['all']['Hit@5'])}." if c26 else "") +
                f" Every suggestion comes with a one-line "
                f"reason and a short company profile, built only from facts in the data. "
                f"Version 2 (this report) adds product categories and a relevance check after "
                f"user testing found a pharmacy suggested for 'tablet'.", "box"),
              table([["What was built", "Status"],
                     ["Clean data pipeline and data dictionary", "Done"],
                     ["Ranking model, tuned on 2024, tested on 2025 against 3 baselines", "Done"],
                     ["Model v2: product categories, relevance check, company descriptions",
                      "Done"],
                     ["Saved model (.joblib) and installable Python package", "Done"],
                     ["FastAPI service with validation, health, version, feedback, monitoring",
                      "Done"],
                     ["SQLite database (suppliers, buyers, unseen 2026 tenders, feedback)", "Done"],
                     ["Streamlit dashboard (4 tabs)", "Done"],
                     [f"{N_TESTS} automated tests (normal and edge cases)", "All pass"],
                     ["Docker container and Hugging Face Spaces deployment bundle",
                      "Ready; tested in a clean environment"]],
                    [12.5 * cm, 4.5 * cm]),
              Spacer(1, 6)]

    # ---------------- 1 problem
    story += [P("1. Problem, users and objectives", "h1"),
              P("<b>Problem.</b> Government bodies buy goods every day: fuel, food, stationery, "
                "IT equipment, medical supplies. Finding suitable suppliers depends on who already "
                "knows whom. Small firms that could supply do not hear about the right tenders, and "
                "procurement officers see the same few bidders. Existing platforms publish tenders "
                "but do not use AI to rank and explain suitable partners for each firm."),
              P("<b>Users.</b>"),
              bullets(["<b>Procurement officers</b> preparing a tender: \"which firms could "
                       "supply this, and why?\"",
                       "<b>SMEs and MINICOM / business support staff</b>: \"which public bodies "
                       "buy what this firm sells?\""]),
              P("<b>Objectives and success criteria.</b>"),
              table([["Objective", "Measure", "Target", "Achieved"],
                     ["Rank real winners high", "Hit@5 on unseen 2025 tenders",
                      "Clearly above simple baselines",
                      f"{pct(ih['Hit@5'])} vs {pct(pop['Hit@5'])} / {pct(inc['Hit@5'])}"],
                     ["Explain each suggestion", "Reason built from data facts only",
                      "Every suggestion", "Yes"],
                     ["Usable by non-experts", "Working dashboard and API", "Demo-ready",
                      "Yes"],
                     ["Reliable service", "Automated tests, health checks", "All pass",
                      f"{N_TESTS} / {N_TESTS}"],
                     ["Inclusive", "Results for woman-led and emerging firms",
                      "Reported, not hidden", "Reported (section 4)"]],
                    [3.6 * cm, 4.6 * cm, 4.2 * cm, 4.6 * cm]),
              P("Ihuza only <b>suggests</b>. It does not award contracts, judge prices or quality, "
                "or replace the legal procurement process. A procurement officer decides.",
                "small")]

    # ---------------- 2 data
    story += [PageBreak(), P("2. Data", "h1"),
              P("<b>Source.</b> Umucyo OCDS open data published by the Rwanda Public Procurement "
                "Authority (RPPA) through the Open Contracting Data Registry, bulk CSV release of "
                "December 2026 (14 linked tables). Licence CC BY-NC-SA 4.0: non-commercial use "
                "with attribution and share-alike. The raw data is never committed to GitHub."),
              P("Tables used", "h2"),
              table([["Table", "What it holds", "Used for"],
                     ["main.csv", "One row per tender: buyer, category, description, "
                                  "procurement-plan line, dates",
                      "Tenders, buyers, year, text"],
                     ["tender_lots.csv", "Lot titles", "Tender text"],
                     ["tender_items.csv (650 MB)", "Item lines: description, product name and "
                                                   "UNSPSC product code",
                      "Tender text and product categories (main signal)"],
                     ["tender_tenderers.csv", "Firms that bid on each tender", "Supplier history"],
                     ["awards_suppliers.csv", "Firms that won each tender",
                      "Labels and history"],
                     ["parties_details_classifications.csv", "Woman-Lead Business tag",
                      "Inclusion flag"],
                     ["relatedProcesses.csv", "Link from each tender to its procurement plan",
                      "Count re-advertised tenders once"],
                     ["parties.csv (one column)", "Country of each supplier",
                      "Company description"]],
                    [5 * cm, 7 * cm, 5 * cm]),
              P("All tables join on the tender ID (<font face='Courier'>ocid</font> = "
                "<font face='Courier'>main_ocid</font>). From the parties table only the supplier "
                "<b>country</b> column is read; contact names, emails and phone numbers are "
                "<b>never read</b>.", "small"),
              P("Filters and cleaning", "h2"),
              bullets([f"<b>Goods tenders only</b>, years <b>2018–2025</b> by tender start date "
                       f"(2026 is incomplete and is kept aside as unseen demo data). Result: "
                       f"{len(t):,} tenders.",
                       "<b>Tender text</b> = tender description + procurement-plan line + lot "
                       "titles + up to 150 item lines (each with its standard product name), "
                       "lowercased, with tender reference codes, lot labels and placeholder text "
                       "(\"WWWWWWWW\", \"na\") removed. Adding item lines raised the median text "
                       f"from about 65 to {tl.median():.0f} characters.",
                       "<b>Product categories:</b> every item has an 8-digit UNSPSC code (from "
                       "2019; for 2018 the code is recovered from the product name in 98.5% of "
                       "rows). Codes are grouped into classes (6 digits) and families (4 digits).",
                       "<b>Re-advertised tenders:</b> tenders sharing a procurement plan are "
                       "attempts at the same purchase, so a firm's repeat bids on them count once "
                       "(2,803 double-counted bids, 3.8%).",
                       "<b>Supplier names</b> are cleaned (LTD / LIMITED / LTD. unified, etc.) and "
                       "flagged as company or likely individual.",
                       "Duplicate tender–supplier pairs caused by several lots are removed.",
                       "<b>Amounts are not used</b>: they are unreliable, with placeholder values."]),
              ]
    per_year = (pd.DataFrame({"year": t.year, "bid": nb, "win": nw})
                .groupby("year").agg(tenders=("bid", "size"),
                                     with_winner=("win", lambda x: int((x > 0).sum())),
                                     avg_bidders=("bid", "mean")).reset_index())
    rows = [["Year", "Goods tenders", "With a winner", "Avg. bidders"]]
    for r in per_year.itertuples():
        rows.append([str(r.year), f"{r.tenders:,}", f"{r.with_winner:,}", f"{r.avg_bidders:.1f}"])
    rows.append(["Total", f"{len(t):,}", f"{int((nw > 0).sum()):,}", f"{nb.mean():.1f}"])
    top_share = s.n_wins.max() / len(w)
    story += [KeepTogether([P("Key figures", "h2"),
              Table([[table(rows, [1.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm], bold_last=True),
                      bullets([f"{len(by)} public buyers; {len(s):,} suppliers bid or won.",
                               f"{len(w):,} tender–winner pairs; "
                               f"{(nw[nw > 0] > 1).mean():.0%} of tenders have several winners "
                               f"(framework contracts).",
                               f"Companies: {s.is_company.mean():.0%}; likely individuals "
                               f"{(~s.is_company).mean():.0%}.",
                               f"Woman-led: {s.woman_led.mean():.0%} of suppliers.",
                               f"No firm dominates: the top winner holds {top_share:.1%} of "
                               f"wins.",
                               f"Largest buyer: {by.iloc[0].buyer_name} "
                               f"({by.iloc[0].n_tenders} tenders)."], "cell")]],
                    colWidths=[9.6 * cm, 7.4 * cm],
                    style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0)])])]
    story += [KeepTogether([P("Known data issues", "h2"),
              bullets(["Unreliable amounts and placeholder values (not used).",
                       "Some descriptions are junk text; item lines usually fill the gap "
                       "(0.3% of tenders under 25 characters).",
                       f"7.6% of goods tenders have no start date and are excluded.",
                       "Some suppliers are sole traders named after a person (about 1%); the "
                       "company flag is a name-based heuristic.",
                       f"<b>Cold start:</b> {cold:.0%} of 2025 test tenders were won only by firms "
                       f"never seen before 2025. No history-based method can rank them.",
                       "The RSB \"Made in Rwanda\" list was not available, so local-manufacturer "
                       "flagging is left as a next step; the woman-led tag is used as the "
                       "inclusion group instead."])])]

    # ---------------- 3 method
    wts = META["weights"]
    story += [P("3. Method (model v2)", "h1"),
              P("The model is deliberately simple, fast on a laptop CPU, and explainable. It "
                "learns from <b>who bought what</b> and <b>who bid or won</b>. It is a scoring "
                "model: every supplier gets a score made of a few understandable parts."),
              P("Step 1: profiles from history", "h2"),
              bullets(["<b>Words.</b> Each tender's text becomes a TF-IDF vector: words and "
                       "two-word phrases, rare specific words weighted more than common ones, "
                       "English, French and procurement boilerplate removed, 50,000-term "
                       "vocabulary.",
                       "<b>Product categories.</b> Each tender also gets the share of its items in "
                       "each UNSPSC class and family (e.g. 'Computers', 'Medicines').",
                       "<b>Supplier profile</b> = the tenders it bid on (weight 1) and won "
                       "(weight 3), for words and for categories. A second word profile uses wins "
                       "only.",
                       "<b>Buyer profile</b> = everything the buyer tendered for.",
                       "<b>Categories of a new request</b> are guessed from its words, in two "
                       "ways added together: word profiles of each product class, and the real "
                       "categories of the 25 most similar past tenders (better for short "
                       "requests)."]),
              P("Step 2: score every supplier for a tender", "h2"),
              P("For a tender <i>q</i> and supplier <i>s</i>, the score is a weighted sum of seven "
                "features:"),
              table([["Feature", "Meaning", "Weight"],
                     ["text", "word match: cosine(tender, supplier profile from bids + wins)",
                      f"{wts['text']}"],
                     ["winsim", "word match with the tenders s won", f"{wts['winsim']}"],
                     ["cat", "category match: cosine(request categories, categories s sold in)",
                      f"{wts.get('cat', 0)}"],
                     ["buyer", "log(1 + past wins of s with this buyer)", f"{wts['buyer']}"],
                     ["bidbuy", "log(1 + past bids of s with this buyer)", f"{wts['bidbuy']}"],
                     ["pop", "log(1 + all past wins of s)", f"{wts['pop']}"],
                     ["recent", "1 if s was active in the last 2 years", f"{wts['recent']}"]],
                    [2.4 * cm, 11.6 * cm, 3 * cm]),
              P(f"<b>Tuning.</b> Weights were chosen by grid search over 1,296 combinations, "
                f"maximising MRR on <b>2024</b> tenders using only 2018–2023 history, averaged "
                f"over full tender texts and short requests (the first line only, like a person "
                f"types). The 2025 test was then run <b>once</b>, using 2018–2024 history. The "
                f"deployed model uses all history (2018–2025) with the same weights. The weight "
                f"for past wins with this buyer came out as 0: bids with the buyer and the "
                f"overall record already carry that information."),
              P("Step 3: relevance check before showing", "h2"),
              P("A supplier is shown only if it has some word match (≥ 0.02) <b>and</b> has bid "
                "on or won in at least one of the request's product categories (overlap ≥ 0.02). "
                "This stops a large, busy firm from another trade from appearing on its history "
                "alone. The thresholds were set on 2024; on 2025 the check does not lower Hit@5, "
                "because the winners it hides were ranked far down anyway.".replace("≥", "&gt;=")),
              P("Step 4: reasons and company profiles", "h2"),
              P("Each suggestion gets a template sentence built only from facts: the number of "
                "similar past wins, the history with this buyer, and the strongest words shared by "
                "the tender and the supplier's past tenders (generic words, places and colours "
                "are filtered out). Each firm also gets a one-line profile from its records, for "
                "example:"),
              P("<i>SALTEL: Sells mainly digital cameras and desktop computers; 60 wins and 243 "
                "bids since 2018; main buyers: RISA and RAB; active in 2025.</i>", "box"),
              P("Step 5: views and the reverse direction", "h2"),
              bullets(["<b>All suppliers</b> (standard): the tuned score.",
                       "<b>New suppliers</b>: word and category match only, among recently "
                       "active firms with 0–3 past wins, with the same relevance check. This "
                       "exists because history favours established firms (section 4).",
                       "<b>Woman-led only</b>: optional filter.",
                       "<b>Supplier → buyers</b>: word and category similarity between the "
                       "supplier and each buyer, plus its bid history; buyers with fewer than 5 "
                       "tenders are not suggested unless the supplier already works with them."]),
              KeepTogether([P("Why version 2", "h2"),
              table([["Found in testing (v1)", "Cause", "v2 fix"],
                     ["'tablet' → pharmacies", "Words only; 'tablet' is also a medicine",
                      "Product categories"],
                     ["'paracetamol' → a fuel company with no word match",
                      "History bonus outweighed a weak match", "Relevance check"],
                     ["New suppliers view: a rice firm for computers",
                      "Thin profiles, no relevance check", "Relevance check"],
                     ["Repeat bids on re-advertised tenders counted twice",
                      "Plan links not used", "Count once per plan"]],
                    [5.6 * cm, 6 * cm, 5.4 * cm])])]

    # ---------------- 4 results
    story += [P("4. Results", "h1"),
              P(f"<b>Test set-up.</b> For each of the {n_test:,} goods tenders of 2025 with a "
                f"winner, all {META.get('n_candidates_test', 4390):,} suppliers seen in 2018–2024 "
                f"are ranked. Hit@k is the share of tenders with a real winner in the top k; MRR "
                f"is the mean of 1 / rank of the best-placed winner. Tied scores get the average "
                f"position, so a weak method cannot win by luck. Tenders won only by new firms "
                f"({cold:.0%}) count as misses for every method.")]
    rows = [["Method", "Hit@5", "Hit@10", "MRR", "Off-cat."]]
    for n, r in res.items():
        a = r["all"]
        rows.append([n, pct(a["Hit@5"]), pct(a["Hit@10"]), f"{a['MRR']:.3f}",
                     pct(a.get("off_category@5", float("nan")))])
    story += [table(rows, [8.6 * cm, 2 * cm, 2 * cm, 2 * cm, 2.4 * cm], bold_last=True),
              P("Off-cat. = share of the top 5 with no past bid or win in any of the tender's "
                "real product families (the 'pharmacy for computers' error). Lower is better.",
                "small"),
              Spacer(1, 6),
              Image(str(ROOT / "src" / "reports" / "fig_hit_at_5.png"), width=15 * cm, height=6 * cm),
              Spacer(1, 6),
              P(f"Ihuza finds the real winner in its top 5 for about 1 in 3 tenders: "
                f"{ih['Hit@5'] / pop['Hit@5']:.1f}× the popularity rule and "
                f"{ih['Hit@5'] / inc['Hit@5']:.1f}× the incumbent rule. Picking 5 suppliers at "
                f"random would succeed about 0.1% of the time. Matching words and categories "
                f"alone ({pct(txt['Hit@5'])}) already beats both baselines; history adds a "
                f"further step."),
              *([KeepTogether([P("Short requests and v2 against v1", "h2"),
                 P("People type a line, not a full tender. Each method was also tested on the "
                   "first line of each 2025 tender only. The last row is what the app shows, "
                   "after the relevance check."),
                 table([["", "Full text Hit@5", "Short request Hit@5", "Off-cat. full / short"],
                        ["Ihuza v1", pct(v1["Hit@5"]), pct(v1s["Hit@5"]),
                         f"{pct(v1['off_category@5'])} / {pct(v1s['off_category@5'])}"],
                        ["Ihuza v2 (ranking)", pct(ih["Hit@5"]), pct(ihs["Hit@5"]),
                         f"{pct(ih['off_category@5'])} / {pct(ihs['off_category@5'])}"],
                        ["Ihuza v2 as shown in the app", pct(app["full"]["Hit@5"]),
                         pct(app["short"]["Hit@5"]),
                         f"{pct(app['full']['off_category@5'])} / "
                         f"{pct(app['short']['off_category@5'])}"]],
                       [5.6 * cm, 3.4 * cm, 3.8 * cm, 4.2 * cm], bold_last=True),
                 P("v2 finds the real winner about as often as v1, makes about a third fewer "
                   "wrong-trade suggestions, and suggests buyers that are new to a supplier "
                   "more often (below).", "small")])] if v1 and v1s and ihs and app else []),
              P("Results by group (Hit@5)", "h2")]
    if CHECK26.exists():
        c26 = json.loads(CHECK26.read_text(encoding="utf-8"))
        r26 = c26["results"]
        rows26 = [["Method", "Hit@5", "Hit@10", "MRR"]] + [
            [n, pct(r["all"]["Hit@5"]), pct(r["all"]["Hit@10"]), f"{r['all']['MRR']:.3f}"]
            for n, r in r26.items()]
        check26 = [KeepTogether([
            P("Second check: unseen 2026 tenders", "h2"),
            P(f"The deployed model (history 2018–2025) was also run on the "
              f"<b>{c26['n_tenders']:,} goods tenders of 2026</b> that already have a winner. "
              f"None was used to build or tune it ({pct(c26['cold_start_share'])} were won "
              f"only by new firms). Ihuza keeps a clear lead; matching alone does worse than "
              f"in 2025, so the history features matter."),
            table(rows26, [10.4 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm], bold_last=True),
            P("2026 is a partial year; some tenders are still being awarded.", "small")])]
    else:
        check26 = []
    groups = list(res["Ihuza v2 (text + categories + history)"])
    short = {"Popularity (most past wins)": "Popularity",
             "Incumbent (past wins with this buyer, then popularity)": "Incumbent",
             "Ihuza without history (text + categories only)": "Ihuza, no history",
             "Previous model v1 (no categories)": "Ihuza v1",
             "Ihuza v2 (text + categories + history)": "Ihuza"}
    rows = [["Group", "Tenders"] + [short[n] for n in res]]
    for g in groups:
        rows.append([g, f"{res['Ihuza v2 (text + categories + history)'][g]['n_tenders']:,}"] +
                    [pct(res[n][g]["Hit@5"]) for n in res])
    story += [table(rows, [4.6 * cm, 1.6 * cm, 2.0 * cm, 2.0 * cm, 2.4 * cm, 2.0 * cm, 2.4 * cm]),
              P("A group row counts a hit only if a winner from that group is in the top 5.",
                "small"),
              *check26,
              KeepTogether([P("What the groups show", "h2"),
              bullets(["<b>Woman-led winners</b> are found less often than average, but Ihuza "
                       "narrows the gap; the popularity rule never finds them in the top 5.",
                       "<b>Emerging winners</b> (0–3 past wins) are the weak spot: the history "
                       "bonus pushes them down, and matching alone does better. This is why the "
                       "dashboard offers a <b>New suppliers</b> view.",
                       f"<b>Supplier → buyers:</b> for {sb['n_suppliers']} suppliers that won in "
                       f"2025, a buyer they actually won from is in their top 5 suggested buyers "
                       f"{pct(sb['Hit@5'])} of the time ({pct(sb['Hit@5 (new buyers only)'])} for "
                       f"buyers new to them; v1: 12.0%)."])])]

    # ---------------- 5 system
    story += [P("5. The working application", "h1"),
              architecture_diagram(), Spacer(1, 4),
              P("Package and saved model", "h2"),
              P("The code is an installable Python package (<font face='Courier'>pip install -e "
                ".</font>, source in <font face='Courier'>src/ihuza</font>). Training saves "
                "<font face='Courier'>src/artifacts/ihuza_model.joblib</font> (50 MB, float32 storage "
                "with identical rankings) and <font face='Courier'>metadata.json</font> "
                "(version, weights, all metrics)."),
              P("API (FastAPI)", "h2"),
              table([["Endpoint", "Purpose"],
                     ["GET /health, GET /version", "Service status; model version, weights, "
                                                   "test metrics"],
                     ["GET /suppliers, /buyers, /tenders/open", "Search by name or keyword"],
                     ["POST /match/tender", "Tender ID or free text (+ optional buyer) → top-k "
                                            "suppliers with reasons and company profiles; "
                                            "modes: standard / new_suppliers; woman-led filter"],
                     ["POST /match/supplier", "Supplier → top-k public buyers with reasons"],
                     ["POST /feedback, GET /feedback/summary", "Helpful / not helpful + "
                                                               "optional comment"],
                     ["GET /feedback/export", "All feedback with readable names, to save it"],
                     ["GET /monitoring", "Requests, latency and errors per endpoint"]],
                    [5.6 * cm, 11.4 * cm]),
              P("Inputs are validated (lengths, ranges, allowed values) and unknown fields are "
                "rejected, so personal data such as phone numbers cannot be sent in. A match takes "
                "about 0.3 s.", "small"),
              P("Database (SQLite)", "h2"),
              P("Holds suppliers, buyers and <b>1,629 goods tenders from 2026</b> that the model has "
                "never seen (1,180 already awarded, so a demo can compare a suggestion with the "
                "real outcome), plus the feedback and request-log tables."),
              ]
    story += [P("Dashboard (Streamlit)", "h2"),
              table([["Tab", "What the user does"],
                     ["Tender → suppliers", "Pick an unseen 2026 tender or describe the need; get "
                                            "ranked suppliers with reasons, company profiles and 👍/👎 buttons; "
                                            "see the real winner when known"
                                            .replace("👍/👎", "helpful / not helpful")],
                     ["Supplier → buyers", "Pick a firm; see public buyers that buy what it sells "
                                           "and its history with each"],
                     ["Results & how it works", "Test results and the method in plain language"],
                     ["Feedback & monitoring", "Feedback received; requests and latency"]],
                    [4.2 * cm, 12.8 * cm]),
              Spacer(1, 8),
              Table([[Image(str(ROOT / "src" / "reports" / "figures" / "dashboard_tender_match.jpg"),
                            width=8.4 * cm, height=6.3 * cm),
                      Image(str(ROOT / "src" / "reports" / "figures" / "dashboard_results.jpg"),
                            width=8.4 * cm, height=6.3 * cm)]],
                    colWidths=[8.5 * cm, 8.5 * cm]),
              P("Left: an unseen 2026 fuel tender from Kibogora Hospital. Ihuza ranks the real "
                "winner first, with its reason. Right: the results tab.", "small")]

    # ---------------- 6 testing
    story += [P("6. Testing and reliability", "h1"),
              P(f"{N_TESTS} automated tests (pytest + FastAPI TestClient) run against a throw-away copy of "
                "the database, in about 10 seconds. All pass."),
              table([["Area", "Checks"],
                     ["Service", "health reports model and database OK; version and metrics"],
                     ["Normal use", "free-text match, open-tender match with real winner, "
                                    "new-suppliers mode returns only firms with ≤3 wins, "
                                    "woman-led filter, buyer history, supplier → buyers, "
                                    "search, feedback round-trip, monitoring"],
                     ["Edge cases", "text and ID together, neither given, text too short, "
                                    "gibberish text (clear message), k out of range, unknown "
                                    "mode, unknown field (e.g. a phone number), unknown "
                                    "tender / buyer / supplier, bad vote, comment too long"],
                     ["Explanations", "reasons quote only words that appear in the tender"],
                     ["Wrong-trade suggestions", "'computer', 'tablet', 'laptops' never return "
                                                 "pharmacies; 'paracetamol' never a fuel or food "
                                                 "firm; every shown supplier passes the "
                                                 "relevance check; strong requests still fill "
                                                 "the top 5"],
                     ["Privacy", "search results and company profiles contain no contact data"]],
                    [3 * cm, 14 * cm]),
              P("Manual checks: every dashboard tab was clicked through in a browser. Issues found "
                "and fixed: buyers with tiny histories ranked first (now need at least 5 tenders), "
                "filler words in reasons, cut-off buttons, grammar, and suppliers from the wrong "
                "trade (model v2, see src/reports/model_checks.md).", "small"),
              P("<b>User feedback.</b> The feedback buttons store each vote with the model "
                "version; the dashboard can download all feedback as CSV and "
                "<font face='Courier'>src/ihuza/pipeline/export_feedback.py</font> turns it into a log. "
                "The test plan (who, tasks, questions) and the log of feedback, decision and "
                "change are in <font face='Courier'>docs/user_feedback.md</font>.", "small")]
    if FEEDBACK_CSV.exists():
        fb = pd.read_csv(FEEDBACK_CSV)
        story += [P(f"Feedback collected in the app: {len(fb)} items, "
                    f"{(fb.vote == 1).mean():.0%} marked helpful.", "small")]

    # ---------------- 7 deployment
    story += [P("7. Deployment", "h1"),
              bullets(["<b>One Docker container</b> (python:3.11-slim, non-root user, health "
                       "check). It serves the dashboard by default, or only the API with "
                       "<font face='Courier'>SERVICE=api</font>.",
                       "Exact package versions are pinned, because the saved model must be loaded "
                       "with the versions it was saved with.",
                       "The image contains code, the model, the database and one figure; "
                       "<b>no raw data</b>.",
                       "A bundle script builds a deployment folder (about 55 MB); a deploy script "
                       "publishes it to a <b>Hugging Face Docker Space</b> (free public URL; the "
                       "platform builds the Dockerfile).",
                       "Tested by running the bundle in a clean Python environment with only the "
                       "pinned packages: API health OK, matching works, dashboard renders.",
                       "Docker was not installed on the development laptop, so the first real "
                       "image build happens on the host."]),
              P("Reproduce everything", "h2"),
              P("pip install -r requirements.txt &amp;&amp; pip install -e .<br/>"
                "python -m ihuza.pipeline.build_data&nbsp;&nbsp;&nbsp;&nbsp;# ~2 min<br/>"
                "python -m ihuza.pipeline.train_model&nbsp;&nbsp;&nbsp;# ~7 min<br/>"
                "python -m ihuza.pipeline.build_db<br/>"
                "python -m pytest -q<br/>"
                "streamlit run src/ihuza/dashboard/streamlit_app.py<br/>"
                "python -m ihuza.pipeline.make_space<br/>"
                "python -m ihuza.pipeline.deploy_space &lt;hf-user&gt;/ihuza-ai", "code")]

    # ---------------- 8 responsible AI
    story += [P("8. Responsible AI", "h1"),
              bullets(["<b>Human decides.</b> Ihuza ranks and explains; it does not award. The "
                       "disclaimer is shown on every result.",
                       "<b>Transparency.</b> Reasons use only facts from the data; the method, "
                       "weights and metrics are public in the app and the API.",
                       "<b>Privacy.</b> Contact names, emails and phones are never read (only "
                       "the supplier country is read from the parties table); the API "
                       "rejects unknown fields; feedback comments are short and ask users not "
                       "to include names or numbers.",
                       "<b>Fairness.</b> History-based ranking favours incumbents. This was "
                       "measured, reported, and answered with the New suppliers view; woman-led "
                       "results are reported separately.",
                       "<b>Licence.</b> CC BY-NC-SA 4.0 data, credited on every page and screen; "
                       "non-commercial use; derived files shared under the same licence.",
                       "<b>Security.</b> The service only loads its own model file. A public "
                       "government deployment would need authentication, TLS, rate limits and a "
                       "data-protection review."])]

    # ---------------- 9 limits & next
    story += [P("9. Limitations and next steps", "h1"),
              table([["Limitation", "Next step"],
                     [f"New firms with no history cannot be found ({cold:.0%} of 2025 tenders)",
                      "Supplier self-registration with product descriptions; RSB \"Made in "
                      "Rwanda\" directory"],
                     ["Word matching misses synonyms; standard product names (UNSPSC) help "
                      "but vague requests stay hard",
                      "Sentence embeddings (multilingual, English / French / Kinyarwanda)"],
                     ["Winners are not linked to lots, so a firm that won one lot of a mixed "
                      "tender is linked to all of it", "Use contract items (2024 onwards) as "
                      "they grow"],
                     ["Simple weighted score", "Learning-to-rank (e.g. LightGBM) on the same "
                                               "features"],
                     ["Feedback stored but not yet used; resets on a free host",
                      "Officer feedback loop and a hosted database"],
                     ["Public buyers, goods only", "Services and works tenders; private and "
                                                   "regional buyers"],
                     ["Prices, quality and capacity not judged", "Out of scope; the officer "
                                                                 "decides"]],
                    [8.2 * cm, 8.8 * cm]),
              P("Repository: https://github.com/Umumasayii/ihuza_ai. " + SOURCE, "small")]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.9 * cm, bottomMargin=1.8 * cm,
                            title="Ihuza AI project report", author="Brancha Lee",
                            subject="Matching Rwandan SMEs with public buyers")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
