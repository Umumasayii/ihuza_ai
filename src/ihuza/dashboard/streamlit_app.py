"""Ihuza AI dashboard.

    streamlit run src/ihuza/dashboard/streamlit_app.py
        (uses the built-in API; or set IHUZA_API_URL=http://127.0.0.1:8000 to call a running
         `uvicorn ihuza.api.main:app`)

Look and feel: .streamlit/config.toml (theme, fonts) and src/ihuza/dashboard/style.css (layout, cards).
Every figure shown comes from the API's /version endpoint (src/artifacts/metadata.json), so the
app, README and reports quote the same numbers.
Suggestions only: a person decides.
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# make src/ importable when run with `streamlit run` and the package is not installed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ihuza.dashboard.client import ApiError, IhuzaClient  # noqa: E402

APP = Path(__file__).resolve().parent
SOURCE = ("Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, "
          "CC BY-NC-SA 4.0.")
UMUCYO = "https://www.umucyo.gov.rw"

st.set_page_config(page_title="Ihuza AI: find buyers for what you sell", page_icon="🤝",
                   layout="wide", initial_sidebar_state="expanded")
st.html(f"<style>{(APP / 'style.css').read_text(encoding='utf-8')}</style>")


@st.cache_resource(show_spinner="Loading the Ihuza model ...")
def get_client() -> IhuzaClient:
    return IhuzaClient()


@st.cache_data(ttl=600, show_spinner=False)
def cached_get(path: str, **params):
    return get_client().get(path, **params)


api = get_client()
ss = st.session_state

PERSIST = ("bhow", "bprod", "bname", "bcat", "bdesc", "bdist", "bcap", "sq", "ssel",
           "tsrc", "tq", "tsel", "ttext", "tbuy", "tmode", "twl", "tk", "rmetric", "rreq",
           "oprod", "ostatus", "ok")
for _k in PERSIST:
    if _k in ss:
        ss[_k] = ss[_k]

PRODUCT_EXAMPLES = {
    ":material/grass: Maize flour & beans": "Maize flour, beans and cooking oil",
    ":material/translate: Kinyarwanda": "Ifu y'ibigori, ibishyimbo n'amavuta yo guteka",
    ":material/computer: Laptops & printers": "Laptops, desktop computers and printers",
    ":material/park: Tree seedlings": "Production of tree seedlings (eucalyptus, grevillea, "
                                      "fruit trees)",
    ":material/medication: Medical supplies": "Medical consumables: gloves, syringes, reagents",
}
NEED_EXAMPLES = {
    ":material/park: Eucalyptus seedlings": "Production of 10,000 seedlings of Eucalyptus "
                                            "maidenii — Nyabihu District",
    ":material/computer: Laptops & printers": "Supply of laptops, desktop computers and printers",
    ":material/grass: Maize flour & beans": "Supply of maize flour, beans and cooking oil for "
                                            "school feeding",
    ":material/local_gas_station: Fuel": "Supply of fuel (diesel and petrol) for vehicles",
    ":material/construction: Building materials": "Supply of cement, iron sheets and "
                                                  "construction materials",
}
DISTRICTS = ["", "Bugesera", "Burera", "Gakenke", "Gasabo", "Gatsibo", "Gicumbi", "Gisagara",
             "Huye", "Kamonyi", "Karongi", "Kayonza", "Kicukiro", "Kirehe", "Muhanga", "Musanze",
             "Ngoma", "Ngororero", "Nyabihu", "Nyagatare", "Nyamagabe", "Nyamasheke", "Nyanza",
             "Nyarugenge", "Nyaruguru", "Rubavu", "Ruhango", "Rulindo", "Rusizi", "Rutsiro",
             "Rwamagana"]
STATUS_LABEL = {"awarded": "awarded", "open": "open (deadline not passed)",
                "cancelled": "cancelled", "deadline passed, no award published":
                "deadline passed, no award published", "no award published": "no award published"}


# ---------------------------------------------------------------- small helpers
def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def pct(x, d: int = 1) -> str:
    """One format for every rate in the app: 0.3348 -> '33.5%'."""
    return "–" if x is None else f"{100 * x:.{d}f}%"


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else ('es' if word.endswith(('ch', 'sh', 's')) else 's')}"


def highlight(reason: str) -> str:
    parts = re.split(r"'([^']{1,60})'", reason or "")
    return "".join(f"<span class='kw'>{esc(p)}</span>" if i % 2 else esc(p)
                   for i, p in enumerate(parts))


def section(title: str, sub: str = ""):
    st.markdown(f"<div class='hz-section'><h2>{esc(title)}</h2>"
                + (f"<p>{esc(sub)}</p>" if sub else "") + "</div>", unsafe_allow_html=True)


def label(text: str):
    st.markdown(f"<div class='hz-label'>{esc(text)}</div>", unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str, str]]):
    cells = "".join(f"<div class='hz-kpi {a}'><b>{esc(v)}</b><span>{esc(l)}</span>"
                    + (f"<small>{esc(n)}</small>" if n else "") + "</div>"
                    for v, l, n, a in items)
    st.markdown(f"<div class='hz-kpis'>{cells}</div>", unsafe_allow_html=True)


def empty_state(icon: str, title: str, text: str):
    st.markdown(f"<div class='hz-empty'><div class='big'>{icon}</div><h3>{esc(title)}</h3>"
                f"<div>{esc(text)}</div></div>", unsafe_allow_html=True)


def card_header(rank: int, name: str, chips: list[tuple[str, str]], reason: str):
    """Rank, name, evidence chips and the reason. No score or percentage: the ranking score
    is not a probability, so it is not shown as one."""
    chip_html = "".join(f"<span class='hz-chip {c}'>{esc(t)}</span>" for t, c in chips)
    st.markdown(
        f"<div class='hz-card-top'><div class='hz-rank {'r1' if rank == 1 else ''}'>{rank}</div>"
        f"<div class='hz-card-main'><div class='hz-name'>{esc(name)}</div>"
        f"<div class='hz-chips'>{chip_html}</div></div></div>"
        f"<div class='hz-reason'>{highlight(reason)}</div>", unsafe_allow_html=True)


def evidence_list(items: list[dict], with_buyer: bool):
    if not items:
        st.caption("No single past tender is worded closely enough to show here.")
        return
    rows = []
    for e in items:
        extra = []
        if with_buyer and e.get("buyer"):
            extra.append(esc(e["buyer"]))
        if e.get("outcome"):
            extra.append(esc(e["outcome"]))
        rows.append(f"<li><span class='y'>{e['year']}</span><div>{esc(e['title'])}"
                    + (f"<div class='o'>{' · '.join(extra)}</div>" if extra else "")
                    + "</div></li>")
    st.markdown("<ul class='hz-evi'>" + "".join(rows) + "</ul>", unsafe_allow_html=True)


def send_feedback(kind: str, query_id: str, suggested_id: str, rank: int, vote: int):
    comment = ss.get(f"cm_{kind}_{query_id}_{rank}", "")
    try:
        api.post("/feedback", {"kind": kind, "query_id": query_id, "suggested_id": suggested_id,
                               "rank": rank, "vote": vote, "comment": comment or None})
        ss.setdefault("voted", {})[(kind, query_id, rank)] = vote
        st.toast("Thank you, feedback saved." if vote == 1 else "Noted, thank you.",
                 icon=":material/thumb_up:" if vote == 1 else ":material/thumb_down:")
    except ApiError as e:
        st.toast(f"Could not save feedback: {e.detail}", icon=":material/warning:")


def feedback_row(kind: str, query_id: str, suggested_id: str, rank: int):
    voted = ss.get("voted", {}).get((kind, query_id, rank))
    if voted:
        st.caption(":material/check_circle: Thanks, marked "
                   + ("helpful" if voted == 1 else "not helpful"))
        return
    with st.container(horizontal=True, vertical_alignment="center", gap="small",
                      key=f"fb_{kind}_{query_id}_{rank}"):
        st.button("Helpful", icon=":material/thumb_up:", type="tertiary",
                  key=f"up_{kind}_{query_id}_{rank}", on_click=send_feedback,
                  args=(kind, query_id, suggested_id, rank, 1))
        st.button("Not helpful", icon=":material/thumb_down:", type="tertiary",
                  key=f"dn_{kind}_{query_id}_{rank}", on_click=send_feedback,
                  args=(kind, query_id, suggested_id, rank, -1))
        with st.popover("Comment", icon=":material/chat_bubble:", type="tertiary"):
            st.text_input("Comment (optional)", max_chars=280,
                          key=f"cm_{kind}_{query_id}_{rank}",
                          placeholder="No names or phone numbers",
                          help="Saved with your Helpful / Not helpful click.")


def results_header(title: str, chips: list[tuple[str, str]] = ()):
    """One summary line above every result list: what was searched and how many matches."""
    chip_html = "".join(f"<span class='hz-chip {c}'>{esc(t)}</span>" for t, c in chips)
    st.markdown(f"<div class='hz-results-h'><h3>{esc(title)}</h3>"
                f"<div class='hz-chips'>{chip_html}</div></div>", unsafe_allow_html=True)


def short(text: str, n: int = 60) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def export_button(rows: list[dict], filename: str, key: str):
    """Download the shortlist on screen as CSV (opens in Excel / Google Sheets)."""
    if rows:
        st.download_button("Export CSV", pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                           filename, "text/csv", icon=":material/download:", key=key,
                           type="tertiary")


GREEN, INK2, GRID = "#0E7C5A", "#3F5852", "#E6ECE7"


def bar_chart(df: pd.DataFrame, cat: str, val: str, *, horizontal: bool, title: str,
              cat_title: str, val_title: str, fmt: str = ",.0f", height: int = 260,
              labels: bool = False, sort=None):
    """One style for every single-series bar chart: one hue, 4px rounded data end,
    recessive grid, hover tooltip. Single series, so no legend."""
    c = alt.X if horizontal else alt.Y
    k = alt.Y if horizontal else alt.X
    base = alt.Chart(df).encode(
        k(f"{cat}:N", title=None, sort=sort if sort is not None else "-x" if horizontal else None,
          axis=alt.Axis(labelLimit=230, labelFontSize=12, labelAngle=0, ticks=False,
                        labelPadding=6)),
        c(f"{val}:Q", title=None,
          axis=alt.Axis(format=fmt, tickCount=4, grid=True, labelFontSize=11, domain=False,
                        ticks=False)))
    bars = base.mark_bar(color=GREEN, cornerRadiusEnd=4,
                         **({"height": {"band": 0.72}} if horizontal else
                            {"width": {"band": 0.72}})).encode(
        tooltip=[alt.Tooltip(f"{cat}:N", title=cat_title),
                 alt.Tooltip(f"{val}:Q", title=val_title, format=fmt)])
    chart = bars
    if labels:
        chart = bars + base.mark_text(align="left", dx=5, fontSize=12, fontWeight=600,
                                      color="#102A26").encode(
            text=alt.Text(f"{val}:Q", format=fmt))
    st.markdown(f"<div class='hz-chart-t'>{esc(title)}</div>", unsafe_allow_html=True)
    st.altair_chart(
        # fixed padding: the chart is sized to its card before the web font loads, so give
        # axis and value labels room instead of letting them clip at the card edge
        chart.properties(height=height, padding={"left": 16, "right": 28, "top": 4, "bottom": 4})
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor=GRID, labelColor=INK2)
        .configure(background="transparent"),
        width="stretch")


def show_error(e: ApiError):
    if e.status == 422 and isinstance(e.detail, list):
        st.warning("Please check the input: " + "; ".join(d.get("msg", "") for d in e.detail),
                   icon=":material/edit:")
    else:
        st.warning(str(e.detail), icon=":material/lightbulb:")


def fresh(key: str, sig: tuple):
    """Results are shown only for the inputs they were computed from. Any change to the
    inputs hides them until the user searches again (no stale results)."""
    saved = ss.get(key)
    if saved and saved["sig"] == sig:
        return saved["data"]
    if saved:
        st.info("The inputs changed since the last search. Press the button again to update "
                "the results.", icon=":material/refresh:")
    return None


def run(key: str, sig: tuple, path: str, body: dict, spinner: str):
    with st.spinner(spinner):
        try:
            ss[key] = {"sig": sig, "data": api.post(path, body)}
        except ApiError as e:
            ss.pop(key, None)
            show_error(e)


def fill(target: str, pick_key: str, examples: dict):
    pick = ss.get(pick_key)
    if pick:
        ss[target] = examples[pick]
        ss[pick_key] = None


# ---------------------------------------------------------------- service status
try:
    HEALTH, V = api.get("/health"), cached_get("/version")
except Exception as e:  # noqa: BLE001
    st.error(f"The Ihuza service is not reachable: {e}")
    st.stop()
DATA = V["data"]
T25, T25S = V["test_2025"], V.get("test_2025_short") or {}
APPV = V.get("app_view_2025") or {}
S2B = V.get("supplier_to_buyer_2025") or {}
B2B = V.get("business_to_buyer_2025") or {}

# ---------------------------------------------------------------- sidebar
LOGO = ("<svg width='34' height='34' viewBox='0 0 38 38' aria-hidden='true'>"
        "<rect width='38' height='38' rx='11' fill='#F5C04A'/>"
        "<circle cx='12' cy='19' r='5' fill='#0F2B26'/><circle cx='26' cy='19' r='5' "
        "fill='none' stroke='#0F2B26' stroke-width='3'/>"
        "<path d='M16 19h6' stroke='#0F2B26' stroke-width='3' stroke-linecap='round'/></svg>")
OK = HEALTH["status"] == "ok"
LAT = V.get("latency") or {}

PAGES = {"overview": ":material/dashboard: Overview",
         "buyers": ":material/storefront: Find buyers",
         "opportunities": ":material/campaign: 2026 tenders",
         "suppliers": ":material/groups: Find suppliers",
         "model": ":material/insights: Model & method",
         "feedback": ":material/forum: Feedback"}

with st.sidebar:
    st.markdown(f"<div class='hz-brand'>{LOGO}<div><b>Ihuza<span> AI</span></b>"
                "<small>Procurement matching</small></div></div>",
                unsafe_allow_html=True)
    st.markdown("<div class='hz-nav-h'>Menu</div>", unsafe_allow_html=True)
    PAGE = st.radio("Menu", list(PAGES), format_func=PAGES.get, key="page",
                    label_visibility="collapsed")

# ---------------------------------------------------------------- header (overview only)
if PAGE == "overview":
    st.markdown(
    f"""<div class='hz-top'>
  <div class='hz-top-main'>
    <span class='eyebrow'>Public procurement intelligence · Rwanda</span>
    <h1>Find buyers for <em>what you sell</em></h1>
    <p class='lead'>Match Rwandan suppliers with the public institutions that buy their
    products, and buyers with suppliers that have a track record. Every match shows the
    public records behind it.</p>
  </div>
  <div class='hz-stats'>
    <div class='hz-stat'><b>{DATA['n_tenders']:,}</b><span>past goods tenders</span></div>
    <div class='hz-stat'><b>{DATA['n_buyers']:,}</b><span>public buyers</span></div>
    <div class='hz-stat'><b>{DATA['n_suppliers']:,}</b><span>suppliers</span></div>
    <div class='hz-stat'><b>{esc(DATA['years'])}</b><span>years covered</span></div>
  </div>
</div>""", unsafe_allow_html=True)



def buyer_cards(res: dict, kind: str, query_id: str, registered: bool):
    for b in res["suggestions"]:
        chips = []
        if registered:
            pw, pb = b.get("past_wins") or 0, b.get("past_bids") or 0
            chips.append((f"{plural(pw, 'past win')} with this buyer", "good") if pw else
                         (f"bid {plural(pb, 'time')}, no win yet", "") if pb else
                         ("✨ new opportunity for this firm", "new"))
        n = b.get("related_tenders") or 0
        chips.append((f"{plural(n, 'related tender')} since 2018", "good" if n else ""))
        if b.get("last_related"):
            chips.append((f"latest {b['last_related']['year']}", ""))
        with st.container(key=f"card_n_{kind}{b['rank']}"):
            card_header(b["rank"], b["name"], chips, b["reason"])
            with st.expander("Evidence and next step", icon=":material/fact_check:"):
                if b.get("products"):
                    st.markdown("**Matching product words:** " + ", ".join(b["products"]))
                if b.get("last_related"):
                    lr = b["last_related"]
                    st.markdown(f"**Most recent related procurement:** {esc(lr['title'])} "
                                f"({lr.get('date') or lr['year']})")
                label("Past tenders by this buyer with close wording")
                evidence_list(b.get("evidence") or [], with_buyer=False)
                st.markdown(f"<div class='hz-next'><b>Suggested next step.</b> "
                            f"{esc(b['next_step'])} <a href='{UMUCYO}' target='_blank'>"
                            f"Open Umucyo</a></div>", unsafe_allow_html=True)
            feedback_row(kind, query_id, b["buyer_id"], b["rank"])
    st.caption(res["disclaimer"])


# ---------------------------------------------------------------- tab 0: overview
if PAGE == "overview":
    section("Market overview",
            "Rwanda's public goods procurement at a glance, from the open Umucyo records.")
    try:
        OV = cached_get("/stats/overview")
    except ApiError as e:
        OV = None
        show_error(e)
    if OV:
        sup, t26 = OV["suppliers"], OV["tenders_2026"]
        awarded = next((x["n"] for x in t26["by_status"] if x["status"] == "awarded"), 0)
        kpis([(f"{t26['total']:,}", "2026 goods tenders tracked",
               f"{pct(awarded / t26['total'], 0) if t26['total'] else '–'} already awarded", ""),
              (f"{sup['active_recent']:,}", f"Suppliers active since {sup['recent_from']}",
               f"of {sup['total']:,} in the records", "lake"),
              (f"{sup['emerging_active']:,}", "Emerging suppliers",
               "active recently, 0–3 past wins", "sun"),
              (pct(sup["woman_led"] / sup["total"], 0) if sup["total"] else "–",
               "Woman-led suppliers", f"{sup['woman_led']:,} firms tagged in the records",
               "clay")])

        c1, c2 = st.columns(2, gap="large")
        with c1, st.container(key="chart_years"):
            yrs = pd.DataFrame(OV["tenders_per_year"])
            if len(yrs):
                yrs["year"] = yrs["year"].astype(str)
                bar_chart(yrs, "year", "n", horizontal=False, cat_title="Year",
                          val_title="Goods tenders", title="Goods tenders per year, 2018–2025")
                st.caption("The records the model learned from.")
        with c2, st.container(key="chart_months"):
            mon = pd.DataFrame(t26["by_month"])
            if len(mon):
                mon["label"] = pd.to_datetime(mon["month"]).dt.strftime("%b")
                bar_chart(mon, "label", "n", horizontal=False, cat_title="Month",
                          val_title="Tenders published", sort=list(mon["label"]),
                          title="2026 goods tenders by month published")
                st.caption(f"{pd.to_datetime(mon['month'].iloc[-1]):%B %Y} may be incomplete "
                           "in the data release.")

        c3, c4 = st.columns(2, gap="large")
        with c3, st.container(key="chart_buyers"):
            tb = pd.DataFrame(OV["top_buyers"])
            tb["buyer"] = tb["name"].map(lambda x: short(x, 42))
            bar_chart(tb, "buyer", "n_tenders", horizontal=True, labels=True, height=330,
                      cat_title="Buyer", val_title="Goods tenders 2018–2025",
                      title="Most active public buyers, 2018–2025")
            st.caption("Goods tenders run by each institution.")
        with c4, st.container(key="chart_status"):
            stt = pd.DataFrame(t26["by_status"])
            stt["label"] = stt["status"].map(lambda x: STATUS_LABEL.get(x, x).capitalize())
            bar_chart(stt, "label", "n", horizontal=True, labels=True, height=330,
                      cat_title="Status", val_title="2026 tenders",
                      title="Status of 2026 goods tenders")
            st.caption("As published in the data release; check Umucyo for the latest.")

        with st.expander("Table view", icon=":material/table:"):
            t1, t2 = st.columns(2)
            t1.dataframe(pd.DataFrame(OV["top_buyers"]).rename(
                columns={"name": "Buyer", "n_tenders": "Goods tenders 2018–2025"}),
                hide_index=True, width="stretch")
            t2.dataframe(pd.DataFrame(t26["top_buyers"]).rename(
                columns={"name": "Buyer", "n": "2026 tenders"}),
                hide_index=True, width="stretch")

        st.markdown("<div class='hz-entries'>"
                    "<div class='hz-entry'>"
                    "<b>Supplier looking for buyers?</b><span>Open <i>Find buyers</i> to see who "
                    "bought products like yours, and <i>2026 tenders</i> to see who is buying "
                    "them now.</span></div>"
                    "<div class='hz-entry'><b>Buyer looking for suppliers?</b><span>Open "
                    "<i>Find suppliers</i>: describe a need, or explore 2026 tenders.</span>"
                    "</div></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 1: find buyers
if PAGE == "buyers":
    section("Find public buyers for your products",
            "See which public institutions have bought products like yours, with the records "
            "behind each suggestion. No past bids or wins needed.")
    left, right = st.columns([5, 7], gap="large")
    with left, st.container(key="panel_supplier"):
        how = st.segmented_control(
            "How", ["describe", "registered"], default="describe", key="bhow",
            format_func={"describe": ":material/edit: Describe products",
                         "registered": ":material/badge: Registered firm"}.get,
            label_visibility="collapsed", width="stretch") or "describe"
        if how == "describe":
            label("Try an example")
            st.pills("Examples", list(PRODUCT_EXAMPLES), key="bex_pick",
                     on_change=fill, args=("bprod", "bex_pick", PRODUCT_EXAMPLES),
                     label_visibility="collapsed")
            prod = st.text_area("What products do you supply?", key="bprod",
                                height=96, max_chars=2000,
                                placeholder="e.g. maize flour, beans and cooking oil. "
                                            "English, French or Kinyarwanda.")
            with st.expander("More details (optional)", icon=":material/tune:"):
                bcat = st.text_input("Product category", key="bcat", max_chars=200,
                                     placeholder="e.g. food, ICT equipment, seedlings")
                bdesc = st.text_area("Short description", key="bdesc", height=68,
                                     max_chars=4000,
                                     placeholder="What you make or trade, and for whom")
                bname = st.text_input("Business name", key="bname", max_chars=200)
                c3, c4 = st.columns(2)
                bdist = c3.selectbox("District", DISTRICTS, key="bdist",
                                     format_func=lambda d: d or "Not given")
                bcap = c4.text_input("Capacity", key="bcap", max_chars=200,
                                     placeholder="e.g. 5 tonnes a month")
                st.markdown("<div class='hz-note'>Business name, district and capacity are "
                            "not used for ranking: the records hold no reliable buyer "
                            "locations or contract sizes.</div>", unsafe_allow_html=True)
            sig = ("biz", prod.strip(), bname.strip(), bcat.strip(), bdesc.strip(), bdist,
                   bcap.strip())
            if st.button("Find buyers", type="primary", icon=":material/auto_awesome:",
                         disabled=len(prod.strip()) < 3, key="bgo", width="stretch"):
                body = {"products": prod.strip(), "k": 5}
                body |= {k: v for k, v in (("business_name", bname.strip()),
                                           ("category", bcat.strip()),
                                           ("description", bdesc.strip()),
                                           ("district", bdist), ("capacity", bcap.strip())) if v}
                run("biz_res", sig, "/match/business", body,
                    f"Comparing with {DATA['n_buyers']} public buyers ...")
        else:
            q = st.text_input("Search your business by name", key="sq", icon=":material/search:",
                              placeholder="Type part of a registered company name")
            rows = cached_get("/suppliers", q=q, limit=50)
            sid = None
            if not rows:
                st.info("No registered company matches that name. Try “Describe my business”.",
                        icon=":material/search_off:")
            else:
                labels = {r["supplier_id"]: f"{r['display_name']} — {r['n_wins']} wins from "
                                            f"{r['n_bids']} tenders" for r in rows}
                sid = st.selectbox("Business", list(labels), format_func=labels.get, key="ssel")
            sig = ("reg", sid)
            if st.button("Find buyers", type="primary", icon=":material/auto_awesome:",
                         disabled=sid is None, key="sgo", width="stretch"):
                run("sup_res", sig, "/match/supplier", {"supplier_id": sid, "k": 5},
                    f"Comparing with {DATA['n_buyers']} public buyers ...")

    with right:
        if how == "describe":
            res = fresh("biz_res", sig)
            if res:
                n = len(res["suggestions"])
                results_header(f"{plural(n, 'public buyer')} for “{short(prod, 48)}”",
                               [("ranked by evidence", "good")]
                               + [(f"understood: {w}", "new")
                                  for w in (res.get("translated_words") or [])[:3]])
                export_button([{"rank": b["rank"], "buyer": b["name"],
                                "related_tenders": b.get("related_tenders"),
                                "latest_related": (b.get("last_related") or {}).get("year"),
                                "reason": b["reason"], "next_step": b.get("next_step")}
                               for b in res["suggestions"]], "ihuza_buyers.csv", "exp_biz")
                if n < 5:
                    st.caption(f"Only {plural(n, 'buyer')} with clear evidence; no others shown.")
                buyer_cards(res, "business", res["query_id"], registered=False)
            elif "biz_res" not in ss:
                empty_state("🏛️", "Buyers for your products will appear here",
                            "Name the products you supply, then press Find buyers.")
        else:
            res = fresh("sup_res", sig)
            if res:
                results_header(f"Public buyers for {res['name']}",
                               [(plural(len(res["suggestions"]), "suggestion"), "good")])
                export_button([{"rank": b["rank"], "buyer": b["name"],
                                "past_wins_with_buyer": b.get("past_wins"),
                                "past_bids_with_buyer": b.get("past_bids"),
                                "related_tenders": b.get("related_tenders"),
                                "reason": b["reason"], "next_step": b.get("next_step")}
                               for b in res["suggestions"]], "ihuza_buyers.csv", "exp_sup")
                if res.get("description"):
                    st.markdown(f"<div class='hz-about'><span>🏷️</span><div><b>From the "
                                f"records.</b> {esc(res['description'])}</div></div>",
                                unsafe_allow_html=True)
                buyer_cards(res, "supplier", res["supplier_id"], registered=True)
            elif "sup_res" not in ss:
                empty_state("🏛️", "Buyers for your firm will appear here",
                            "Search your registered business, pick it, and press Find buyers.")

# ---------------------------------------------------------------- 2026 tenders for a business
OPP_STATUS = {"any": "All 2026 tenders", "not_awarded": "Not yet awarded"}

if PAGE == "opportunities":
    section("2026 tenders for your products",
            "Goods tenders published in 2026 whose wording is closest to what you supply. "
            "See who is buying now, and check each tender on Umucyo before bidding.")
    left, right = st.columns([5, 7], gap="large")
    with left, st.container(key="panel_opp"):
        label("Try an example")
        st.pills("Examples", list(PRODUCT_EXAMPLES), key="oex_pick",
                 on_change=fill, args=("oprod", "oex_pick", PRODUCT_EXAMPLES),
                 label_visibility="collapsed")
        oprod = st.text_area("What products do you supply?", key="oprod", height=96,
                             max_chars=2000,
                             placeholder="e.g. maize flour, beans and cooking oil. English, "
                                         "French or Kinyarwanda.")
        ostatus = st.segmented_control("Show", list(OPP_STATUS), default="any", key="ostatus",
                                       format_func=OPP_STATUS.get, width="stretch",
                                       help="Most 2026 tenders in the release already have an "
                                            "award; those still show who buys your products.") \
            or "any"
        ok_ = st.select_slider("Results", [5, 10, 25], value=10, key="ok")
        osig = ("opp", oprod.strip(), ostatus, ok_)
        if st.button("Find 2026 tenders", type="primary", icon=":material/auto_awesome:",
                     disabled=len(oprod.strip()) < 3, key="ogo", width="stretch"):
            run("opp_res", osig, "/match/opportunities",
                {"products": oprod.strip(), "status": ostatus, "k": ok_},
                "Comparing with 2026 tenders ...")

    with right:
        res = fresh("opp_res", osig)
        if res:
            sugg = res["suggestions"]
            n_open = sum(x["status"] != "awarded" for x in sugg)
            results_header(f"{plural(len(sugg), '2026 tender')} for “{short(oprod, 44)}”",
                           [(f"{n_open} not yet awarded", "new" if n_open else ""),
                            (f"of {res['n_considered']:,} considered", "")]
                           + [(f"understood: {w}", "new")
                              for w in (res.get("translated_words") or [])[:3]])
            export_button([{"rank": x["rank"], "title": x["title"], "buyer": x["buyer_name"],
                            "published": x["published"], "deadline": x["deadline"],
                            "status": x["status"], "shared_words": ", ".join(x["shared_words"]),
                            "ocid": x["ocid"]} for x in sugg],
                          "ihuza_2026_tenders.csv", "exp_opp")
            items = []
            for x in sugg:
                stc = "good" if x["status"] == "open" else "" if x["status"] == "awarded" else "new"
                words = "".join(f"<span class='kw'>{esc(w)}</span>" for w in x["shared_words"])
                dates = " · ".join(v for v in (
                    f"published {x['published']}" if x.get("published") else "",
                    f"deadline {x['deadline']}" if x.get("deadline") else "") if v)
                items.append(
                    f"<li class='hz-opp'><div class='hz-opp-r'>{x['rank']}</div>"
                    f"<div class='hz-opp-m'><div class='hz-opp-t'>{esc(x['title'])}</div>"
                    f"<div class='hz-opp-b'>{esc(x['buyer_name'])}</div>"
                    f"<div class='hz-chips'><span class='hz-chip {stc}'>"
                    f"{esc(STATUS_LABEL.get(x['status'], x['status']))}</span>"
                    + (f"<span class='hz-chip'>{esc(dates)}</span>" if dates else "")
                    + "</div>"
                    + (f"<div class='hz-opp-w'>Shared words: {words}</div>" if words else "")
                    + "</div></li>")
            st.markdown("<ul class='hz-opps'>" + "".join(items) + "</ul>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='hz-next'><b>Next step.</b> Search the tender title on "
                        f"<a href='{UMUCYO}' target='_blank'>Umucyo</a> for the documents, "
                        f"the current status and the deadline.</div>", unsafe_allow_html=True)
            st.caption(res["disclaimer"])
        elif "opp_res" not in ss:
            empty_state("📣", "2026 tenders for your products will appear here",
                        "Name the products you supply, then press Find 2026 tenders.")

# ---------------------------------------------------------------- tab 2: find suppliers
if PAGE == "suppliers":
    section("Find suppliers for a need",
            "Describe what is needed, or explore 2026 tenders, and see suppliers with a track "
            "record in similar tenders.")
    body: dict = {}
    tender_title = ""
    left, right = st.columns([5, 7], gap="large")
    with left, st.container(key="panel_tender"):
        src = st.segmented_control(
            "Start from", ["describe", "tender"], default="describe", key="tsrc",
            format_func={"describe": ":material/edit: Describe the need",
                         "tender": ":material/description: 2026 tenders"}.get,
            label_visibility="collapsed", width="stretch") or "describe"
        if src == "tender":
            q = st.text_input("Search 2026 tenders", key="tq", icon=":material/search:",
                              placeholder="Product or buyer: fuel, maize, computers ...")
            rows = cached_get("/tenders/2026", q=q, limit=50)
            if not rows:
                st.info("No 2026 tender matches that search.", icon=":material/search_off:")
            else:
                labels = {r["ocid"]: f"[{STATUS_LABEL.get(r.get('status'), 'status unknown')}] "
                                     f"{r['title'][:90]} — {r['buyer_name'][:45]}" for r in rows}
                ocid = st.selectbox("Tender", list(labels), format_func=labels.get, key="tsel",
                                    help="2026 goods tenders, unseen by the model (built on "
                                         "2018–2025). Status as published in the open-data "
                                         "release; check Umucyo for the current status. For "
                                         "awarded tenders the real winner is shown after "
                                         "matching, so you can check Ihuza.")
                body = {"ocid": ocid}
                tender_title = next((r["title"] for r in rows if r["ocid"] == ocid), "")
        else:
            label("Try an example")
            st.pills("Examples", list(NEED_EXAMPLES), key="tex_pick",
                     on_change=fill, args=("ttext", "tex_pick", NEED_EXAMPLES),
                     label_visibility="collapsed")
            text = st.text_area("What is needed?", height=96, key="ttext", max_chars=20000,
                                placeholder="e.g. Supply of maize flour, beans and cooking oil "
                                            "for school feeding")
            buyers = cached_get("/buyers", limit=300)
            bmap = {"": "Any buyer"} | {b["buyer_id"]: b["buyer_name"] for b in buyers}
            bid = st.selectbox("Buyer (optional)", list(bmap), format_func=bmap.get, key="tbuy",
                               help="With a buyer, firms that already bid for it get a small "
                                    "boost.")
            if text.strip():
                body = {"text": text.strip()} | ({"buyer_id": bid} if bid else {})
        mode = st.segmented_control(
            "Who to suggest", ["standard", "new_suppliers"], default="standard", key="tmode",
            format_func={"standard": "All suppliers",
                         "new_suppliers": "Emerging (0–3 wins)"}.get, width="stretch",
            help="'Emerging' looks only at recently active firms with 0–3 past wins and ranks "
                 "them on relevance: a way to widen the field.") or "standard"
        c2, c3 = st.columns([1, 1], vertical_alignment="bottom")
        wl = c2.toggle("Woman-led only", key="twl", help="Firms tagged woman-led in the records.")
        k = c3.select_slider("Results", [3, 5, 10], value=5, key="tk")
        sig = ("t", tuple(sorted(body.items())), mode, wl, k)
        if st.button("Find suppliers", type="primary", icon=":material/auto_awesome:",
                     disabled=not body, key="tgo", width="stretch"):
            run("tender_res", sig, "/match/tender",
                body | {"mode": mode, "woman_led_only": wl, "k": k},
                f"Comparing with {DATA['n_suppliers']:,} suppliers ...")

    with right:
        res = fresh("tender_res", sig)
        if not res:
            if "tender_res" not in ss:
                empty_state("🔎", "Your shortlist will appear here",
                            "Pick an example, or describe what is needed in a few words, then "
                            "press Find suppliers.")
        else:
            sugg = res["suggestions"]
            what = short(tender_title if body.get("ocid") else body.get("text", ""), 48)
            results_header(f"{plural(len(sugg), 'supplier')}" + (f" for “{what}”" if what else ""),
                           [(f"Buyer: {res['buyer_name'] or 'any'}", ""),
                            ("All suppliers" if res["mode"] == "standard"
                             else "Emerging suppliers", "good")]
                           + ([("woman-led only", "wl")] if wl else [])
                           + [(f"understood: {w}", "new")
                              for w in (res.get("translated_words") or [])[:3]])
            export_button([{"rank": x["rank"], "supplier": x["name"],
                            "woman_led": bool(x.get("woman_led")),
                            "related_tenders": x.get("related_tenders"),
                            "related_wins": x.get("related_wins"),
                            "past_wins": x.get("past_wins"), "past_bids": x.get("past_bids"),
                            "last_active": x.get("last_active"), "reason": x["reason"]}
                           for x in sugg], "ihuza_suppliers.csv", "exp_tender")
            winners = set(res.get("actual_winners") or [])
            if winners:
                hit = [x for x in sugg if x["name"] in winners]
                names = esc(", ".join(sorted(winners)))
                if hit:
                    st.markdown(f"<div class='hz-banner hit'><span class='ic'>🎯</span><div>"
                                f"<b>Check against the real award:</b> {names} won this tender; "
                                f"Ihuza ranked it <b>#{hit[0]['rank']}</b>.</div></div>",
                                unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='hz-banner miss'><span class='ic'>🔍</span><div>"
                                f"<b>Real winner (for checking):</b> {names}, not in this top "
                                f"{len(sugg)}.</div></div>", unsafe_allow_html=True)
            for x in sugg:
                win = x["name"] in winners
                with st.container(key=f"card_{'win' if win else 'n'}_t{x['rank']}"):
                    chips = [("🏆 real winner", "win")] if win else []
                    if x.get("woman_led"):
                        chips.append(("woman-led", "wl"))
                    n, w = x.get("related_tenders") or 0, x.get("related_wins") or 0
                    chips.append((f"won {w} of {plural(n, 'related tender')}", "good") if n else
                                 ("no closely related past tender", ""))
                    chips.append((f"active {x['last_active']}", ""))
                    card_header(x["rank"], x["name"], chips, x["reason"])
                    with st.expander("Evidence and profile", icon=":material/fact_check:"):
                        if x.get("description"):
                            st.markdown(f"**From the records:** {esc(x['description'])}")
                        label("Related past tenders it took part in")
                        evidence_list(x.get("evidence") or [], with_buyer=True)
                        st.caption(f"All tenders: {x['past_wins']} won of {x['past_bids']} taken "
                                   f"part in. Eligibility, prices and capacity are not checked.")
                    feedback_row("tender", res["query_id"], x["supplier_id"], x["rank"])
            st.caption(res["disclaimer"])

# ---------------------------------------------------------------- tab 3: how it works
NAMES = {"Popularity (most past wins)": "Most popular firms",
         "Incumbent (past wins with this buyer, then popularity)": "Buyer's usual winners",
         "Ihuza without history (text + categories only)": "Ihuza, matching only",
         "Previous model v1 (no categories)": "Ihuza v1",
         "Ihuza v2 (text + categories + history)": "Ihuza v2",
         "Ihuza v3 (0.3 x logistic regression + 0.7 x v2)": "Ihuza v3 (v2 + learned)"}
LIVE = V.get("deployed_row") or "Ihuza v2 (text + categories + history)"
V3_LIVE = LIVE.startswith("Ihuza v3")

if PAGE == "model":
    status = [f"<span class='hz-dot {'' if OK else 'warn'}'></span>"
              f"{'Service operational' if OK else 'Service ' + esc(HEALTH['status'])}",
              f"Model {esc(V['model_version'])}", f"Updated {esc(V['built'])}",
              f"Trained on {esc(V['trained_on'])}", esc(api.mode)]
    if LAT.get("median_ms"):
        status.insert(3, f"{LAT['median_ms']:.0f} ms median response")
    st.markdown("<div class='hz-status'>" + "".join(f"<span>{x}</span>" for x in status)
                + "</div>", unsafe_allow_html=True)
    section("How the model works", "Every step uses public records and can be checked.")
    steps = [("Learn from records", f"Rwanda's public procurement records (Umucyo, "
              f"{DATA['years']}, goods): who bought what, who bid, who won."),
             ("Build profiles", "Each tender becomes a word profile (description, plan line, "
              "lots, items) plus its standard product categories (UNSPSC)."),
             ("Rank", "Suppliers: word and category match with the tenders they bid on and "
              "won, plus small bonuses for experience and recent activity"
              + ("; a learned model (logistic regression, trained on past winners) adjusts the "
                 "order" if V3_LIVE else "") + ". Buyers: match with what they bought before."),
             ("Check relevance", "A supplier is shown only if its past tenders share the "
              "request's words and product categories."),
             ("Show the evidence", "Each suggestion lists the real past tenders behind it. "
              "Nothing is invented; scores are never shown as chances of winning."),
             ("Listen", "Users mark suggestions helpful or not; this guides the next version.")]
    st.markdown("<div class='hz-steps'>" + "".join(
        f"<div class='hz-step'><span class='n'>{i}</span><h4>{esc(t)}</h4><p>{esc(d)}</p></div>"
        for i, (t, d) in enumerate(steps, 1)) + "</div>", unsafe_allow_html=True)

    section("Does it work?",
            "Built on 2018–2024, then tested once on 2025 goods tenders it had never seen.")
    full = APPV.get("full") or {}
    kpis([(pct(T25["Hit@5"]), "Real winner in the top 5",
           f"2025 test, {T25.get('n_tenders', 0):,} tenders"
           + (", as ranked in the app" if V3_LIVE else ", all candidates"), ""),
          (pct(full.get("Hit@5")), "Same, as filtered in the app",
           "only relevant suppliers shown", "lake"),
          (pct(full.get("off_category@5")), "Suggestions from the wrong trade",
           "app view, lower is better", "clay"),
          (pct(S2B.get("Hit@5")), "Firms with a real 2025 buyer in their top 5",
           f"{S2B.get('n_suppliers', 0):,} registered suppliers", "sun")])
    if B2B:
        st.caption(f"Describe-my-business (no history used): the buyer of a 2025 tender was in "
                   f"the top 5 for {pct(B2B.get('Hit@5'))} of {B2B.get('n', 0):,} short "
                   f"descriptions (buyer-popularity baseline {pct(B2B.get('baseline_Hit@5'))}).")

    res_all, res_short = V.get("test_results") or {}, V.get("test_results_short") or {}
    if res_all:
        c1, c2 = st.columns([1.3, 1])
        metric = c1.segmented_control(
            "Measure", ["Hit@5", "off_category@5"], default="Hit@5", key="rmetric",
            format_func={"Hit@5": "Finds the real winner",
                         "off_category@5": "Wrong-trade suggestions"}.get) or "Hit@5"
        request = c2.segmented_control(
            "Request", ["full", "short"], default="full", key="rreq",
            format_func={"full": "Full tender text", "short": "Short request"}.get) or "full"
        src_res = res_all if request == "full" or not res_short else res_short
        df = pd.DataFrame([{"Method": NAMES.get(n, n) + (" (live)" if n == LIVE else ""),
                            "value": x.get(metric, 0), "Ihuza": n == LIVE,
                            "MRR": x["MRR"], "Hit@10": x["Hit@10"]}
                           for n, x in src_res.items()])
        title = ("2025 tenders with the real winner in the top 5 "
                 + ("(v3 ranked as in the app)" if V3_LIVE
                    else "(all candidates, unfiltered)")
                 if metric == "Hit@5" else
                 "Top-5 suggestions with no past tenders in the tender's product family")
        base = alt.Chart(df).encode(
            y=alt.Y("Method:N", sort=list(df.Method), title=None,
                    axis=alt.Axis(labelFontSize=13, labelLimit=220)),
            x=alt.X("value:Q", title=None, axis=alt.Axis(format="%", grid=True, tickCount=5)))
        bars = base.mark_bar(cornerRadiusEnd=4, height=24).encode(
            color=alt.condition("datum.Ihuza", alt.value("#0E7C5A"), alt.value("#C9D3CC")),
            tooltip=[alt.Tooltip("Method:N"),
                     alt.Tooltip("value:Q", format=".1%",
                                 title="Hit@5" if metric == "Hit@5" else "Wrong trade"),
                     alt.Tooltip("Hit@10:Q", format=".1%"), alt.Tooltip("MRR:Q", format=".3f")])
        text = base.mark_text(align="left", dx=6, fontSize=13, fontWeight=600,
                              color="#102A26").encode(text=alt.Text("value:Q", format=".1%"))
        st.altair_chart((bars + text).properties(height=240, title=title)
                        .configure_view(strokeWidth=0)
                        .configure_title(fontSize=14, anchor="start", color="#3F5852")
                        .configure_axis(domain=False, gridColor="#E6ECE7", labelColor="#3F5852"),
                        width="stretch")
        with st.expander("Table view", icon=":material/table:"):
            st.dataframe(df.drop(columns="Ihuza").rename(columns={"value": metric}),
                         hide_index=True, width="stretch",
                         column_config={metric: st.column_config.NumberColumn(format="percent"),
                                        "Hit@10": st.column_config.NumberColumn(format="percent")})
    with st.expander("Limits to keep in mind", icon=":material/warning:"):
        st.markdown(f"""
- A rank is an ordering, not a chance of winning. Eligibility, prices, stock and capacity are not checked.
- A winner with no past record cannot be suggested as a supplier ({pct(V.get('cold_start_share_2025'))} of 2025 tenders); *Describe my business* helps such firms find buyers instead.
- History favours established firms; the *Emerging suppliers* view widens the field.
- Business name, district and capacity are not used for ranking.
- Only words in English, French and a short Kinyarwanda list are understood.
- Status of 2026 tenders is as published in the open-data release; check Umucyo for the current status.
- The AI only suggests; a person decides.
""")

# ---------------------------------------------------------------- tab 4: feedback
if PAGE == "feedback":
    section("Feedback", "Every helpful / not helpful click is stored with the model version. "
            "Comments are visible to administrators only.")
    fb = api.get("/feedback/summary")
    share = f"{pct(fb['helpful'] / fb['total'], 0)} of all" if fb["total"] else ""
    kpis([(f"{fb['total']}", "Feedback items", "", ""),
          (f"{fb['helpful']}", "Marked helpful", share, "lake"),
          (f"{fb['not_helpful']}", "Marked not helpful", "", "clay")])
    if not fb["total"]:
        empty_state("💬", "No feedback yet",
                    "Run a search and click Helpful or Not helpful on a suggestion.")
    with st.expander("Administrator", icon=":material/admin_panel_settings:"):
        token = st.text_input("Admin token", type="password", key="admin_tok",
                              help="Set IHUZA_ADMIN_TOKEN on the server (environment variable "
                                   "or Streamlit secret). Without it, admin data stays closed.")
        if token:
            h = {"X-Admin-Token": token}
            try:
                full_fb = api.get("/feedback/summary", headers=h)
                mon = api.get("/monitoring", headers=h)
                if full_fb["recent_comments"]:
                    st.dataframe(pd.DataFrame(full_fb["recent_comments"]), hide_index=True,
                                 width="stretch")
                rows = pd.DataFrame(api.get("/feedback/export", headers=h))
                if len(rows):
                    st.download_button("Download all feedback (CSV)", rows.to_csv(index=False),
                                       "ihuza_feedback.csv", "text/csv",
                                       icon=":material/download:")
                    st.caption("Save it after each test session: a free host resets the "
                               "feedback file on restart.")
                if mon["requests"]:
                    st.dataframe(pd.DataFrame(mon["requests"]).rename(columns={
                        "endpoint": "Endpoint", "n": "Requests", "avg_ms": "Avg ms",
                        "max_ms": "Max ms", "errors": "Errors"}), hide_index=True,
                        width="stretch")
            except ApiError as e:
                st.warning("Not authorised." if e.status == 403 else str(e.detail))

# ---------------------------------------------------------------- footer (every page)
st.markdown(f"<div class='hz-foot'>{esc(SOURCE)} Non-commercial use. <i>Ihuza</i> means "
            "“to connect” in Kinyarwanda.</div>", unsafe_allow_html=True)
