"""Ihuza_ai dashboard.

    streamlit run app/streamlit_app.py
        (uses the built-in API; or set IHUZA_API_URL=http://127.0.0.1:8000 to call a running
         `uvicorn api.main:app`)

Look and feel: .streamlit/config.toml (theme, fonts) and app/style.css (cards, hero, motion).
Suggestions only: a procurement officer decides.
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import ApiError, IhuzaClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
SOURCE = ("Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, "
          "CC BY-NC-SA 4.0.")

st.set_page_config(page_title="Ihuza_ai: connect SMEs and buyers", page_icon="🤝",
                   layout="wide", initial_sidebar_state="expanded")
st.html(f"<style>{(APP / 'style.css').read_text(encoding='utf-8')}</style>")


@st.cache_resource(show_spinner="Loading the Ihuza model ...")
def get_client() -> IhuzaClient:
    return IhuzaClient()


@st.cache_data(ttl=600, show_spinner=False)
def cached_get(path: str, **params):
    return get_client().get(path, **params)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    p = ROOT / "artifacts" / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


api = get_client()
ss = st.session_state
META = load_metadata()

# quick examples that fill the request box with one click
EXAMPLES = {
    ":material/computer: Laptops & printers": "Supply of laptops, desktop computers and printers",
    ":material/grass: Maize flour & beans": "Supply of maize flour, beans and cooking oil for school feeding",
    ":material/local_gas_station: Fuel": "Supply of fuel (diesel and petrol) for vehicles",
    ":material/medication: Medicines": "Supply of medicines: paracetamol, amoxicillin and medical consumables",
    ":material/edit_note: Office supplies": "Supply of office stationery: paper, pens, files and toner",
    ":material/science: Lab equipment": "Supply of laboratory equipment and reagents for PCR and ELISA",
}


# ---------------------------------------------------------------- small helpers
def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else ('es' if word.endswith(('ch', 'sh', 's')) else 's')}"


def highlight_reason(reason: str) -> str:
    """Escape the reason and highlight the quoted words it says matched."""
    parts = re.split(r"'([^']{1,60})'", reason or "")
    return "".join(f"<span class='kw'>{esc(p)}</span>" if i % 2 else esc(p)
                   for i, p in enumerate(parts))


def section(title: str, sub: str = ""):
    st.markdown(f"<div class='hz-section'><h2>{esc(title)}</h2>"
                + (f"<p>{esc(sub)}</p>" if sub else "") + "</div>", unsafe_allow_html=True)


def label(text: str):
    st.markdown(f"<div class='hz-label'>{esc(text)}</div>", unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str, str]]):
    """items: (value, label, note, accent) with accent in '', lake, sun, clay."""
    cells = "".join(f"<div class='hz-kpi {a}'><b>{esc(v)}</b><span>{esc(l)}</span>"
                    + (f"<small>{esc(n)}</small>" if n else "") + "</div>"
                    for v, l, n, a in items)
    st.markdown(f"<div class='hz-kpis'>{cells}</div>", unsafe_allow_html=True)


def empty_state(icon: str, title: str, text: str):
    st.markdown(f"<div class='hz-empty'><div class='big'>{icon}</div><h3>{esc(title)}</h3>"
                f"<div>{esc(text)}</div></div>", unsafe_allow_html=True)


def card_header(rank: int, name: str, chips: list[tuple[str, str]], strength: float | None,
                reason: str, about: str | None):
    chip_html = "".join(f"<span class='hz-chip {c}'>{esc(t)}</span>" for t, c in chips)
    meter = ""
    if strength is not None:
        pct = max(4, min(100, round(100 * strength)))
        meter = (f"<div class='hz-meter'><small>MATCH STRENGTH · {pct}%</small>"
                 f"<div class='hz-bar'><i style='width:{pct}%'></i></div></div>")
    about_html = (f"<div class='hz-about'><span>🏷️</span><div><b>About this company.</b> "
                  f"{esc(about)}</div></div>" if about else "")
    st.markdown(
        f"<div class='hz-card-top'><div class='hz-rank {'r1' if rank == 1 else ''}'>{rank}</div>"
        f"<div class='hz-card-main'><div class='hz-name'>{esc(name)}</div>"
        f"<div class='hz-chips'>{chip_html}</div></div>{meter}</div>"
        f"<div class='hz-reason'>{highlight_reason(reason)}</div>{about_html}",
        unsafe_allow_html=True)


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
    c1, c2, c3 = st.columns([1.2, 1.4, 4], vertical_alignment="center")
    c1.button("Helpful", icon=":material/thumb_up:", use_container_width=True,
              key=f"up_{kind}_{query_id}_{rank}", on_click=send_feedback,
              args=(kind, query_id, suggested_id, rank, 1))
    c2.button("Not helpful", icon=":material/thumb_down:", use_container_width=True,
              key=f"dn_{kind}_{query_id}_{rank}", on_click=send_feedback,
              args=(kind, query_id, suggested_id, rank, -1))
    c3.text_input("Comment", max_chars=280, key=f"cm_{kind}_{query_id}_{rank}",
                  label_visibility="collapsed",
                  placeholder="Optional comment (no names or phone numbers)")


def show_error(e: ApiError):
    if e.status == 422 and isinstance(e.detail, list):
        st.warning("Please check the input: " + "; ".join(d.get("msg", "") for d in e.detail),
                   icon=":material/edit:")
    else:
        st.warning(str(e.detail), icon=":material/lightbulb:")


def use_example():
    pick = ss.get("ex_pick")
    if pick:
        ss["ttext"] = EXAMPLES[pick]
        ss["ex_pick"] = None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        "<div class='hz-brand'><svg width='38' height='38' viewBox='0 0 38 38' aria-hidden='true'>"
        "<rect width='38' height='38' rx='11' fill='#F5C04A'/>"
        "<circle cx='12' cy='19' r='5' fill='#0F2B26'/><circle cx='26' cy='19' r='5' "
        "fill='none' stroke='#0F2B26' stroke-width='3'/>"
        "<path d='M16 19h6' stroke='#0F2B26' stroke-width='3' stroke-linecap='round'/></svg>"
        "<b>Ihuza<span>_ai</span></b></div>"
        "<div class='hz-side-note'><i>Ihuza</i> means “to connect” in Kinyarwanda. It matches "
        "Rwandan suppliers (SMEs) with public buyers, using who bought what and who bid or won "
        "in public tenders.</div>", unsafe_allow_html=True)
    try:
        h, v = api.get("/health"), cached_get("/version")
        ok = h["status"] == "ok"
        st.markdown(
            f"<div style='margin-top:14px'><span class='hz-pill'><span class='hz-dot "
            f"{'' if ok else 'warn'}'></span>Service {esc(h['status'])}</span>"
            f"<span class='hz-pill'>Model {esc(v['model_version'])}</span></div>",
            unsafe_allow_html=True)
    except Exception as e:  # noqa: BLE001
        st.error(f"API not reachable: {e}")
        st.stop()
    st.markdown("<div class='hz-decide'><b>Suggestions only.</b> Ihuza ranks and explains; "
                "a procurement officer decides.</div>", unsafe_allow_html=True)
    with st.expander("Connection details", icon=":material/settings:"):
        st.caption(f"Connected to: {api.mode}")
        st.caption(f"Trained on: {v.get('trained_on', '')}")
    st.caption(SOURCE + " Non-commercial use.")

# ---------------------------------------------------------------- hero
test = v["test_2025"]
st.markdown(
    f"""<div class='hz-hero'>
  <span class='eyebrow'>✦ AI for public procurement · Rwanda</span>
  <h1>Find the <em>right supplier</em>.<br/>Reach the <em>right buyer</em>.</h1>
  <p class='lead'>Describe what a public body needs, or pick a firm, and Ihuza shortlists the best
  matches from eight years of open procurement records, each with a reason you can check.</p>
  <div class='hz-stats'>
    <div class='hz-stat'><b>{META.get('n_suppliers', 4909):,}</b><span>suppliers learned</span></div>
    <div class='hz-stat'><b>{META.get('n_buyers', 231):,}</b><span>public buyers</span></div>
    <div class='hz-stat'><b>{test['Hit@5']:.0%}</b><span>real winner in top 5 (2025)</span></div>
    <div class='hz-stat'><b>~0.3 s</b><span>per search</span></div>
  </div>
</div>""", unsafe_allow_html=True)

tab_t, tab_s, tab_r, tab_f = st.tabs([":material/search: Find suppliers",
                                      ":material/storefront: Find buyers",
                                      ":material/insights: Results & how it works",
                                      ":material/forum: Feedback"])

# ---------------------------------------------------------------- tab 1: tender -> suppliers
with tab_t:
    section("Who could supply this?",
            "Start from a real 2026 tender, or simply describe what is needed.")
    body: dict = {}
    with st.container(key="panel_tender"):
        src = st.segmented_control(
            "Start from", ["describe", "tender"], default="describe", key="tsrc",
            format_func={"describe": ":material/edit: Describe the need",
                         "tender": ":material/description: Pick a 2026 tender"}.get,
            label_visibility="collapsed") or "describe"
        if src == "tender":
            q = st.text_input("Search open tenders", key="tq",
                              placeholder="Search by product or buyer: fuel, maize, computers, "
                                          "a district ...", icon=":material/search:")
            rows = cached_get("/tenders/open", q=q, limit=50)
            if not rows:
                st.info("No open tender matches that search.", icon=":material/search_off:")
            else:
                labels = {r["ocid"]: ("✓ awarded · " if r.get("awarded") else "")
                          + f"{r['title'][:90]} — {r['buyer_name'][:45]}" for r in rows}
                ocid = st.selectbox("Tender", list(labels), format_func=labels.get, key="tsel",
                                    help="The model was built on 2018–2025, so it has never seen "
                                         "these tenders. '✓ awarded' tenders show the real "
                                         "winner after matching, so you can check Ihuza.")
                body = {"ocid": ocid}
        else:
            label("Try an example")
            st.pills("Examples", list(EXAMPLES), key="ex_pick", on_change=use_example,
                     label_visibility="collapsed")
            text = st.text_area("What does the buyer need?", height=100, key="ttext",
                                placeholder="e.g. Supply of maize flour, beans and cooking oil "
                                            "for school feeding")
            buyers = cached_get("/buyers", limit=300)
            bmap = {"": "Any buyer"} | {b["buyer_id"]: b["buyer_name"] for b in buyers}
            bid = st.selectbox("Buyer (optional)", list(bmap), format_func=bmap.get, key="tbuy",
                               help="If you pick a buyer, firms that already bid for it get a "
                                    "small boost.")
            if text.strip():
                body = {"text": text.strip()} | ({"buyer_id": bid} if bid else {})

        c1, c2, c3 = st.columns([2.2, 1.2, 1.4], vertical_alignment="bottom")
        mode = c1.segmented_control(
            "Who to suggest", ["standard", "new_suppliers"], default="standard", key="tmode",
            format_func={"standard": "All suppliers",
                         "new_suppliers": "New suppliers (0–3 wins)"}.get,
            help="'New suppliers' ranks only on what is asked, among recently active firms "
                 "with few past wins: a way to widen the field.") or "standard"
        wl = c2.toggle("Woman-led only", key="twl")
        k = c3.slider("How many", 3, 10, 5, key="tk")
        go = st.button("Find suppliers", type="primary", icon=":material/auto_awesome:",
                       disabled=not body, key="tgo")

    if go:
        with st.spinner("Comparing with 4,909 suppliers ..."):
            try:
                ss["tender_res"] = api.post("/match/tender", body | {
                    "mode": mode, "woman_led_only": wl, "k": k})
            except ApiError as e:
                ss.pop("tender_res", None)
                show_error(e)

    res = ss.get("tender_res")
    if not res:
        empty_state("🔎", "Your shortlist will appear here",
                    "Pick an example above, or type what is needed in a few words, then press "
                    "Find suppliers.")
    else:
        sugg = res["suggestions"]
        st.markdown(
            "<div class='hz-context'>"
            f"<span class='hz-chip'>Buyer: {esc(res['buyer_name'] or 'any')}</span>"
            f"<span class='hz-chip'>"
            f"{'All suppliers' if res['mode'] == 'standard' else 'New suppliers only'}</span>"
            f"<span class='hz-chip good'>{plural(len(sugg), 'match')}</span></div>",
            unsafe_allow_html=True)
        winners = set(res.get("actual_winners") or [])
        if winners:
            hit = [s for s in sugg if s["name"] in winners]
            names = esc(", ".join(sorted(winners)))
            if hit:
                st.markdown(f"<div class='hz-banner hit'><span class='ic'>🎯</span><div>"
                            f"<b>Ihuza found the real winner.</b> {names} won this tender; "
                            f"Ihuza ranked it <b>#{hit[0]['rank']}</b>.</div></div>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='hz-banner miss'><span class='ic'>🔍</span><div>"
                            f"<b>Real winner (for checking):</b> {names}, not in this top "
                            f"{len(sugg)}.</div></div>", unsafe_allow_html=True)
        top = max((s["score"] for s in sugg), default=0) or 1
        for s in sugg:
            win = s["name"] in winners
            with st.container(key=f"card_{'win' if win else 'n'}_t{s['rank']}"):
                chips = []
                if win:
                    chips.append(("🏆 real winner", "win"))
                if s.get("woman_led"):
                    chips.append(("woman-led", "wl"))
                chips += [(plural(s["past_wins"], "past win"), ""),
                          (f"active {s['last_active']}", "")]
                card_header(s["rank"], s["name"], chips, s["score"] / top, s["reason"],
                            s.get("description"))
                feedback_row("tender", res["query_id"], s["supplier_id"], s["rank"])
        st.caption(res["disclaimer"])

# ---------------------------------------------------------------- tab 2: supplier -> buyers
with tab_s:
    section("Which public bodies buy what this firm sells?",
            "Pick a supplier to see the buyers that fit it best, including new ones.")
    with st.container(key="panel_supplier"):
        q = st.text_input("Search a supplier by name", key="sq", icon=":material/search:",
                          placeholder="Type part of a company name")
        rows = cached_get("/suppliers", q=q, limit=50)
        sid = None
        if not rows:
            st.info("No supplier matches that name.", icon=":material/search_off:")
        else:
            labels = {r["supplier_id"]: f"{r['display_name']} — {r['n_wins']} wins, "
                                        f"{r['n_bids']} bids" for r in rows}
            sid = st.selectbox("Supplier", list(labels), format_func=labels.get, key="ssel")
        go_s = st.button("Find buyers", type="primary", icon=":material/auto_awesome:",
                         disabled=sid is None, key="sgo")
    if go_s and sid:
        with st.spinner("Comparing with 231 public buyers ..."):
            try:
                ss["sup_res"] = api.post("/match/supplier", {"supplier_id": sid, "k": 5})
            except ApiError as e:
                ss.pop("sup_res", None)
                show_error(e)
    res = ss.get("sup_res")
    if not res:
        empty_state("🏛️", "Buyers for your firm will appear here",
                    "Search a supplier, pick it, and press Find buyers.")
    else:
        st.markdown(f"<div class='hz-section' style='margin-top:18px'><h2 style='font-size:21px'>"
                    f"Best buyers for {esc(res['name'])}</h2></div>", unsafe_allow_html=True)
        if res.get("description"):
            st.markdown(f"<div class='hz-about'><span>🏷️</span><div><b>About this company.</b> "
                        f"{esc(res['description'])}</div></div>", unsafe_allow_html=True)
        sugg = res["suggestions"]
        top = max((b["score"] for b in sugg), default=0) or 1
        for b in sugg:
            pw, pb = b["past_wins"], b["past_bids"]
            new = not pw and not pb
            with st.container(key=f"card_n_s{b['rank']}"):
                chips = ([("✨ new buyer for this firm", "new")] if new else
                         [(f"{plural(pw, 'past win')} with this buyer", "good")] if pw else
                         [(f"bid {plural(pb, 'time')}, no win yet", "")])
                card_header(b["rank"], b["name"], chips, b["score"] / top, b["reason"], None)
                feedback_row("supplier", res["supplier_id"], b["buyer_id"], b["rank"])
        st.caption(res["disclaimer"])

# ---------------------------------------------------------------- tab 3: results
NAMES = {"Popularity (most past wins)": "Most popular firms",
         "Incumbent (past wins with this buyer, then popularity)": "Buyer's usual winners",
         "Ihuza without history (text + categories only)": "Ihuza, matching only",
         "Previous model v1 (no categories)": "Ihuza v1",
         "Ihuza v2 (text + categories + history)": "Ihuza v2 (live)"}

with tab_r:
    section("Does it work?",
            "Built on 2018–2024, then tested on 1,584 goods tenders of 2025 it had never seen.")
    app_view = META.get("relevance_filter", {}).get("app_view_2025", {})
    kpis([(f"{test['Hit@5']:.0%}", "Real winner in the top 5",
           "out of about 4,400 possible suppliers", ""),
          (f"{test['Hit@10']:.0%}", "Real winner in the top 10", "", "lake"),
          (f"{app_view.get('full', {}).get('off_category@5', 0):.1%}",
           "Suggestions from the wrong trade", "lower is better", "clay"),
          (f"{META.get('test', {}).get('supplier_to_buyer', {}).get('Hit@5', 0):.0%}",
           "Firms whose real buyer is in their top 5", "supplier → buyers view", "sun")])

    res_all = META.get("test", {}).get("results", {})
    res_short = META.get("test", {}).get("results_short_request", {})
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
        df = pd.DataFrame([{"Method": NAMES.get(n, n), "value": x["all"].get(metric, 0),
                            "Ihuza": n.startswith("Ihuza v2"),
                            "MRR": x["all"]["MRR"], "Hit@10": x["all"]["Hit@10"]}
                           for n, x in src_res.items()])
        title = ("Share of 2025 tenders with the real winner in the top 5"
                 if metric == "Hit@5" else
                 "Share of top-5 suggestions with no past sales in the tender's product family")
        base = alt.Chart(df).encode(
            y=alt.Y("Method:N", sort=list(df.Method), title=None,
                    axis=alt.Axis(labelFontSize=13, labelLimit=220)),
            x=alt.X("value:Q", title=None, axis=alt.Axis(format="%", grid=True, tickCount=5)))
        bars = base.mark_bar(cornerRadiusEnd=6, height=26).encode(
            color=alt.condition("datum.Ihuza", alt.value("#0E7C5A"), alt.value("#C9D3CC")),
            tooltip=[alt.Tooltip("Method:N"),
                     alt.Tooltip("value:Q", format=".1%",
                                 title="Hit@5" if metric == "Hit@5" else "Wrong trade"),
                     alt.Tooltip("Hit@10:Q", format=".1%"), alt.Tooltip("MRR:Q", format=".3f")])
        text = base.mark_text(align="left", dx=6, fontSize=13, fontWeight=600,
                              color="#102A26").encode(text=alt.Text("value:Q", format=".1%"))
        st.altair_chart((bars + text).properties(height=250, title=title)
                        .configure_view(strokeWidth=0)
                        .configure_title(fontSize=14, anchor="start", color="#3F5852")
                        .configure_axis(domain=False, gridColor="#E6ECE7", labelColor="#3F5852"),
                        use_container_width=True)
        st.caption("Hover a bar for details. Picking 5 suppliers at random would find the winner "
                   "about 0.1% of the time.")

    section("How it works", "Six simple steps, every one of them explainable.")
    steps = [("Learn from records", "Rwanda's public procurement records (Umucyo, 2018–2025, "
              "goods): who bought what, who bid, who won."),
             ("Build profiles", "Each tender becomes a word profile of its description, plan "
              "line, lots and items, plus its standard product categories (UNSPSC)."),
             ("Score every firm", "Word and category match with what a firm bid on and won, "
              "plus small bonuses for experience and recent activity. Tuned on 2024."),
             ("Check relevance", "A firm is shown only if it matches the words and has sold "
              "in the same product categories, so no pharmacy for computers."),
             ("Explain", "Each suggestion gets a reason and a company profile built only from "
              "facts in the data. Nothing is invented."),
             ("Listen", "Officers mark suggestions helpful or not; this guides the next "
              "version.")]
    st.markdown("<div class='hz-steps'>" + "".join(
        f"<div class='hz-step'><span class='n'>{i}</span><h4>{esc(t)}</h4><p>{esc(d)}</p></div>"
        for i, (t, d) in enumerate(steps, 1)) + "</div>", unsafe_allow_html=True)
    with st.expander("Limits to keep in mind", icon=":material/info:"):
        st.markdown("""
- New firms with no procurement history cannot be found (12% of 2025 tenders).
- History favours established firms; the **New suppliers** view counters this.
- Amounts in the data are unreliable and are not used. Prices and quality are not judged.
- The AI only suggests; a person decides.
""")
    st.markdown(f"<div class='hz-foot'>{esc(SOURCE)}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 4: feedback & monitoring
with tab_f:
    section("What users say", "Every helpful / not helpful click is stored with the model "
            "version.")
    fb = api.get("/feedback/summary")
    share = f"{fb['helpful'] / fb['total']:.0%}" if fb["total"] else "–"
    kpis([(f"{fb['total']}", "Feedback items", "", ""),
          (f"{fb['helpful']}", "Marked helpful", f"{share} of all", "lake"),
          (f"{fb['not_helpful']}", "Marked not helpful", "", "clay")])
    if fb["recent_comments"]:
        st.dataframe(pd.DataFrame(fb["recent_comments"]), hide_index=True,
                     use_container_width=True)
    if fb["total"]:
        rows = pd.DataFrame(api.get("/feedback/export"))
        st.download_button("Download all feedback (CSV)", rows.to_csv(index=False),
                           "ihuza_feedback.csv", "text/csv", icon=":material/download:")
        st.caption("Save it after each test session: a free host resets this list on restart.")
    else:
        empty_state("💬", "No feedback yet",
                    "Run a search and click Helpful or Not helpful on a suggestion.")
    section("Service health", "Requests, speed and errors per endpoint.")
    mon = api.get("/monitoring")
    if mon["requests"]:
        st.dataframe(pd.DataFrame(mon["requests"]).rename(columns={
            "endpoint": "Endpoint", "n": "Requests", "avg_ms": "Avg ms", "max_ms": "Max ms",
            "errors": "Errors"}), hide_index=True, use_container_width=True)
    st.caption(f"Model version {mon['model_version']}.")
