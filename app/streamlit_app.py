"""Ihuza_ai dashboard.

    streamlit run app/streamlit_app.py
        (uses the built-in API; or set IHUZA_API_URL=http://127.0.0.1:8000 to call a running
         `uvicorn api.main:app`)

Suggestions only: a procurement officer decides.
Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import ApiError, IhuzaClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, "
          "CC BY-NC-SA 4.0.")

st.set_page_config(page_title="Ihuza_ai: connect SMEs and buyers", page_icon="🤝", layout="wide")


@st.cache_resource(show_spinner="Loading the Ihuza model ...")
def get_client() -> IhuzaClient:
    return IhuzaClient()


@st.cache_data(ttl=600, show_spinner=False)
def cached_get(path: str, **params):
    return get_client().get(path, **params)


api = get_client()
ss = st.session_state


# ---------------------------------------------------------------- helpers
def send_feedback(kind: str, query_id: str, suggested_id: str, rank: int, vote: int):
    comment = ss.get(f"cm_{kind}_{query_id}_{rank}", "")
    try:
        api.post("/feedback", {"kind": kind, "query_id": query_id, "suggested_id": suggested_id,
                               "rank": rank, "vote": vote, "comment": comment or None})
        ss.setdefault("voted", {})[(kind, query_id, rank)] = vote
        st.toast("Thank you, feedback saved." if vote == 1 else "Noted, thank you.",
                 icon="👍" if vote == 1 else "👎")
    except ApiError as e:
        st.toast(f"Could not save feedback: {e.detail}", icon="⚠️")


def feedback_row(kind: str, query_id: str, suggested_id: str, rank: int):
    voted = ss.get("voted", {}).get((kind, query_id, rank))
    if voted:
        st.caption("👍 Marked helpful" if voted == 1 else "👎 Marked not helpful")
        return
    c1, c2, c3 = st.columns([1.4, 1.8, 4])
    c1.button("👍 Helpful", use_container_width=True, key=f"up_{kind}_{query_id}_{rank}", on_click=send_feedback,
              args=(kind, query_id, suggested_id, rank, 1))
    c2.button("👎 Not helpful", use_container_width=True, key=f"dn_{kind}_{query_id}_{rank}", on_click=send_feedback,
              args=(kind, query_id, suggested_id, rank, -1))
    c3.text_input("Comment (optional, no names or phone numbers)", max_chars=280,
                  key=f"cm_{kind}_{query_id}_{rank}", label_visibility="collapsed",
                  placeholder="Optional comment (no names or phone numbers)")


def show_error(e: ApiError):
    if e.status == 422 and isinstance(e.detail, list):
        st.warning("Please check the input: " + "; ".join(d.get("msg", "") for d in e.detail))
    else:
        st.warning(str(e.detail))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🤝 Ihuza_ai")
    st.caption("*Ihuza* = \"to connect\" in Kinyarwanda")
    st.write("Matches Rwandan suppliers (SMEs) with public buyers, using who bought what and "
             "who bid or won in public tenders.")
    try:
        h, v = api.get("/health"), cached_get("/version")
        ok = h["status"] == "ok"
        st.markdown(f"{'🟢' if ok else '🟠'} Service **{h['status']}** · model `{v['model_version']}`")
        st.caption(f"Connected to: {api.mode}")
    except Exception as e:  # noqa: BLE001
        st.error(f"API not reachable: {e}")
        st.stop()
    st.info("**Suggestions only.** A procurement officer decides.", icon="⚖️")
    st.caption(SOURCE + " Non-commercial use.")

st.title("Ihuza_ai: connecting Rwandan suppliers and public buyers")
tab_t, tab_s, tab_r, tab_f = st.tabs(["🔎 Tender → suppliers", "🏭 Supplier → buyers",
                                      "📊 Results & how it works", "💬 Feedback & monitoring"])

# ---------------------------------------------------------------- tab 1: tender -> suppliers
with tab_t:
    st.subheader("Who could supply this tender?")
    src = st.radio("Start from", ["An open 2026 tender", "Describe what is needed"],
                   horizontal=True, label_visibility="collapsed")
    body: dict = {}
    if src == "An open 2026 tender":
        st.caption("Goods tenders from 2026. The model was built on 2018–2025, so it has never "
                   "seen these; where a winner is already known, it is shown for checking.")
        q = st.text_input("Search open tenders", placeholder="e.g. fuel, stationery, maize, "
                          "computers, a district ...", key="tq")
        rows = cached_get("/tenders/open", q=q, limit=50)
        if not rows:
            st.info("No open tender matches that search.")
        else:
            labels = {r["ocid"]: ("✅ " if r.get("awarded") else "") +
                      f"{r['title'][:90]} — {r['buyer_name'][:45]}" for r in rows}
            st.caption("✅ = already awarded: the real winner is shown after matching.")
            ocid = st.selectbox("Tender", list(labels), format_func=labels.get, key="tsel")
            body = {"ocid": ocid}
    else:
        text = st.text_area("What does the buyer need?", height=110, key="ttext",
                            placeholder="e.g. Supply of maize flour, beans and cooking oil "
                                        "for school feeding")
        buyers = cached_get("/buyers", limit=300)
        bmap = {"": "(any buyer)"} | {b["buyer_id"]: b["buyer_name"] for b in buyers}
        bid = st.selectbox("Buyer (optional: uses past history with this buyer)", list(bmap),
                           format_func=bmap.get, key="tbuy")
        if text.strip():
            body = {"text": text.strip()} | ({"buyer_id": bid} if bid else {})

    c1, c2, c3 = st.columns([2, 1, 1])
    mode = c1.radio("Who to suggest", ["standard", "new_suppliers"], horizontal=True,
                    format_func={"standard": "All suppliers",
                                 "new_suppliers": "New suppliers (0–3 past wins)"}.get,
                    help="'New suppliers' ranks on what the tender asks for only, among "
                         "recently active firms with few past wins: a way to widen the field.")
    wl = c2.toggle("Woman-led only")
    k = c3.slider("How many", 3, 10, 5)

    if st.button("Find suppliers", type="primary", disabled=not body):
        try:
            ss["tender_res"] = api.post("/match/tender", body | {"mode": mode,
                                                               "woman_led_only": wl, "k": k})
        except ApiError as e:
            ss.pop("tender_res", None)
            show_error(e)

    res = ss.get("tender_res")
    if res:
        st.markdown(f"**Buyer:** {res['buyer_name'] or 'not specified'} · "
                    f"**Mode:** {'all suppliers' if res['mode'] == 'standard' else 'new suppliers'}")
        winners = set(res.get("actual_winners") or [])
        if winners:
            hit = [s for s in res["suggestions"] if s["name"] in winners]
            msg = ", ".join(sorted(winners))
            if hit:
                st.success(f"Actual winner: **{msg}** — Ihuza ranked it **#{hit[0]['rank']}**.",
                           icon="🎯")
            else:
                st.info(f"Actual winner (for checking): **{msg}** — not in this top {len(res['suggestions'])}.")
        for s in res["suggestions"]:
            with st.container(border=True):
                pw = s["past_wins"]
                tags = [f"{pw} past win{'' if pw == 1 else 's'}", f"last active {s['last_active']}"]
                if s.get("woman_led"):
                    tags.insert(0, ":violet-background[woman-led]")
                if s["name"] in winners:
                    tags.insert(0, ":green-background[actual winner]")
                st.markdown(f"**#{s['rank']} {s['name']}**  ·  " + "  ·  ".join(tags))
                st.write(s["reason"])
                if s.get("description"):
                    st.caption("About this company (from its procurement records): "
                               + s["description"])
                feedback_row("tender", res["query_id"], s["supplier_id"], s["rank"])
        st.caption(res["disclaimer"])

# ---------------------------------------------------------------- tab 2: supplier -> buyers
with tab_s:
    st.subheader("Which public buyers fit this supplier?")
    q = st.text_input("Search a supplier by name", placeholder="e.g. a company name",
                      key="sq")
    rows = cached_get("/suppliers", q=q, limit=50)
    if not rows:
        st.info("No supplier matches that name.")
    else:
        labels = {r["supplier_id"]: f"{r['display_name']} — {r['n_wins']} wins, "
                                    f"{r['n_bids']} bids" for r in rows}
        sid = st.selectbox("Supplier", list(labels), format_func=labels.get, key="ssel")
        if st.button("Find buyers", type="primary"):
            try:
                ss["sup_res"] = api.post("/match/supplier", {"supplier_id": sid, "k": 5})
            except ApiError as e:
                ss.pop("sup_res", None)
                show_error(e)
    res = ss.get("sup_res")
    if res:
        st.markdown(f"**Top buyers for {res['name']}**")
        if res.get("description"):
            st.caption("About this company (from its procurement records): "
                       + res["description"])
        for b in res["suggestions"]:
            with st.container(border=True):
                pw = b["past_wins"]
                tag = (":green-background[new buyer for you]" if not pw and not b["past_bids"]
                       else f"{pw} past win{'' if pw == 1 else 's'} with this buyer")
                st.markdown(f"**#{b['rank']} {b['name']}**  ·  {tag}")
                st.write(b["reason"])
                feedback_row("supplier", res["supplier_id"], b["buyer_id"], b["rank"])
        st.caption(res["disclaimer"])

# ---------------------------------------------------------------- tab 3: results
with tab_r:
    v = cached_get("/version")
    st.subheader("Does Ihuza rank the real winners better than simple rules?")
    m = v["test_2025"]
    c = st.columns(3)
    c[0].metric("Real winner in top 5 (Hit@5)", f"{m['Hit@5']:.0%}")
    c[1].metric("Real winner in top 10 (Hit@10)", f"{m['Hit@10']:.0%}")
    c[2].metric("Tenders tested (2025, unseen)", f"{m['n_tenders']:,}")
    meta = ROOT / "artifacts" / "metadata.json"
    if meta.exists():
        import json
        r = json.loads(meta.read_text(encoding="utf-8"))["test"]["results"]
        tbl = pd.DataFrame([{"Method": n, "Hit@5": x["all"]["Hit@5"], "Hit@10": x["all"]["Hit@10"],
                             "MRR": x["all"]["MRR"]} for n, x in r.items()])
        st.dataframe(tbl, hide_index=True, use_container_width=True, column_config={
            "Hit@5": st.column_config.NumberColumn(format="percent"),
            "Hit@10": st.column_config.NumberColumn(format="percent"),
            "MRR": st.column_config.NumberColumn(format="%.3f")})
    fig = ROOT / "reports" / "fig_hit_at_5.png"
    if fig.exists():
        st.image(str(fig), width=700)
    st.markdown("""
#### How it works
1. **Data.** Rwanda's public procurement records (Umucyo, 2018–2025, goods tenders): which
   public body bought what, which firms bid, and which won.
2. **Profiles.** Each tender becomes a word profile (TF-IDF) of its description, lots and
   item lines, plus the standard product categories (UNSPSC codes) of its items. A
   supplier's profile is everything it bid on, with wins counting 3×.
3. **Score.** For a tender, every known supplier gets a score: how well its words and
   product categories match the tender, how similar its past *wins* are, plus bonuses for
   past work with the same buyer and recent activity. Weights were tuned on 2024 and tested
   once on 2025.
4. **Relevance check.** A supplier is only shown if it matches the request's words *and*
   has bid on or won something in the same product categories, so a busy firm in another
   trade cannot appear on its history alone.
5. **Reasons.** Each suggestion comes with a sentence built only from facts in the data
   (similar past wins, history with this buyer, shared words). Nothing is invented.
6. **Feedback.** Officers mark suggestions helpful or not; this is stored to improve the
   next version.

#### Limits
- New firms with no procurement history cannot be found (12% of 2025 tenders).
- History favours established firms; the **New suppliers** view counters this.
- Amounts in the data are unreliable and are not used. Prices and quality are not judged.
- The AI only suggests; a person decides.
""")
    st.caption(SOURCE)

# ---------------------------------------------------------------- tab 4: feedback & monitoring
with tab_f:
    st.subheader("Feedback received")
    fb = api.get("/feedback/summary")
    c = st.columns(3)
    c[0].metric("Feedback items", fb["total"])
    c[1].metric("Helpful", fb["helpful"])
    c[2].metric("Not helpful", fb["not_helpful"])
    if fb["recent_comments"]:
        st.dataframe(pd.DataFrame(fb["recent_comments"]), hide_index=True,
                     use_container_width=True)
    if fb["total"]:
        rows = pd.DataFrame(api.get("/feedback/export"))
        st.download_button("⬇️ Download all feedback (CSV)", rows.to_csv(index=False),
                           "ihuza_feedback.csv", "text/csv")
        st.caption("Save it after each test session: a free host resets this list on restart.")
    st.subheader("Service monitoring")
    mon = api.get("/monitoring")
    if mon["requests"]:
        st.dataframe(pd.DataFrame(mon["requests"]).rename(columns={
            "endpoint": "Endpoint", "n": "Requests", "avg_ms": "Avg ms", "max_ms": "Max ms",
            "errors": "Errors"}), hide_index=True, use_container_width=True)
    st.caption(f"Model version {mon['model_version']}.")
