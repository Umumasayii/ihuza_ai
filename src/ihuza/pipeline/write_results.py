"""src/artifacts/metadata.json -> src/reports/results.md + src/reports/fig_hit_at_5.png

    python -m ihuza.pipeline.write_results      (train_model.py calls this at the end)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "src" / "artifacts" / "metadata.json"
REPORTS = ROOT / "src" / "reports"
FIG = REPORTS / "fig_hit_at_5.png"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
HIGHLIGHT, MUTED = "#257de0", "#b3b3b3"
SHORT = {
    "Popularity (most past wins)": "Popularity",
    "Incumbent (past wins with this buyer, then popularity)": "Incumbent",
    "Ihuza without history (text + categories only)": "Ihuza, no history",
    "Previous model v1 (no categories)": "Ihuza v1",
    "Ihuza v2 (text + categories + history)": "Ihuza v2",
}
MAIN = "Ihuza v2 (text + categories + history)"


def pct(x):
    return f"{100 * x:.1f}%"


def figure(results: dict) -> None:
    names = list(results)
    vals = [results[n]["all"]["Hit@5"] for n in names]
    labels = [SHORT.get(n, n) for n in names]
    colors = [HIGHLIGHT if n == MAIN else MUTED for n in names]
    fig, ax = plt.subplots(figsize=(7, 2.8), dpi=150)
    y = range(len(names))[::-1]
    ax.barh(list(y), vals, height=0.55, color=colors, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.006, yi, pct(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), labels, fontsize=9, color=INK)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", colors=INK2, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Real 2025 winner in the top 5 suggestions (Hit@5), 1,584 goods tenders",
                 fontsize=10, color=INK, loc="left")
    fig.text(0.01, 0.01, "Source: RPPA Umucyo OCDS open data, CC BY-NC-SA 4.0. "
             "Model sees only 2018-2024.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG, facecolor="white")
    plt.close(fig)


def table_rows(res: dict) -> list[str]:
    out = []
    for n, r in res.items():
        a = r["all"]
        b = "**" if n == MAIN else ""
        off = a.get("off_category@5")
        off = pct(off) if off is not None else "-"
        out.append(f"| {b}{n}{b} | {b}{pct(a['Hit@5'])}{b} | {b}{pct(a['Hit@10'])}{b} | "
                   f"{b}{a['MRR']:.3f}{b} | {off} |")
    return out


def main():
    m = json.loads(META.read_text(encoding="utf-8"))
    res = m["test"]["results"]
    figure(res)
    groups = list(next(iter(res.values())))
    ih = res[MAIN]["all"]
    n_test = ih["n_tenders"]
    cold = 1 - res[MAIN]["warm (winner seen before)"]["n_tenders"] / n_test
    x_pop = ih["Hit@5"] / res["Popularity (most past wins)"]["all"]["Hit@5"]
    x_inc = ih["Hit@5"] / res["Incumbent (past wins with this buyer, then popularity)"]["all"]["Hit@5"]
    L = ["# Results: does Ihuza rank the real winners better than simple baselines?", "",
         "Source: Rwanda Public Procurement Authority, Umucyo OCDS open data, CC BY-NC-SA 4.0.",
         "", "## Set-up", "",
         f"- **Task:** for each of the {n_test:,} goods tenders of 2025 that have a winner, rank "
         f"all {m.get('n_candidates_test', 4390):,} suppliers seen in 2018-2024 and check "
         "where the real winner lands.",
         "- **No peeking:** profiles and history use only 2018-2024. Weights were tuned "
         "on 2024 (with 2018-2023 history), then the 2025 test was run once.",
         "- **Metrics:** Hit@5 / Hit@10 = share of tenders with a real winner in the top 5 / 10; "
         "MRR = mean of 1 / rank of the best-placed winner. Tied scores get the average "
         "position, so a method cannot win by luck.",
         "- Tenders whose winners were never seen before (12% of the test) stay in the "
         "denominator and count as misses for every method.".replace("12%", f"{cold:.0%}"), "",
         f"Tuned weights: `{m['weights']}`", "",
         f"## Main table (2025 test, all {n_test:,} tenders)", "",
         "| Method | Hit@5 | Hit@10 | MRR | Off-category in top 5 |",
         "|---|---:|---:|---:|---:|"]
    L += table_rows(res)
    rs = m["test"].get("results_short_request")
    if rs:
        L += ["", "## Short requests (first line of the tender only, like a person types)", "",
              "| Method | Hit@5 | Hit@10 | MRR | Off-category in top 5 |",
              "|---|---:|---:|---:|---:|"]
        L += table_rows(rs)
    rf = m.get("relevance_filter")
    if rf:
        av, keep = rf["app_view_2025"], rf["winners_kept"]
        L += ["", "## What the app shows (after the relevance filter)", "",
              "The app hides suppliers with no word match or no past bid/win in the request's "
              "product categories (UNSPSC families). Hold-out ranks above are computed "
              "without the filter.", "",
              "| Request | Hit@5 | Off-category in top 5 | Suppliers shown (of 5) | "
              "Known winners passing the filter |", "|---|---:|---:|---:|---:|"]
        for k in ("full", "short"):
            L.append(f"| {k} | {pct(av[k]['Hit@5'])} | {pct(av[k]['off_category@5'])} | "
                     f"{av[k]['avg_shown']:.2f} | {pct(keep[k])} |")
    L += ["", f"![Hit@5 by method]({FIG.name})", "",
          "With about 4,400 candidate suppliers, picking 5 at random would find the winner "
          "about 0.1% of the time.", "",
          "## By group (Hit@5 / MRR)", "",
          "| Group | n | " + " | ".join(SHORT.get(n, n) for n in res) + " |",
          "|---|---:|" + "---:|" * len(res)]
    for g in groups:
        n_t = next(iter(res.values()))[g]["n_tenders"]
        cells = [f"{pct(res[n][g]['Hit@5'])} / {res[n][g]['MRR']:.3f}" for n in res]
        L.append(f"| {g} | {n_t:,} | " + " | ".join(cells) + " |")
    sb = m["test"]["supplier_to_buyer"]
    L += ["", "Group rows count a hit only if a winner *from that group* is in the top k.", "",
          "## Supplier -> buyer direction", "",
          f"For the {sb['n_suppliers']} known suppliers that won in 2025, a buyer they actually "
          f"won from is in their top-5 suggested buyers **{pct(sb['Hit@5'])}** of the time. "
          f"For the {sb['n_suppliers_new']} that won from a buyer new to them, that new buyer "
          f"is in the top 5 {pct(sb['Hit@5 (new buyers only)'])} of the time.", "",
          "## What this means", "",
          "- Ihuza puts the real winner in its top 5 for about 1 in 3 tenders, "
          f"{x_pop:.1f}x the popularity baseline and {x_inc:.1f}x the incumbent rule.",
          "- Most of the gain comes from matching what the tender asks for to what each "
          "firm has bid on and won (text only already beats both baselines); past history "
          "with the buyer adds a further step.",
          "- **Limitation, important for SMEs:** for *emerging* winners (0-3 past wins) the "
          "history bonus hurts: text only does better than the full model. A real tool should "
          "offer a 'new suppliers' view that ranks on text only.",
          "- Woman-led winners are found less often than average; the gap is smaller with Ihuza "
          "than with the baselines, which miss them almost entirely.",
          f"- Cold start: {cold:.0%} of 2025 tenders were won only by firms never seen before; no "
          "history-based method can find them.",
          "- The AI only suggests; a procurement officer decides.", ""]
    (REPORTS / "results.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote src/reports/results.md and {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
