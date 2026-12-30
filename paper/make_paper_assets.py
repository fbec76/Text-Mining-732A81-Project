import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parent
sys.path.insert(0, str(PROJECT / "utils"))

from scoring import spearman  # noqa: E402
from selection import best_epochs  # noqa: E402
from sources import TOPICS  # noqa: E402
from storage import TABLE_DIR, load_interim  # noqa: E402

FIG = PAPER / "figures"
TAB = PAPER / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

DOMAINS = list(TOPICS)
LABEL = {"astronomy": "Astronomy", "biology": "Biology", "chemistry": "Chemistry", "physics": "Physics"}
SCORERS = ["A", "B", "C"]
NAME = {"A": "S1", "B": "S2", "C": "S3"}
COLOURS = {"A": "#3D6FB6", "B": "#E07B39", "C": "#4C9F70"}

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "pdf.fonttype": 42, "axes.linewidth": 0.6})


def scores(topic: str, scorer: str) -> pd.DataFrame:
    """lexical scores of one topic and scorer"""
    return load_interim(f"{topic}_scores_{scorer}")


def fmt(x: float, digits: int = 3) -> str:
    """number as text, two dashes when it is missing"""
    if pd.isna(x):
        return "--"
    return f"{x:.{digits}f}".replace("-", "$-$")


def figure_agreement() -> None:
    """agreement heat maps of the scorers, one panel per topic"""
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.1))
    for ax, topic in zip(axes.ravel(), DOMAINS):
        m = pd.DataFrame(index=SCORERS, columns=SCORERS, dtype=float)
        for a in SCORERS:
            for b in SCORERS:
                x = scores(topic, a).set_index("key")["lexical_pct"]
                y = scores(topic, b).set_index("key")["lexical_pct"]
                j = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
                m.loc[a, b] = spearman(j["x"], j["y"])["rho"]
        im = ax.imshow(m.to_numpy(float), vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(3), [NAME[x] for x in SCORERS])
        ax.set_yticks(range(3), [NAME[x] for x in SCORERS])
        for i in range(3):
            for k in range(3):
                ax.text(k, i, f"{m.iloc[i, k]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(m.iloc[i, k]) > 0.5 else "black")
        ax.set_title(LABEL[topic])
    fig.subplots_adjust(wspace=0.55, hspace=0.6, right=0.84)
    cax = fig.add_axes([0.87, 0.18, 0.03, 0.64])
    fig.colorbar(im, cax=cax, label="Spearman correlation")
    fig.savefig(FIG / "agreement.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_shift(shift: pd.DataFrame) -> None:
    """change over time with intervals, per topic and scorer"""
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    row = 0
    ticks, labels = [], []
    for topic in DOMAINS:
        for s in SCORERS:
            r = shift[(shift["topic"] == topic) & (shift["scorer"] == s)].iloc[0]
            filled = r["p"] < 0.05
            ax.errorbar(r["late vs early"], row,
                        xerr=[[r["late vs early"] - r["ci low"]], [r["ci high"] - r["late vs early"]]],
                        fmt="o", ms=3.2, color=COLOURS[s], mfc=COLOURS[s] if filled else "white", capsize=1.5, lw=0.8)
            row += 1
        ticks.append(row - 2)
        labels.append(LABEL[topic])
        row += 0.6
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlabel("rank-biserial effect, late (2022–26) against early (2007–11)")
    handles = [plt.Line2D([], [], marker="o", color=COLOURS[s], ls="", ms=3.5, label=NAME[s]) for s in SCORERS]
    handles.append(plt.Line2D([], [], marker="o", color="0.3", mfc="0.3", ls="", ms=3.5, label="significant (p < 0.05)"))
    handles.append(plt.Line2D([], [], marker="o", color="0.3", mfc="white", ls="", ms=3.5, label="not significant"))
    ax.legend(handles=handles, frameon=False, ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.25))
    fig.tight_layout()
    fig.savefig(FIG / "shift.pdf", bbox_inches="tight")
    plt.close(fig)


def table_domains() -> None:
    """table of documents, glossary entries and scored terms per domain"""
    docs = load_interim("docs")
    counts = docs.groupby(["topic", "layer"]).size().unstack(fill_value=0)
    books = {"astronomy": "Astronomy 2e", "biology": "Biology 2e", "chemistry": "Chemistry 2e",
             "physics": "College Physics 2e"}
    lines = [
        "\\begin{tabular}{llrrrrr}", "\\toprule",
        "Domain & Book & Pop & Paper & Sections & Glossary & Inventory \\\\", "\\midrule",
    ]
    for t in DOMAINS:
        glossary = load_interim(f"{t}_glossary")["term"].nunique()
        inventory = len(load_interim(f"{t}_inventory"))
        lines.append(f"{LABEL[t]} & {books[t]} & {counts.loc[t, 'pop']} & {counts.loc[t, 'paper']} & "
                     f"{counts.loc[t, 'book']} & {glossary:,} & {inventory:,} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "domains.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_model_selection() -> None:
    """table of the model selection results"""
    ms = pd.read_csv(TABLE_DIR / "model_selection.csv")
    eq = ms[ms["protocol"] == "equal"].set_index("technique")
    ft = best_epochs(pd.read_parquet(sorted(glob.glob(str(PROJECT / "data" / "cache" / "finetune-equal-*.parquet")))[-1]))
    def pc(mean: float, sd: float) -> str:
        """mean and standard deviation as a percentage string"""
        return f"{100 * mean:.1f} $\\pm$ {100 * sd:.1f}"
    rows = [("Fine-tuned classifier (S3)", pc(ft["test_exact"].mean(), ft["test_exact"].std()))]
    order = [
        ("TF-IDF + ridge on level", "TF-IDF + ridge (S2)"),
        ("word-level features, ordered logit", "Word features (S1)"),
        ("reference: sentence length, ordered logit", "Sentence length only (reference)"),
        ("chance: random scores", "Random guessing"),
    ]
    for key, name in order:
        r = eq.loc[key]
        rows.append((name, pc(r["exact_order"], r["exact_sd"]) if not pd.isna(r["exact_sd"]) else f"{100 * r['exact_order']:.1f}"))
    lines = ["\\begin{tabular}{lc}", "\\toprule", "Method & Right order (\\%) \\\\", "\\midrule"]
    lines += [f"{a} & {b} \\\\" for a, b in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "model_selection.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def mark(p: float) -> str:
    """significance mark: a star for p < 0.05, a dagger for a reversed result (p > 0.95)"""
    if pd.isna(p):
        return ""
    return "$^{*}$" if p < 0.05 else "$^{\\dagger}$" if p > 0.95 else ""


def check_cells(topic: str, c: pd.DataFrame, lay: pd.DataFrame) -> list[str]:
    """nine check cells of one domain: glossary, textbook order and news-vs-paper, per scorer"""
    cells = []
    for col, pcol in [("lexical effect (rank-biserial)", "lexical p"),
                      ("chapter rho (lexical only)", "chapter p (lexical only)")]:
        for s in SCORERS:
            r = c[(c["topic"] == topic) & (c["scorer"] == s)].iloc[0]
            cells.append(fmt(r[col]) + mark(r[pcol]))
    sub = lay[lay["domain"] == topic].set_index("scorer")
    for s in SCORERS:
        r = sub.loc[s]
        cells.append(fmt(r["paper vs pop rank-biserial"]) + mark(r["p"]))
    return cells


CHECK_NAMES = ["Glossary ($r$)", "Textbook order ($\\rho$)", "News vs.\\ paper ($r$)"]


def table_checks() -> None:
    """main-text table of the checks: one row per domain and check, same values and marks as the appendix"""
    c = pd.read_csv(TABLE_DIR / "scorer_comparison.csv")
    lay = pd.read_csv(TABLE_DIR / "layer_separation.csv")
    lines = ["\\begin{tabular}{ll ccc}", "\\toprule", "Domain & Check & S1 & S2 & S3 \\\\", "\\midrule"]
    for k, t in enumerate(DOMAINS):
        if k:
            lines.append("\\midrule")
        cells = check_cells(t, c, lay)
        for i, name in enumerate(CHECK_NAMES):
            domain = LABEL[t] if i == 0 else ""
            lines.append(f"{domain} & {name} & " + " & ".join(cells[3 * i:3 * i + 3]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "checks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_penalty() -> None:
    """ridge penalty of S2: validation ordering per value and the number of splits that chose it"""
    grid = pd.read_parquet(sorted(glob.glob(str(PROJECT / "data" / "cache" / "selection-grid-*.parquet")))[-1])
    val = grid[(grid["protocol"] == "equal") & (grid["technique"] == "TF-IDF + ridge on level") & (grid["split"] == "val")].copy()
    val["pairs"] = (val["int_above_ele"] + val["adv_above_int"]) / 2
    chosen = val.sort_values(["exact_order", "pairs"], ascending=False).drop_duplicates("seed")["config"].value_counts()
    lines = ["\\begin{tabular}{l c c}", "\\toprule", "Penalty $\\alpha$ & Validation exact order (\\%) & Splits chosen \\\\", "\\midrule"]
    for config, g in val.groupby("config"):
        value = config.split("=")[1]
        lines.append(f"{value} & {100 * g['exact_order'].mean():.1f} $\\pm$ {100 * g['exact_order'].std():.1f} & "
                     f"{int(chosen.get(config, 0))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "penalty.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_checks_full() -> None:
    """appendix table: the main-text rows with the pop-science sample size per domain and the exact values"""
    c = pd.read_csv(TABLE_DIR / "scorer_comparison.csv")
    lay = pd.read_csv(TABLE_DIR / "layer_separation.csv")
    lines = ["\\begin{tabular}{ll r ccc}", "\\toprule", "Domain & Check & Pop $n$ & S1 & S2 & S3 \\\\", "\\midrule"]
    for k, t in enumerate(DOMAINS):
        if k:
            lines.append("\\midrule")
        cells = check_cells(t, c, lay)
        size = int(lay[(lay["domain"] == t) & (lay["scorer"] == "A")]["pop n"].iloc[0])
        for i, name in enumerate(CHECK_NAMES):
            domain, n = (LABEL[t], str(size)) if i == 0 else ("", "")
            lines.append(f"{domain} & {name} & {n} & " + " & ".join(cells[3 * i:3 * i + 3]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "checks_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """build all figures and tables"""
    shift = pd.read_csv(TABLE_DIR / "shift_trend.csv")
    figure_agreement()
    figure_shift(shift)
    table_domains()
    table_model_selection()
    table_checks()
    table_checks_full()
    table_penalty()
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
    print("tables:", sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
