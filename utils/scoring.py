from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import ConvexHull

LAYER_RANK = {"pop": 0.0, "book": 0.5, "paper": 1.0}
LAYER_WEIGHTS = {"first_layer": 0.5, "frequency_ratio": 0.5}
SCORE_WEIGHTS = {"layer": 0.5, "lexical": 0.5}
ROBUST_RUNS = 20
ROBUST_FRACTION = 0.8
LAYER_ORDER = sorted(LAYER_RANK, key=LAYER_RANK.get)
LexicalScorer = Callable[[pd.Series], pd.Series]
LAYER_COLORS = {"pop": "#E07B39", "book": "#4C9F70", "paper": "#3D6FB6"}
LAYER_NAMES = {"pop": "pop-science", "book": "textbook", "paper": "arXiv paper"}


def sigmoid(x: np.ndarray | pd.Series) -> np.ndarray | pd.Series:
    """logistic function"""
    return 1.0 / (1.0 + np.exp(-x))


def layer_table(occ: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """per term: counts and rates per layer, and the first layer it appears in"""
    tokens = docs.groupby("layer")["n_tokens"].sum().reindex(LAYER_ORDER, fill_value=1)
    counts = occ.pivot_table(index="key", columns="layer", values="count", aggfunc="sum", fill_value=0)
    counts = counts.reindex(columns=LAYER_ORDER, fill_value=0)

    rates = (counts + 0.5).div(tokens, axis=1) * 1e6
    present = counts > 0
    first = present.apply(lambda row: next((layer for layer in LAYER_ORDER if row[layer]), None), axis=1)

    table = pd.DataFrame(
        {
            "first_layer": first,
            "first_rank": first.map(LAYER_RANK),
            "rate_pop": rates["pop"],
            "rate_paper": rates["paper"],
        }
    )
    table = table.join(counts.add_prefix("count_"))
    return table.dropna(subset=["first_layer"])


def layer_signal(first_rank: pd.Series, rate_pop: pd.Series, rate_paper: pd.Series) -> pd.Series:
    """weighted sum of the first-layer rank and the sigmoid of the rate ratio"""
    ratio = np.log2(rate_paper / rate_pop)
    return LAYER_WEIGHTS["first_layer"] * first_rank + LAYER_WEIGHTS["frequency_ratio"] * sigmoid(ratio)


def score_terms(
    inventory: pd.DataFrame, occ: pd.DataFrame, docs: pd.DataFrame, lexical: LexicalScorer
) -> pd.DataFrame:
    """difficulty of every inventory term that occurs in the documents"""
    table = layer_table(occ, docs)
    names = inventory.set_index("key")[["term", "in_glossary"]]
    table = names.join(table, how="inner")

    table["layer_signal"] = layer_signal(table["first_rank"], table["rate_pop"], table["rate_paper"])
    table["lexical_signal"] = lexical(table["term"])
    table["lexical_pct"] = table["lexical_signal"].rank(pct=True)
    table["difficulty"] = (
        SCORE_WEIGHTS["layer"] * table["layer_signal"] + SCORE_WEIGHTS["lexical"] * table["lexical_pct"]
    )
    table["total_count"] = table[[c for c in table.columns if c.startswith("count_")]].sum(axis=1)
    return table.reset_index().sort_values("difficulty").reset_index(drop=True)


def top_terms(scores: pd.DataFrame, k: int = 10, min_count: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """easiest and hardest terms with at least min_count occurrences"""
    usable = scores[scores["total_count"] >= min_count]
    cols = ["term", "difficulty", "first_layer", "count_pop", "count_paper", "lexical_signal"]
    return usable.head(k)[cols], usable.tail(k).iloc[::-1][cols]


def document_difficulty(occ: pd.DataFrame, scores: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """occurrence-weighted mean difficulty and lexical percentile per document"""
    hit = occ.merge(scores[["key", "difficulty", "lexical_pct"]], on="key")
    hit = hit.assign(
        w_diff=hit["difficulty"] * hit["count"],
        w_lex=hit["lexical_pct"] * hit["count"],
    )
    agg = hit.groupby("doc_id").agg(
        term_count=("count", "sum"),
        w_diff=("w_diff", "sum"),
        w_lex=("w_lex", "sum"),
    )
    agg["difficulty"] = agg["w_diff"] / agg["term_count"]
    agg["lexical"] = agg["w_lex"] / agg["term_count"]
    base = docs[["doc_id", "layer", "year", "period", "chapter_idx"]]
    return base.merge(agg[["term_count", "difficulty", "lexical"]], on="doc_id", how="inner")


def mann_whitney(higher: np.ndarray, lower: np.ndarray, alternative: str = "greater") -> dict[str, float]:
    """Mann-Whitney test, one-sided by default, with a rank-biserial effect size"""
    res = stats.mannwhitneyu(higher, lower, alternative=alternative)
    n_a, n_b = len(higher), len(lower)
    return {
        "n_higher": n_a,
        "n_lower": n_b,
        "median_higher": float(np.median(higher)),
        "median_lower": float(np.median(lower)),
        "U": float(res.statistic),
        "p": float(res.pvalue),
        "rank_biserial": 2 * float(res.statistic) / (n_a * n_b) - 1,
    }


def spearman(x: pd.Series, y: pd.Series) -> dict[str, float]:
    """Spearman correlation over the pairs where both values are present"""
    mask = x.notna() & y.notna()
    res = stats.spearmanr(x[mask], y[mask])
    return {"rho": float(res.statistic), "p": float(res.pvalue), "n": int(mask.sum())}


def frequency_matched_sample(
    pool: pd.DataFrame, target: pd.DataFrame, rng: np.random.Generator, count_col: str = "count", n_bins: int = 5
) -> pd.DataFrame:
    """sample of the pool with the count distribution of the target"""
    log_target = np.log1p(target[count_col].to_numpy(float))
    edges = np.quantile(log_target, np.linspace(0, 1, n_bins + 1))[1:-1]
    t_bin = np.digitize(log_target, edges)
    p_bin = np.digitize(np.log1p(pool[count_col].to_numpy(float)), edges)

    picked: list = []
    for b in range(n_bins):
        need = int((t_bin == b).sum())
        candidates = pool.index[p_bin == b].to_numpy()
        take = min(need, len(candidates))
        if take:
            picked.extend(rng.choice(candidates, size=take, replace=False))
    return pool.loc[picked]


def plot_embedding_map(
    coords: np.ndarray,
    layers: np.ndarray,
    clusters: np.ndarray,
    title: str,
    path: Path | None = None,
) -> plt.Figure:
    """points coloured by layer, with a dashed hull around each cluster"""
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for cluster in np.unique(clusters):
        pts = coords[clusters == cluster]
        if len(pts) < 3:
            continue
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        ring = np.append(hull.vertices, hull.vertices[0])
        ax.plot(pts[ring, 0], pts[ring, 1], ls="--", lw=0.9, color="0.35")

    for layer, color in LAYER_COLORS.items():
        mask = layers == layer
        ax.scatter(coords[mask, 0], coords[mask, 1], s=9, alpha=0.6, color=color, label=LAYER_NAMES[layer])
    ax.set_title(title)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def plot_difficulty_over_time(series, title: str, path: Path | None = None) -> plt.Figure:
    """mean difficulty per period as a line plot"""
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(series["period"], series["mean_difficulty"], marker="o", color=LAYER_COLORS["pop"])
    for x, y, n in zip(series["period"], series["mean_difficulty"], series["n_docs"]):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax.set_title(title)
    ax.set_xlabel("publication period")
    ax.set_ylabel("mean term difficulty")
    fig.tight_layout()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig
