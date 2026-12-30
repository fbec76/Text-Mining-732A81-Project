import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models import EMBED_MODEL, encode_cached, fit_ordered_logit, ordering_metrics
from sources import load_onestop
from text import mean_token_length, rare_ratio, tokenize, zipf

SPLITS = ("val", "test")
EQUAL_WORDS = 260
CHUNK_WORDS = 200
RARE_THRESHOLDS = (2.5, 3.0, 3.5)

MARKERS = {
    "curly apostrophe": "’",
    "non-ASCII character": r"[^\x00-\x7f]",
    "byte-order mark": "\ufeff",
    "'Intermediate' header": "^Intermediate",
}


def normalise_typography(text: str) -> str:
    """make the three levels typographically alike, so no model can read the level from formatting"""
    text = text.replace("\ufeff", "")
    text = re.sub(r"^Intermediate\s*", "", text)
    text = re.sub(r"[’'`]", "", text)
    text = re.sub(r"[^\x00-\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def equal_length(text: str, n_words: int = EQUAL_WORDS) -> str:
    """cut a text to its first n_words words"""
    return " ".join(text.split()[:n_words])


def load_ose() -> pd.DataFrame:
    """OneStopEnglish with the raw, full and equal-length texts"""
    frame = load_onestop()
    frame = frame.assign(row=np.arange(len(frame)), raw=frame["text"])
    frame["full"] = frame["raw"].map(normalise_typography)
    frame["equal"] = frame["full"].map(equal_length)
    return frame.drop(columns="text")


def typography_markers(frame: pd.DataFrame) -> pd.DataFrame:
    """share of raw texts with each formatting marker, per level"""
    return pd.DataFrame(
        {
            name: frame["raw"].str.contains(pattern, regex=True).groupby(frame["level_rank"]).mean()
            for name, pattern in MARKERS.items()
        }
    ).T


def word_features(text: str) -> dict[str, float]:
    """length, sentence length and rare-word ratios of a text"""
    tokens = tokenize(text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if tokenize(s)]
    feats = {"len": mean_token_length(tokens), "sent_len": len(tokens) / max(len(sentences), 1)}
    for threshold in RARE_THRESHOLDS:
        feats[f"rare{threshold}"] = rare_ratio(tokens, threshold)
    return feats


def add_word_features(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    """add the word features of one text column as new columns"""
    feats = pd.DataFrame([word_features(t) for t in frame[col]], index=frame.index)
    return pd.concat([frame, feats.add_prefix(f"{col}_")], axis=1)


def embed_protocol(frame: pd.DataFrame, col: str) -> np.ndarray:
    """sentence embeddings of one protocol, full texts averaged over their chunks"""
    if col == "equal":
        return encode_cached(frame[col].tolist(), "equal")
    chunks, owner = [], []
    for i, text in enumerate(frame[col]):
        words = text.split()
        for start in range(0, len(words), CHUNK_WORDS):
            chunks.append(" ".join(words[start : start + CHUNK_WORDS]))
            owner.append(i)
    vectors = encode_cached(chunks, f"{col}-chunks")
    owner = np.array(owner)
    return np.vstack([vectors[owner == i].mean(axis=0) for i in range(len(frame))])


def grouped_split(frame: pd.DataFrame, seed: int, train: float = 0.6, val: float = 0.2) -> dict[str, pd.DataFrame]:
    """article-grouped train, validation and test split"""
    articles = np.array(sorted(frame["article_id"].unique()))
    np.random.default_rng(seed).shuffle(articles)
    a, b = int(train * len(articles)), int((train + val) * len(articles))

    def pick(ids: np.ndarray) -> pd.DataFrame:
        """rows of the given articles"""
        return frame[frame["article_id"].isin(ids)].reset_index(drop=True)

    return {"train": pick(articles[:a]), "val": pick(articles[a:b]), "test": pick(articles[b:])}


def ordering_scores(frame: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    """ordering metrics from one score per text"""
    wide = (
        pd.DataFrame(
            {
                "article_id": frame["article_id"].to_numpy(),
                "level": frame["level_rank"].to_numpy(),
                "score": score,
            }
        )
        .pivot(index="article_id", columns="level", values="score")
    )
    return ordering_metrics(
        pd.DataFrame(
            {
                "article_id": wide.index,
                "s_ele": wide[0].to_numpy(),
                "s_int": wide[1].to_numpy(),
                "s_adv": wide[2].to_numpy(),
            }
        )
    )


def expected_level(proba: np.ndarray) -> np.ndarray:
    """expected level from class probabilities"""
    return proba @ np.arange(proba.shape[1])


def _record(frame: pd.DataFrame, score: np.ndarray, proba: np.ndarray | None) -> dict[str, float]:
    """ordering metrics, plus accuracy and macro-F1 when probabilities exist"""
    metrics = ordering_scores(frame, score)
    if proba is not None:
        pred = proba.argmax(axis=1)
        metrics["accuracy"] = float((pred == frame["level_rank"].to_numpy()).mean())
        metrics["macro_f1"] = float(f1_score(frame["level_rank"], pred, average="macro"))
    return metrics


def _scores(model, X, kind: str):
    """score and probabilities of a fitted model"""
    if kind == "proba":
        proba = model.predict_proba(X)
        return expected_level(proba), proba
    return model.predict(X), None


def _text_candidate(col, make_vectoriser, make_model, kind):
    """candidate that vectorises the text and fits a model on it"""
    def run(sp):
        """fit on train, return scores for validation and test"""
        vec = make_vectoriser()
        model = make_model().fit(vec.fit_transform(sp["train"][col]), sp["train"]["level_rank"])
        return {s: _scores(model, vec.transform(sp[s][col]), kind) for s in SPLITS}

    return run


def _vector_candidate(emb, make_model, kind):
    """candidate that fits a model on frozen embeddings"""
    def run(sp):
        """fit on train, return scores for validation and test"""
        model = make_model().fit(emb[sp["train"]["row"].to_numpy()], sp["train"]["level_rank"].to_numpy())
        return {s: _scores(model, emb[sp[s]["row"].to_numpy()], kind) for s in SPLITS}

    return run


def _ordinal_candidate(features):
    """candidate that fits an ordered logit on the given features"""
    def run(sp):
        """fit on train, return latent scores for validation and test"""
        model = fit_ordered_logit(sp["train"], features)
        return {s: (model.latent(sp[s]), None) for s in SPLITS}

    return run


def _chance_candidate(seed):
    """candidate that scores texts at random"""
    def run(sp):
        """random scores for validation and test"""
        rng = np.random.default_rng(seed)
        return {s: (rng.random(len(sp[s])), None) for s in SPLITS}

    return run


def candidate_specs(col: str, emb: np.ndarray, seed: int) -> list[tuple[str, str, str, object]]:
    """every technique with its configurations, whether it transfers to terms, and its runner"""
    word = "word-level features, ordered logit"
    specs: list[tuple[str, str, str, object]] = [
        ("chance: random scores", "uniform", "n/a", _chance_candidate(seed)),
        (word, "length", "yes", _ordinal_candidate([f"{col}_len"])),
    ]
    specs += [
        (word, f"rare@{t}", "yes", _ordinal_candidate([f"{col}_rare{t}"]))
        for t in RARE_THRESHOLDS
    ]
    specs += [
        (word, f"length+rare@{t}", "yes", _ordinal_candidate([f"{col}_len", f"{col}_rare{t}"]))
        for t in RARE_THRESHOLDS
    ]
    specs.append(
        (
            "reference: sentence length, ordered logit",
            "sentence length",
            "no",
            _ordinal_candidate([f"{col}_sent_len"]),
        )
    )

    def count():
        """a fresh count vectoriser for each fit"""
        return CountVectorizer(min_df=2)

    def tfidf():
        """a fresh tf-idf vectoriser for each fit"""
        return TfidfVectorizer(min_df=2, sublinear_tf=True)

    specs += [
        (
            "counts + multinomial NB (Lab 2)",
            f"alpha={a}",
            "partly",
            _text_candidate(col, count, lambda a=a: MultinomialNB(alpha=a), "proba"),
        )
        for a in (0.1, 1.0)
    ]
    specs += [
        (
            "TF-IDF + logistic regression (Labs 1, 2, 4)",
            f"C={c}",
            "partly",
            _text_candidate(col, tfidf, lambda c=c: LogisticRegression(C=c, max_iter=3000), "proba"),
        )
        for c in (0.1, 1.0, 10.0)
    ]
    specs += [
        (
            "TF-IDF + ridge on level",
            f"alpha={a}",
            "partly",
            _text_candidate(col, tfidf, lambda a=a: Ridge(alpha=a), "reg"),
        )
        for a in (0.3, 1.0, 3.0)
    ]
    specs += [
        (
            "frozen MiniLM + logistic regression (Labs 1, 4)",
            f"C={c}",
            "untested",
            _vector_candidate(emb, lambda c=c: LogisticRegression(C=c, max_iter=3000), "proba"),
        )
        for c in (0.1, 1.0, 10.0)
    ]
    specs += [
        (
            "frozen MiniLM + ridge on level (Labs 1, 4)",
            f"alpha={a}",
            "untested",
            _vector_candidate(emb, lambda a=a: Ridge(alpha=a), "reg"),
        )
        for a in (0.1, 1.0, 10.0)
    ]
    return specs


def run_grid(frame: pd.DataFrame, col: str, emb: np.ndarray, seeds=range(10)) -> pd.DataFrame:
    """every candidate and configuration on every seed, with validation and test scores"""
    rows = []
    for seed in seeds:
        sp = grouped_split(frame, seed)
        for technique, config, transfers, run in candidate_specs(col, emb, seed):
            out = run(sp)
            for split in SPLITS:
                score, proba = out[split]
                rows.append(
                    {"protocol": col, "seed": seed, "technique": technique, "config": config,
                     "transfers": transfers, "split": split, **_record(sp[split], score, proba)}
                )
    return pd.DataFrame(rows)


def select_on_validation(results: pd.DataFrame) -> pd.DataFrame:
    """test rows of the configuration with the best validation ordering"""
    keys = ["protocol", "seed", "technique"]
    val = results[results["split"] == "val"].copy()
    val["pairs"] = (val["int_above_ele"] + val["adv_above_int"]) / 2
    best = val.sort_values(["exact_order", "pairs"], ascending=False).drop_duplicates(keys)[keys + ["config"]]
    test = results[results["split"] == "test"].merge(best, on=keys + ["config"])
    return test.reset_index(drop=True)


def summarise(grid: pd.DataFrame) -> pd.DataFrame:
    """mean and spread over seeds of the validation-selected configurations"""
    chosen = select_on_validation(grid)
    summary = chosen.groupby(["protocol", "technique"]).agg(
        transfers=("transfers", "first"),
        chosen_config=("config", lambda c: c.value_counts().index[0]),
        exact_order=("exact_order", "mean"),
        exact_sd=("exact_order", "std"),
        int_above_ele=("int_above_ele", "mean"),
        adv_above_int=("adv_above_int", "mean"),
        adv_above_int_sd=("adv_above_int", "std"),
        adv_above_ele=("adv_above_ele", "mean"),
        accuracy=("accuracy", "mean"),
        macro_f1=("macro_f1", "mean"),
    )
    return summary.reset_index().sort_values(["protocol", "exact_order"], ascending=[True, False])


def best_epochs(fine_tuned: pd.DataFrame) -> pd.DataFrame:
    """per seed, the epoch with the best validation ordering"""
    return (
        fine_tuned.sort_values(["seed", "val_exact", "val_accuracy"], ascending=[True, False, False])
        .groupby("seed")
        .head(1)
    )


def nearest_neighbour_accuracy(frame: pd.DataFrame, col: str, train_mask: np.ndarray, test_mask: np.ndarray) -> float:
    """accuracy of the most similar training text as a predictor"""
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(frame.loc[train_mask, col])
    sim = (vec.transform(frame.loc[test_mask, col]) @ vec.transform(frame.loc[train_mask, col]).T).toarray()
    predicted = frame.loc[train_mask, "level_rank"].to_numpy()[sim.argmax(axis=1)]
    return float((predicted == frame.loc[test_mask, "level_rank"].to_numpy()).mean())


def split_leakage(frame: pd.DataFrame, col: str, seeds=range(10)) -> pd.DataFrame:
    """nearest-neighbour accuracy and sibling leakage, for article and random splits"""
    rows = []
    for seed in seeds:
        grouped = grouped_split(frame, seed)
        g_train = np.isin(frame["row"], grouped["train"]["row"]).astype(bool)
        g_test = np.isin(frame["row"], grouped["test"]["row"]).astype(bool)
        perm = np.random.default_rng(seed).permutation(len(frame))
        r_train = np.zeros(len(frame), dtype=bool); r_train[perm[: int(0.6 * len(frame))]] = True
        r_test = np.zeros(len(frame), dtype=bool); r_test[perm[int(0.8 * len(frame)) :]] = True
        for design, (tr, te) in {"article-grouped": (g_train, g_test), "random text": (r_train, r_test)}.items():
            siblings = frame.loc[te, "article_id"].isin(frame.loc[tr, "article_id"]).mean()
            rows.append({"seed": seed, "design": design, "nn1_accuracy": nearest_neighbour_accuracy(frame, col, tr, te),
                         "test_texts_with_sibling_in_train": float(siblings)})
    return pd.DataFrame(rows)


def glossary_coverage(terms: list[str], vocabulary: set[str]) -> dict[str, float]:
    """how well the OneStopEnglish vocabulary covers glossary terms"""
    tokens = [w for term in terms for w in tokenize(term)]
    return {
        "terms": len(terms),
        "token_coverage": float(np.mean([w in vocabulary for w in tokens])),
        "terms_without_known_token": float(np.mean([not any(w in vocabulary for w in tokenize(t)) for t in terms])),
        "tokens_rare_zipf_below_3": float(np.mean([zipf(w) < 3.0 for w in tokens])),
    }


def ose_vocabulary(frame: pd.DataFrame, col: str = "full") -> set[str]:
    """set of tokens in one column of the OneStopEnglish frame"""
    return {w for text in frame[col] for w in tokenize(text)}


def _device() -> str:
    """mps when available, otherwise cpu"""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def finetune_classifier(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    *,
    text_col: str = "equal",
    model_name: str = EMBED_MODEL,
    epochs: int = 5,
    lr: float = 3e-5,
    batch_size: int = 16,
    max_length: int = 384,
) -> pd.DataFrame:
    """fine-tune the classifier, one row of validation and test metrics per epoch"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, local_files_only=True
    ).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()

    def encode(texts) -> dict[str, torch.Tensor]:
        """tokenise a batch and move it to the device"""
        batch = tokenizer(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        return {k: v.to(device) for k, v in batch.items()}

    def predict(frame: pd.DataFrame) -> np.ndarray:
        """class probabilities for every row of a frame"""
        model.eval()
        with torch.no_grad():
            probs = [
                torch.softmax(model(**encode(frame[text_col].values[i : i + 64])).logits, dim=-1).cpu().numpy()
                for i in range(0, len(frame), 64)
            ]
        return np.vstack(probs)

    rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            logits = model(**encode(train[text_col].values[idx])).logits
            loss = loss_fn(logits, torch.tensor(train["level_rank"].values[idx], device=device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        row = {"seed": seed, "epoch": epoch}
        for name, frame in (("val", val), ("test", test)):
            proba = predict(frame)
            metrics = ordering_scores(frame, proba @ np.arange(3))
            row[f"{name}_exact"] = metrics["exact_order"]
            row[f"{name}_int_above_ele"] = metrics["int_above_ele"]
            row[f"{name}_adv_above_int"] = metrics["adv_above_int"]
            row[f"{name}_accuracy"] = float((proba.argmax(axis=1) == frame["level_rank"].values).mean())
            row[f"{name}_macro_f1"] = f1_score(frame["level_rank"], proba.argmax(axis=1), average="macro")
        rows.append(row)
    return pd.DataFrame(rows)
