import functools
import hashlib
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from statsmodels.miscmodels.ordinal_model import OrderedModel

from storage import CACHE_DIR
from text import lexical_features, tokenize, zipf

SEED = 42
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class LinearScore:
    """standardised features with one weight each"""
    features: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]

    def latent(self, frame: pd.DataFrame) -> np.ndarray:
        """linear score of a frame, higher means harder"""
        x = frame[list(self.features)].to_numpy(float)
        z = (x - np.array(self.mean)) / np.array(self.scale)
        return z @ np.array(self.coef)

    def to_dict(self) -> dict:
        """fields as a plain dict"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LinearScore":
        """rebuild the model from a plain dict"""
        return cls(**{k: tuple(v) for k, v in data.items()})


@dataclass(frozen=True)
class OrderedLogit(LinearScore):
    """ordered logit, the linear score plus the cut points between the levels"""
    cutpoints: tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, data: dict) -> "OrderedLogit":
        """rebuild the model from a plain dict"""
        return cls(**{k: tuple(v) for k, v in data.items()})


def _standardise(frame: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """centre and scale the features, leaving constant columns unscaled"""
    x = frame[features].to_numpy(float)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    return (x - mean) / scale, mean, scale


def fit_ordered_logit(frame: pd.DataFrame, features: list[str], level_col: str = "level_rank") -> OrderedLogit:
    """fit an ordered logit on standardised features"""
    z, mean, scale = _standardise(frame, features)
    endog = pd.Categorical(frame[level_col].to_numpy(), ordered=True)
    model = OrderedModel(endog, z, distr="logit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(method="bfgs", disp=False, maxiter=1000)
    k = len(features)
    cutpoints = np.asarray(model.transform_threshold_params(result.params)).ravel()[1:-1]
    return OrderedLogit(
        features=tuple(features),
        mean=tuple(mean),
        scale=tuple(scale),
        coef=tuple(result.params[:k]),
        cutpoints=tuple(cutpoints),
    )


def fit_linear_score(frame: pd.DataFrame, features: list[str], level_col: str = "level_rank") -> LinearScore:
    """least squares baseline that treats the levels as numbers"""
    z, mean, scale = _standardise(frame, features)
    reg = LinearRegression().fit(z, frame[level_col].to_numpy(float))
    return LinearScore(tuple(features), tuple(mean), tuple(scale), tuple(reg.coef_))


def leave_one_article_out(
    frame: pd.DataFrame,
    features: list[str],
    fit=fit_ordered_logit,
    article_col: str = "article_id",
    level_col: str = "level_rank",
) -> pd.DataFrame:
    """score each held-out article with a model fitted on the other articles"""
    rows = []
    for article, held in frame.groupby(article_col):
        model = fit(frame[frame[article_col] != article], features, level_col=level_col)
        latent = pd.Series(model.latent(held), index=held[level_col].to_numpy())
        rows.append(
            {
                "article_id": article,
                "s_ele": latent[0],
                "s_int": latent[1],
                "s_adv": latent[2],
            }
        )
    return pd.DataFrame(rows)


def ordering_metrics(scores: pd.DataFrame) -> dict[str, float]:
    """exact ordering and pairwise accuracies, as shares of articles"""
    s0, s1, s2 = scores["s_ele"], scores["s_int"], scores["s_adv"]
    return {
        "n_articles": int(len(scores)),
        "exact_order": float(((s0 < s1) & (s1 < s2)).mean()),
        "int_above_ele": float((s1 > s0).mean()),
        "adv_above_int": float((s2 > s1).mean()),
        "adv_above_ele": float((s2 > s0).mean()),
    }


def sigmoid(x):
    """logistic function"""
    return 1.0 / (1.0 + np.exp(-x))


class WordScorer:
    """word-level features in an ordered logit"""
    name = "A word-level"

    def __init__(self, ose: pd.DataFrame, text_col: str = "equal"):
        """fit the ordered logit on the features of the texts"""
        feats = pd.DataFrame([lexical_features(t) for t in ose[text_col]], index=ose.index)
        frame = pd.concat([ose[["level_rank"]], feats], axis=1)
        self.model = fit_ordered_logit(frame, ["mean_token_len", "rare_ratio"])

    def lexical(self, terms: pd.Series) -> pd.Series:
        """signal in [0, 1] for each term"""
        feats = pd.DataFrame([lexical_features(t) for t in terms], index=terms.index)
        return pd.Series(sigmoid(self.model.latent(feats)), index=terms.index)


class TfidfScorer:
    """per-word weights from a ridge regression on tf-idf"""
    name = "B per-word weights"

    def __init__(self, ose: pd.DataFrame, text_col: str = "equal", alpha: float = 0.3):
        """fit the tf-idf vectoriser and the ridge model, with a Zipf fallback for unseen words"""
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, min_df=2, sublinear_tf=True)
        X = self.vec.fit_transform(ose[text_col])
        ridge = Ridge(alpha=alpha).fit(X, ose["level_rank"])
        vocab = self.vec.get_feature_names_out()
        self.weights = dict(zip(vocab, ridge.coef_))
        self.mu, self.sd = float(ridge.coef_.mean()), float(ridge.coef_.std())
        zipf_vocab = np.array([zipf(w) for w in vocab]).reshape(-1, 1)
        self.fallback = LinearRegression().fit(zipf_vocab, ridge.coef_)

    def word_weight(self, token: str) -> float:
        """weight of one word, or the Zipf fallback for words the corpus has no weight for"""
        if token in self.weights:
            return self.weights[token]
        return float(self.fallback.predict([[zipf(token)]])[0])

    def known_share(self, terms: pd.Series) -> float:
        """share of terms with at least one word the vocabulary knows"""
        return float(np.mean([any(w in self.weights for w in tokenize(t)) for t in terms]))

    def lexical(self, terms: pd.Series) -> pd.Series:
        """signal in [0, 1] from the mean weight of each term's words"""
        raw = []
        for text in terms:
            words = tokenize(text)
            raw.append(np.mean([self.word_weight(w) for w in words]) if words else np.nan)
        z = (np.array(raw) - self.mu) / self.sd
        return pd.Series(sigmoid(z), index=terms.index)


def train_classifier(ose: pd.DataFrame, text_col: str = "equal", seed: int = 0, epochs: int = 5,
                     model_name: str = EMBED_MODEL, lr: float = 3e-5, batch_size: int = 16, max_length: int = 384):
    """fine-tune a three-class MiniLM classifier on all texts"""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, local_files_only=True
    ).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    texts, labels = ose[text_col].to_numpy(), ose["level_rank"].to_numpy()

    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(texts))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = tokenizer(
                list(texts[idx]), truncation=True, max_length=max_length, padding=True, return_tensors="pt"
            ).to(device)
            loss = loss_fn(model(**batch).logits, torch.tensor(labels[idx], device=device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    model.eval()
    return model, tokenizer


def predict_proba(model, tokenizer, texts: list[str], max_length: int = 384) -> np.ndarray:
    """class probabilities for a list of texts"""
    import torch

    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = tokenizer(
                texts[start : start + 64],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            out.append(torch.softmax(model(**batch).logits, dim=-1).cpu().numpy())
    return np.vstack(out)


class BertScorer:
    """fine-tuned classifier applied to term strings"""
    name = "C fine-tuned MiniLM"

    def __init__(self, ose: pd.DataFrame, text_col: str = "equal", seed: int = 0, epochs: int = 5):
        """train the classifier on the texts"""
        self.model, self.tokenizer = train_classifier(ose, text_col=text_col, seed=seed, epochs=epochs)

    def lexical(self, terms: pd.Series) -> pd.Series:
        """expected level of each term, divided by two"""
        proba = predict_proba(self.model, self.tokenizer, terms.tolist())
        return pd.Series(proba @ np.array([0.0, 1.0, 2.0]) / 2.0, index=terms.index)


@functools.lru_cache(maxsize=1)
def load_model(model_name: str = EMBED_MODEL):
    """sentence-transformers model, downloaded only when it is not cached"""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name)


def encode_cached(
    texts: list[str], name: str, model_name: str = EMBED_MODEL, *, refresh: bool = False
) -> np.ndarray:
    """normalised embeddings, cached on disk by model and texts"""
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    for text in texts:
        digest.update(text.encode("utf-8") + b"\x00")
    path = CACHE_DIR / f"emb-{name}-{digest.hexdigest()[:16]}.npy"

    if path.exists() and not refresh:
        print(f"[cache] hit {path.name}")
        return np.load(path)
    print(f"[cache] miss {path.name}, encoding {len(texts)} texts")
    vectors = load_model(model_name).encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def reduce_2d(vectors: np.ndarray) -> tuple[np.ndarray, float]:
    """two principal components and the share of variance they keep"""
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(vectors)
    return coords, float(pca.explained_variance_ratio_.sum())


def kmeans_labels(vectors: np.ndarray, k: int = 3) -> np.ndarray:
    """k-means cluster labels"""
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(vectors)


def layer_silhouette(vectors: np.ndarray, layers: np.ndarray) -> float:
    """cosine silhouette of the layer labels, near 0 when the layers overlap"""
    return float(silhouette_score(vectors, layers, metric="cosine"))


def layer_classifier_accuracy(vectors: np.ndarray, layers: np.ndarray, folds: int = 5) -> dict[str, float]:
    """cross-validated accuracy of predicting the layer, against the majority baseline"""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(LogisticRegression(max_iter=2000), vectors, layers, cv=cv)
    _, counts = np.unique(layers, return_counts=True)
    return {"cv_accuracy": float(scores.mean()), "majority_baseline": float(counts.max() / counts.sum())}
