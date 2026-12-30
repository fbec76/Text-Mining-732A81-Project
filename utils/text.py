import functools
import hashlib
import re
from collections import Counter
from functools import lru_cache

import pandas as pd
from spacy.lang.en.stop_words import STOP_WORDS
from wordfreq import zipf_frequency

WORD_RE = re.compile(r"[a-z]+(?:[-'][a-z]+)*")
RARE_ZIPF = 3.5
FEATURES = ("mean_token_len", "rare_ratio")
SPACY_MODEL = "en_core_web_md"

DROP_LEADING = frozenset(
    "a an the this that these those its their his her our your my some such each every "
    "many several various other another both all".split()
)

ACRONYM_OR_NUMBER = re.compile(r"[A-Z]{2,}|\d")


def normalize_space(text: str) -> str:
    """collapse runs of whitespace into single spaces"""
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """lowercase word tokens, with hyphens and apostrophes kept inside a word"""
    return WORD_RE.findall(text.lower())


@lru_cache(maxsize=None)
def fold_plural(token: str) -> str:
    """map simple plurals onto the singular"""
    if len(token) <= 3 or token.endswith("ss"):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "xes", "sses")):
        return token[:-2]
    if token.endswith("s"):
        return token[:-1]
    return token


def term_key(text: str) -> str:
    """canonical key of a term: folded tokens joined by single spaces"""
    return " ".join(fold_plural(t) for t in tokenize(text))


def ngram_counts(text: str, lengths: tuple[int, ...] = (1, 2, 3)) -> Counter:
    """counts of folded n-grams for each length"""
    keys = [fold_plural(t) for t in tokenize(text)]
    counts: Counter = Counter()
    for n in lengths:
        counts.update(" ".join(keys[i : i + n]) for i in range(len(keys) - n + 1))
    return counts


def is_english(text: str, min_stopword_ratio: float) -> bool:
    """rough language check, the share of English stop words among the tokens"""
    tokens = tokenize(text)
    if not tokens:
        return False
    return sum(t in STOP_WORDS for t in tokens) / len(tokens) >= min_stopword_ratio


def doc_id(layer: str, key: str) -> str:
    """stable document id from the layer and a source key"""
    return f"{layer}-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]


@lru_cache(maxsize=None)
def zipf(word: str) -> float:
    """Zipf frequency of a word in English"""
    return zipf_frequency(word, "en")


def mean_token_length(tokens: list[str]) -> float:
    """mean length of the tokens, 0 when there are none"""
    return sum(len(t) for t in tokens) / len(tokens) if tokens else 0.0


def rare_ratio(tokens: list[str], threshold: float = RARE_ZIPF) -> float:
    """share of tokens whose Zipf frequency is below the threshold"""
    if not tokens:
        return 0.0
    return sum(zipf(t) < threshold for t in tokens) / len(tokens)


def lexical_features(text: str, threshold: float = RARE_ZIPF) -> dict[str, float]:
    """mean token length and rare-word ratio of a text"""
    tokens = tokenize(text)
    return {"mean_token_len": mean_token_length(tokens), "rare_ratio": rare_ratio(tokens, threshold)}


@functools.lru_cache(maxsize=1)
def load_nlp():
    """spaCy model, loaded once and without the named entity component"""
    import spacy

    return spacy.load(SPACY_MODEL, exclude=["ner"])


def clean_chunk(text: str) -> str | None:
    """noun chunk as one to three lowercase words, or None when it is not a term"""
    if ACRONYM_OR_NUMBER.search(text):
        return None
    tokens = tokenize(text)
    while tokens and tokens[0] in DROP_LEADING:
        tokens = tokens[1:]
    if not 1 <= len(tokens) <= 3 or all(t in STOP_WORDS for t in tokens):
        return None
    if any(len(t) < 2 for t in tokens):
        return None
    return " ".join(tokens)


def extract_chunks(docs: pd.DataFrame) -> pd.DataFrame:
    """candidate terms of each document, each counted once per document"""
    nlp = load_nlp()
    pairs: list[tuple[str, str]] = []
    for doc_id, parsed in zip(docs["doc_id"], nlp.pipe(docs["text"].tolist(), batch_size=32)):
        terms = {clean_chunk(chunk.text) for chunk in parsed.noun_chunks}
        pairs.extend((doc_id, term) for term in terms if term)
    return pd.DataFrame(pairs, columns=["doc_id", "term"])


def build_inventory(
    chunks: pd.DataFrame, glossary: pd.DataFrame, min_doc_freq: int, stoplist: tuple[str, ...] = ()
) -> pd.DataFrame:
    """glossary terms plus candidates found in at least min_doc_freq documents"""
    chunks = chunks.assign(key=chunks["term"].map(term_key))
    doc_freq = chunks.groupby("key")["doc_id"].nunique()
    stop = {fold_plural(w) for w in stoplist}
    frequent = [k for k in doc_freq[doc_freq >= min_doc_freq].index if not all(w in stop for w in k.split())]
    doc_freq = doc_freq[frequent]
    surface = (
        chunks.groupby(["key", "term"]).size().reset_index(name="n")
        .sort_values("n", ascending=False).drop_duplicates("key").set_index("key")["term"]
    )

    gloss_keys = glossary["term"].map(term_key)
    gloss = pd.Series(glossary["term"].to_numpy(), index=gloss_keys.to_numpy())
    gloss = gloss[~gloss.index.duplicated()]

    keys = sorted(set(doc_freq[doc_freq >= min_doc_freq].index) | set(gloss.index))
    rows = [
        {
            "key": key,
            "term": gloss[key] if key in gloss.index else surface[key],
            "in_glossary": key in gloss.index,
            "candidate_docs": int(doc_freq.get(key, 0)),
        }
        for key in keys
    ]
    return pd.DataFrame(rows)


def count_occurrences(docs: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    """one row per inventory term and document where the term occurs"""
    wanted = set(inventory["key"])
    lengths = tuple(sorted({key.count(" ") + 1 for key in wanted}))
    rows: list[tuple[str, str, int]] = []
    for doc_id, text in zip(docs["doc_id"], docs["text"]):
        keys = [fold_plural(t) for t in tokenize(text)]
        counts: Counter = Counter()
        for n in lengths:
            counts.update(" ".join(keys[i : i + n]) for i in range(len(keys) - n + 1))
        rows.extend((key, doc_id, n) for key, n in counts.items() if key in wanted)

    occ = pd.DataFrame(rows, columns=["key", "doc_id", "count"])
    meta = docs[["doc_id", "layer", "year", "period", "chapter_idx"]]
    return occ.merge(meta, on="doc_id", how="left")
