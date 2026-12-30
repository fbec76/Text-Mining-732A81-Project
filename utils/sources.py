import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode, urlparse

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from storage import RAW_DIR
from text import doc_id, normalize_space


TOPICS = {
    "astronomy": {
        "physorg_categories": [
            "Astronomy & Space",
            "Space Exploration",
            "Solar System",
            "Galaxies & Cosmology",
            "Exoplanets & Astrobiology",
            "Stellar Astronomy",
            "Black Holes",
        ],
        "paper_query": "astro-ph.GA OR astro-ph.CO OR astro-ph.SR OR astro-ph.HE OR astro-ph.IM OR astro-ph.EP",
        "openstax_repo": "osbooks-astronomy",
        "openstax_collection": "astronomy-2e",
    },
    "biology": {
        "physorg_categories": [
            "Biology",
            "Cell & Molecular Biology",
            "Ecology & Conservation",
            "Animals",
            "Marine Biology",
            "Plants",
            "Genetics & Evolution",
        ],
        "paper_query": "physics.bio-ph",
        "openstax_repo": "osbooks-biology-bundle",
        "openstax_collection": "biology-2e",
    },
    "chemistry": {
        "physorg_categories": [
            "Chemistry",
            "Analytical Chemistry",
            "Physical Chemistry",
        ],
        "paper_query": "physics.chem-ph",
        "openstax_repo": "osbooks-chemistry-bundle",
        "openstax_collection": "chemistry-2e",
    },
    "physics": {
        "physorg_categories": [
            "Physics",
            "General Physics",
            "Quantum Physics",
            "Particle & Nuclear Physics",
            "Condensed Matter",
            "Optics & Photonics",
        ],
        "paper_buckets": [
            ("optics", "physics.optics OR physics.app-ph", 12),
            (
                "condensed matter",
                "cond-mat.dis-nn OR cond-mat.mes-hall OR cond-mat.other OR cond-mat.quant-gas OR "
                "cond-mat.soft OR cond-mat.stat-mech OR cond-mat.str-el OR cond-mat.supr-con",
                9,
            ),
            ("quantum", "quant-ph", 7),
            (
                "particle and nuclear",
                "hep-ex OR hep-ph OR hep-th OR hep-lat OR nucl-ex OR nucl-th",
                7,
            ),
            (
                "general",
                "gr-qc OR physics.gen-ph OR physics.atom-ph OR physics.class-ph OR physics.comp-ph OR "
                "physics.acc-ph OR physics.ins-det OR physics.flu-dyn OR physics.plasm-ph OR "
                "physics.atm-clus",
                5,
            ),
        ],
        "openstax_repo": "osbooks-college-physics-bundle",
        "openstax_collection": "college-physics-2e",
    },
}

HISTORY_YEARS = tuple(range(2007, 2027))
ARXIV_PER_YEAR = 40
PHYSORG_DAYS_PER_YEAR = 40
POP_PER_YEAR = 40
PHYSORG_MIN_INTERVAL = 2.0
SAMPLE_SEED = 42
_last_request: dict[str, float] = {}
RATE_LIMITED = {429, 503}
REPO_ZIP = "https://codeload.github.com/nishkalavallabhi/OneStopEnglishCorpus/zip/refs/heads/master"
LEVELS = {"Ele-Txt": ("ele", 0), "Int-Txt": ("int", 1), "Adv-Txt": ("adv", 2)}
COL = "{http://cnx.rice.edu/collxml}"
MD = "{http://cnx.rice.edu/mdml}"
SKIP_IN_BODY = {"metadata", "glossary", "equation", "figure", "table", "media"}
MAX_INTEXT_WORDS = 4
API = "https://api.datacite.org/dois"
PAGE = 200
MIN_INTERVAL = 1.0
CATEGORY = re.compile(r"\(([a-z\-]+(?:\.[A-Za-z\-]+)?)\)")
ARTICLE_URL = re.compile(r"^https://phys\.org/news/(\d{4})-(\d{2})-[^#?]+\.html$")
ARCHIVE_END = date(2026, 11, 30)
SECTION_LINK = re.compile(r'href="https://phys\.org/([a-z-]+-news)(?:/([a-z-]+))?/"')
NOT_A_SECTION = {"latest-news", "unread-news", "weekly-news"}


def fetch_cached(
    url: str, path: Path, *, min_interval: float = 1.0, refresh: bool = False
) -> bytes:
    """body of url, read from path when it was downloaded before"""
    if path.exists() and not refresh:
        return path.read_bytes()
    _throttle(url, min_interval)
    body = _get_with_retries(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def _throttle(url: str, min_interval: float) -> None:
    """wait until min_interval seconds have passed since the last request to this host"""
    host = urlparse(url).netloc
    elapsed = time.monotonic() - _last_request.get(host, float("-inf"))
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed)
    _last_request[host] = time.monotonic()


def _get_with_retries(url: str, retries: int = 6, timeout: float = 60.0) -> bytes:
    """get url and retry with growing waits; a 404 gives empty bytes"""
    for attempt in range(retries):
        try:
            response = requests.get(
                url, headers={"User-Agent": "Mozilla/5.0 (Macintosh)"}, timeout=timeout
            )
            if response.status_code == 404:
                return b""
            if response.status_code in RATE_LIMITED and attempt < retries - 1:
                time.sleep(min(30 * 2**attempt, 480))
                continue
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def load_onestop() -> pd.DataFrame:
    """the three OneStopEnglish levels of each article as one table"""
    zip_path = RAW_DIR / "onestop" / "OneStopEnglishCorpus.zip"
    fetch_cached(REPO_ZIP, zip_path, min_interval=0)

    rows: list[dict] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if (
                len(parts) != 4
                or parts[1] != "Texts-SeparatedByReadingLevel"
                or parts[2] not in LEVELS
            ):
                continue
            if not name.endswith(".txt"):
                continue
            level, rank = LEVELS[parts[2]]
            article = parts[3][: -len(f"-{level}.txt")]
            rows.append(
                {
                    "article_id": article,
                    "level": level,
                    "level_rank": rank,
                    "text": zf.read(name).decode("utf-8", errors="replace"),
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["article_id", "level_rank"])
        .reset_index(drop=True)
    )


def local(tag: str) -> str:
    """tag name without its namespace"""
    return tag.rsplit("}", 1)[-1]


def download_repo(repo: str) -> Path:
    """download an OpenStax repository zip and return its path"""
    url = f"https://codeload.github.com/openstax/{repo}/zip/refs/heads/main"
    path = RAW_DIR / "openstax" / f"{repo}.zip"
    fetch_cached(url, path, min_interval=0)
    return path


def toc_modules(collection_xml: bytes) -> list[dict]:
    """modules of a collection in book order, with the chapter each belongs to"""
    root = ET.fromstring(collection_xml)
    rows: list[dict] = []
    chapter_idx = 0
    for child in root.find(f"{COL}content"):
        if child.tag == f"{COL}module":
            rows.append(
                {
                    "chapter_idx": 0,
                    "chapter": "Front matter",
                    "module_id": child.get("document"),
                }
            )
        elif child.tag == f"{COL}subcollection":
            chapter_idx += 1
            chapter = normalize_space(child.findtext(f"{MD}title", default=""))
            for module in child.iter(f"{COL}module"):
                rows.append(
                    {
                        "chapter_idx": chapter_idx,
                        "chapter": chapter,
                        "module_id": module.get("document"),
                    }
                )
    return rows


def _body_text(elem: ET.Element) -> list[str]:
    """text of an element without metadata, glossary, equations, figures and tables"""
    if local(elem.tag) in SKIP_IN_BODY:
        return []
    parts = [elem.text or ""]
    for child in elem:
        parts.extend(_body_text(child))
        parts.append(child.tail or "")
    return parts


def _intext_terms(elem: ET.Element) -> list[str]:
    """texts of the term tags in the body of an element"""
    if local(elem.tag) in {"metadata", "glossary"}:
        return []
    found = []
    if local(elem.tag) == "term":
        found.append(normalize_space("".join(elem.itertext())))
    for child in elem:
        found.extend(_intext_terms(child))
    return found


def parse_module(cnxml: bytes) -> dict:
    """title, text, glossary and in-text terms of one module"""
    root = ET.fromstring(cnxml)
    title = next(
        (
            normalize_space("".join(e.itertext()))
            for e in root
            if local(e.tag) == "title"
        ),
        "",
    )
    content = next((e for e in root if local(e.tag) == "content"), root)
    body = normalize_space(" ".join(_body_text(content)))

    glossary: list[tuple[str, str]] = []
    for gloss in (e for e in root.iter() if local(e.tag) == "glossary"):
        for definition in (d for d in gloss if local(d.tag) == "definition"):
            term = next((c for c in definition if local(c.tag) == "term"), None)
            meaning = next((c for c in definition if local(c.tag) == "meaning"), None)
            if term is not None and meaning is not None:
                glossary.append(
                    (
                        normalize_space("".join(term.itertext())),
                        normalize_space("".join(meaning.itertext())),
                    )
                )
    intext = [
        t for t in _intext_terms(content) if t and len(t.split()) <= MAX_INTEXT_WORDS
    ]
    return {"title": title, "text": body, "glossary": glossary, "intext_terms": intext}


def load_book(repo: str, collection_slug: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """sections and glossary of one book"""
    zip_path = download_repo(repo)
    sections: list[dict] = []
    glossary: list[dict] = []
    intext: list[dict] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        prefix = zf.namelist()[0].split("/")[0]
        toc = toc_modules(
            zf.read(f"{prefix}/collections/{collection_slug}.collection.xml")
        )
        for row in toc:
            path = f"{prefix}/modules/{row['module_id']}/index.cnxml"
            if path not in names:
                continue
            module = parse_module(zf.read(path))
            sections.append(
                {
                    "doc_id": doc_id("book", row["module_id"]),
                    "layer": "book",
                    "source_id": row["module_id"],
                    "chapter_idx": row["chapter_idx"],
                    "chapter": row["chapter"],
                    "title": module["title"],
                    "text": module["text"],
                }
            )
            for term, meaning in module["glossary"]:
                glossary.append(
                    {
                        "term": term,
                        "meaning": meaning,
                        "module_id": row["module_id"],
                        "chapter_idx": row["chapter_idx"],
                    }
                )
            for term in module["intext_terms"]:
                intext.append(
                    {
                        "term": term,
                        "meaning": "",
                        "module_id": row["module_id"],
                        "chapter_idx": row["chapter_idx"],
                    }
                )

    gloss_df = pd.DataFrame(glossary)
    if gloss_df.empty and intext:
        gloss_df = (
            pd.DataFrame(intext)
            .drop_duplicates("term", keep="first")
            .reset_index(drop=True)
        )
    return pd.DataFrame(sections), gloss_df


def build_url(query: str, year: int, page_size: int = PAGE) -> str:
    """DataCite search url for one query and publication year"""
    params = {
        "provider-id": "arxiv",
        "query": f"({query}) AND publicationYear:{year}",
        "sort": "-created",
        "page[size]": page_size,
    }
    return f"{API}?{urlencode(params)}"


def arxiv_id(doi: str) -> str:
    """arXiv id from a DataCite DOI"""
    return re.sub(r"^10\.48550/arxiv\.", "", doi, flags=re.IGNORECASE)


def abstract_of(attributes: dict) -> str:
    """abstract of a DataCite record, or an empty string"""
    for item in attributes.get("descriptions") or []:
        if (
            item.get("descriptionType") == "Abstract"
            and (item.get("description") or "").strip()
        ):
            return item["description"]
    return ""


def parse_records(body: bytes) -> list[dict]:
    """records with an abstract from one DataCite page"""
    if not body:
        return []
    rows = []
    for record in json.loads(body).get("data", []):
        attributes = record["attributes"]
        text = abstract_of(attributes)
        if not text:
            continue
        titles = attributes.get("titles") or [{}]
        subjects = " ".join(
            s.get("subject", "") for s in attributes.get("subjects") or []
        )
        rows.append(
            {
                "arxiv_id": arxiv_id(record["id"]),
                "title": normalize_space(titles[0].get("title", "")),
                "text": normalize_space(text),
                "published": (attributes.get("created") or "")[:10],
                "year": int(attributes["publicationYear"]),
                "categories": " ".join(CATEGORY.findall(subjects)),
            }
        )
    return rows


def fetch_datacite_years(
    query: str,
    years=HISTORY_YEARS,
    per_year: int = ARXIV_PER_YEAR,
    seed: int = SAMPLE_SEED,
) -> pd.DataFrame:
    """sample of records per year for one query, one cached request per year"""
    slug = hashlib.sha1(query.encode("utf-8")).hexdigest()[:12]
    rng = np.random.default_rng(seed)
    frames = []
    for year in years:
        body = fetch_cached(
            build_url(query, year),
            RAW_DIR / "datacite" / slug / f"{year}.json",
            min_interval=MIN_INTERVAL,
        )
        rows = parse_records(body)
        if len(rows) > per_year:
            picked = rng.choice(len(rows), size=per_year, replace=False)
            rows = [rows[i] for i in sorted(picked)]
        frames.append(pd.DataFrame(rows).assign(query_year=year))

    df = pd.concat(frames, ignore_index=True).drop_duplicates("arxiv_id")
    df = df.assign(
        doc_id=[doc_id("paper", a) for a in df["arxiv_id"]],
        layer="paper",
        source_id=df["arxiv_id"],
    )
    return df.reset_index(drop=True)[
        [
            "doc_id",
            "layer",
            "source_id",
            "title",
            "text",
            "published",
            "year",
            "categories",
        ]
    ]


def fetch_paper_layer(cfg: dict) -> pd.DataFrame:
    """paper layer of one topic, one sample per query bucket"""
    buckets = cfg.get("paper_buckets") or [("all", cfg["paper_query"], ARXIV_PER_YEAR)]
    if sum(n for _, _, n in buckets) != ARXIV_PER_YEAR:
        raise ValueError(f"paper buckets must sum to ARXIV_PER_YEAR={ARXIV_PER_YEAR}")
    frames = [fetch_datacite_years(query, per_year=n) for _, query, n in buckets]
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("doc_id")
        .reset_index(drop=True)
    )


def parse_category_page(html: str) -> list[dict]:
    """one record per article link on an archive page"""
    soup = BeautifulSoup(html, "html.parser")

    cards: dict[str, dict[str, str | None]] = {}
    for card in soup.select("article.sorted-article"):
        link, para = card.select_one("a.news-link"), card.select_one("p.pr-1")
        label = card.select_one(".article__info-item.mr-auto p")
        if link:
            url = link["href"].split("#")[0]
            cards[url] = {
                "summary": normalize_space(para.get_text()) if para else "",
                "category": normalize_space(label.get_text()) if label else None,
            }

    titles: dict[str, str] = {}
    for anchor in soup.find_all("a", href=True):
        url = anchor["href"].split("#")[0]
        if ARTICLE_URL.match(url):
            title = normalize_space(anchor.get_text())
            if len(title) > len(titles.get(url, "")):
                titles[url] = title

    records = []
    for url, title in titles.items():
        year, month = ARTICLE_URL.match(url).groups()
        card = cards.get(url, {})
        records.append(
            {
                "url": url,
                "title": title,
                "summary": card.get("summary", ""),
                "category": card.get("category"),
                "year": int(year),
                "month": int(month),
            }
        )
    return records


def sample_archive_days(
    years=HISTORY_YEARS, per_year: int = PHYSORG_DAYS_PER_YEAR, seed: int = SAMPLE_SEED
) -> list[date]:
    """random archive days per year, reproducible through the seed"""
    rng = np.random.default_rng(seed)
    days: list[date] = []
    for year in years:
        first = date(year, 1, 1)
        last = min(date(year, 12, 31), ARCHIVE_END)
        span = [first + timedelta(days=i) for i in range((last - first).days + 1)]
        picked = rng.permutation(len(span))[:per_year]
        days += [span[i] for i in sorted(picked)]
    return days


def fetch_archive(days: list[date]) -> pd.DataFrame:
    """articles of the given archive days, one request per day"""
    rows: list[dict] = []
    for day in days:
        url = f"https://phys.org/archive/{day.day}-{day.month:02d}-{day.year}/"
        body = fetch_cached(
            url,
            RAW_DIR / "physorg" / "archive" / f"{day.isoformat()}.html",
            min_interval=PHYSORG_MIN_INTERVAL,
        )
        for row in parse_category_page(body.decode("utf-8", errors="replace")):
            rows.append(
                {
                    **row,
                    "archive_day": day.isoformat(),
                    "doc_id": doc_id("pop", row["url"]),
                    "layer": "pop",
                    "source_id": row["url"],
                    "text": (row["title"] + ". " + row["summary"]).strip(),
                }
            )
    return pd.DataFrame(rows).drop_duplicates("url").reset_index(drop=True)


def select_pop(
    archive: pd.DataFrame,
    categories: list[str],
    per_year: int = POP_PER_YEAR,
    seed: int = SAMPLE_SEED,
) -> pd.DataFrame:
    """pop-science articles of one topic, at most per_year per year"""
    pool = archive[archive["category"].isin(categories)].drop_duplicates("url")
    rng = np.random.default_rng(seed)
    kept = []
    for _, group in pool.groupby("year"):
        if len(group) > per_year:
            group = group.iloc[
                np.sort(rng.choice(len(group), size=per_year, replace=False))
            ]
        kept.append(group)
    if not kept:
        return pool.iloc[0:0][
            [
                "doc_id",
                "layer",
                "source_id",
                "title",
                "summary",
                "text",
                "category",
                "year",
                "month",
            ]
        ]
    out = pd.concat(kept, ignore_index=True)
    return out[
        [
            "doc_id",
            "layer",
            "source_id",
            "title",
            "summary",
            "text",
            "category",
            "year",
            "month",
        ]
    ]


def article_section(html: str) -> tuple[str | None, str | None]:
    """top-level and sub-section slugs of an article page"""
    for top, sub in SECTION_LINK.findall(html):
        if top not in NOT_A_SECTION:
            return top, sub or None
    return None, None
