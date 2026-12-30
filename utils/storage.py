import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
CACHE_DIR = PROJECT_DIR / "data" / "cache"
RESULTS_DIR = PROJECT_DIR / "results"
TABLE_DIR = RESULTS_DIR / "tables"


def make_key(params: dict[str, Any]) -> str:
    """hash of json-serialisable parameters, used in cache file names"""
    blob = json.dumps(params, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def frame_key(df: pd.DataFrame) -> str:
    """hash of a dataframe's content, so downstream caches see upstream changes"""
    blob = df.to_json(orient="split", default_handler=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def save_interim(df: pd.DataFrame, name: str) -> Path:
    """write a named table to data/interim"""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    path = INTERIM_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_interim(name: str) -> pd.DataFrame:
    """read a named table from data/interim"""
    return pd.read_parquet(INTERIM_DIR / f"{name}.parquet")


def get_or_build(name: str, build: Callable[[], pd.DataFrame], *, refresh: bool = False) -> pd.DataFrame:
    """reuse the saved table, or build and save it when it is missing or refresh is set"""
    path = INTERIM_DIR / f"{name}.parquet"
    if path.exists() and not refresh:
        print(f"[interim] reuse {path.name}")
        return pd.read_parquet(path)
    df = build()
    save_interim(df, name)
    print(f"[interim] built {path.name}: {len(df)} rows")
    return df


def cached_frame(
    name: str, params: dict[str, Any], build: Callable[[], pd.DataFrame], *, refresh: bool = False
) -> pd.DataFrame:
    """cached dataframe, keyed by the hash of its parameters"""
    path = CACHE_DIR / f"{name}-{make_key(params)}.parquet"
    if path.exists() and not refresh:
        print(f"[cache] hit {path.name}")
        return pd.read_parquet(path)
    print(f"[cache] miss {path.name}, computing")
    df = build()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def cached_json(
    name: str, params: dict[str, Any], build: Callable[[], dict[str, Any]], *, refresh: bool = False
) -> dict[str, Any]:
    """cached dict stored as json, keyed by the hash of its parameters"""
    path = CACHE_DIR / f"{name}-{make_key(params)}.json"
    if path.exists() and not refresh:
        print(f"[cache] hit {path.name}")
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"[cache] miss {path.name}, computing")
    value = build()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=float), encoding="utf-8")
    return value


def cached_array(
    name: str, params: dict[str, Any], build: Callable[[], np.ndarray], *, refresh: bool = False
) -> np.ndarray:
    """cached numpy array, keyed by the hash of its parameters"""
    path = CACHE_DIR / f"{name}-{make_key(params)}.npy"
    if path.exists() and not refresh:
        print(f"[cache] hit {path.name}")
        return np.load(path)
    print(f"[cache] miss {path.name}, computing")
    arr = build()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr
