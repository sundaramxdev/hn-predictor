"""Shared code: feature building, leak-free history, calibration helpers."""
import re
import numpy as np
import pandas as pd
from urllib.parse import urlparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUM = ["is_show", "is_ask", "has_url", "title_len", "word_count", "has_number", "has_question",
       "has_colon", "has_year_paren", "has_brackets", "starts_how_why_what", "caps_ratio",
       "is_weekend", "author_n", "author_rate", "domain_n", "domain_rate"]
CAT = ["domain", "hour", "day_of_week"]
FEATURES = NUM + CAT + ["title"]
SMOOTH_M = 10          # smoothing: history acts like 10 "average" stories


def load_features(path="features.csv"):
    df = pd.read_csv(path)
    df["created"] = pd.to_datetime(df["created"], utc=True)
    df["domain"] = df["domain"].fillna("")
    df = df.sort_values("created").reset_index(drop=True)
    df["ts"] = (df["created"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return df


def lagged_history(df, key, lag_hours=48):
    """For each story: how many earlier stories (posted >= lag_hours before) share the key, and how many were hits."""
    n_prior, h_prior = np.zeros(len(df)), np.zeros(len(df))
    ts, hit = df["ts"].to_numpy(), df["hit"].to_numpy()
    for _, idx in df.groupby(key).indices.items():
        t, h = ts[idx], hit[idx]
        cum = np.concatenate([[0], np.cumsum(h)])
        pos = np.searchsorted(t, t - lag_hours * 3600, side="right")
        n_prior[idx], h_prior[idx] = pos, cum[pos]
    return n_prior, h_prior


def add_history(df, base):
    for key in ["author", "domain"]:
        n, h = lagged_history(df, key)
        df[f"{key}_n"] = np.log1p(n)
        df[f"{key}_rate"] = (h + SMOOTH_M * base) / (n + SMOOTH_M)
    # text posts have no domain: neutral history (matches what the scorer uses)
    no_dom = df["domain"] == ""
    df.loc[no_dom, "domain_rate"] = base
    df.loc[no_dom, "domain_n"] = 0.0
    return df


def build_pre():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True), "title"),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT),
    ])


def _history(tbl, key, base):
    h, n = (tbl.loc[key, "sum"], tbl.loc[key, "count"]) if key in tbl.index else (0, 0)
    return np.log1p(n), (h + SMOOTH_M * base) / (n + SMOOTH_M)


def make_row(title, url, author, hour, day_of_week, bundle):
    """One story -> one feature row. hour / day_of_week are UTC (Monday = 0)."""
    base = bundle["base"]
    domain = urlparse(url).netloc.removeprefix("www.") if url else ""
    d_n, d_rate = _history(bundle["dom_tbl"], domain, base) if domain else (0.0, base)
    a_n, a_rate = _history(bundle["aut_tbl"], author, base)
    return {
        "is_show": int(title.startswith("Show HN")), "is_ask": int(title.startswith("Ask HN")),
        "has_url": int(bool(url)), "title_len": len(title), "word_count": len(title.split()),
        "has_number": int(bool(re.search(r"\d", title))), "has_question": int("?" in title),
        "has_colon": int(":" in title),
        "has_year_paren": int(bool(re.search(r"\((?:19|20)\d{2}\)", title))),
        "has_brackets": int(bool(re.search(r"\[[^\]]+\]", title))),
        "starts_how_why_what": int(bool(re.match(r"(how|why|what)\b", title.lower()))),
        "caps_ratio": sum(c.isupper() for c in title) / max(len(title), 1),
        "is_weekend": int(day_of_week >= 5), "author_n": a_n, "author_rate": a_rate,
        "domain_n": d_n, "domain_rate": d_rate,
        "domain": domain, "hour": hour, "day_of_week": day_of_week, "title": title,
    }


def apply_calibrator(calibrator, kind, raw):
    raw = np.clip(np.asarray(raw, dtype=float), 1e-6, 1 - 1e-6)
    if kind == "platt":
        logit = np.log(raw / (1 - raw)).reshape(-1, 1)
        return calibrator.predict_proba(logit)[:, 1]
    return calibrator.predict(raw)          # isotonic


def score_rows(bundle, rows):
    """rows: list of dicts from make_row -> (raw, calibrated) probability arrays."""
    X = pd.DataFrame(rows)[FEATURES]
    raw = bundle["model"].predict_proba(X)[:, 1]
    return raw, apply_calibrator(bundle["calibrator"], bundle["kind"], raw)
