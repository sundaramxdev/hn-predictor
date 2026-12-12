import joblib, re
import numpy as np, pandas as pd
from urllib.parse import urlparse

lr = joblib.load("lr.joblib")
hist = pd.read_csv("features.csv")
hist["domain"] = hist["domain"].fillna("")
base, M = hist["hit"].mean(), 10
dom = hist[hist.domain != ""].groupby("domain")["hit"].agg(["sum", "count"])
aut = hist.groupby("author")["hit"].agg(["sum", "count"])

def history(tbl, key):
    h, n = (tbl.loc[key, "sum"], tbl.loc[key, "count"]) if key in tbl.index else (0, 0)
    return np.log1p(n), (h + M * base) / (n + M)

def make_row(title, url="", author="", hour=15, day_of_week=1):
    domain = urlparse(url).netloc.removeprefix("www.") if url else ""
    d_n, d_rate = history(dom, domain) if domain else (0.0, base)
    a_n, a_rate = history(aut, author)
    return {
        "is_show": int(title.startswith("Show HN")), "is_ask": int(title.startswith("Ask HN")),
        "has_url": int(bool(url)), "title_len": len(title), "word_count": len(title.split()),
        "has_number": int(bool(re.search(r"\d", title))), "has_question": int("?" in title),
        "has_colon": int(":" in title), "has_year_paren": int(bool(re.search(r"\((?:19|20)\d{2}\)", title))),
        "has_brackets": int(bool(re.search(r"\[[^\]]+\]", title))),
        "starts_how_why_what": int(bool(re.match(r"(how|why|what)\b", title.lower()))),
        "caps_ratio": sum(c.isupper() for c in title) / max(len(title), 1),
        "is_weekend": int(day_of_week >= 5), "author_n": a_n, "author_rate": a_rate,
        "domain_n": d_n, "domain_rate": d_rate,
        "domain": domain, "hour": hour, "day_of_week": day_of_week, "title": title,
    }

def score(title, url="", author="", hour=15, day_of_week=1):
    return lr.predict_proba(pd.DataFrame([make_row(title, url, author, hour, day_of_week)]))[0, 1]

if __name__ == "__main__":
    title = "Show HN: I built a tiny database in 500 lines of Rust"
    url = "https://github.com/example/tinydb"
    print(f"Base rate: {base:.1%}\n")
    print(f"Score for: {title}\n  -> {score(title, url):.1%} chance of 100+ points\n")

    print("Same story at different posting hours (UTC, Tuesday):")
    for h in range(0, 24, 3):
        print(f"  {h:02d}:00 UTC -> {score(title, url, hour=h):.1%}")

    print("\nTitle variants:")
    for t in ["I built a tiny database in 500 lines of Rust",
              "Show HN: A tiny database written in Rust",
              "Why I wrote a database in Rust?"]:
        print(f"  {score(t, url):.1%}  {t}")