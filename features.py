import pandas as pd, numpy as np
from urllib.parse import urlparse

THRESH = 100
df = pd.read_csv("hn_stories.csv")
df["points"] = df["points"].fillna(0)
df["title"] = df["title"].fillna("")
df["created"] = pd.to_datetime(df["created_at_i"], unit="s", utc=True)
df["hit"] = (df["points"] >= THRESH).astype(int)

t = df["title"]

# --- Post type ---
df["is_show"] = t.str.startswith("Show HN").astype(int)
df["is_ask"] = t.str.startswith("Ask HN").astype(int)
df["has_url"] = df["url"].notna().astype(int)
df["domain"] = df["url"].fillna("").apply(lambda u: urlparse(u).netloc.removeprefix("www."))

# --- Title features ---
df["title_len"] = t.str.len()
df["word_count"] = t.str.split().str.len()
df["has_number"] = t.str.contains(r"\d").astype(int)
df["has_question"] = t.str.contains(r"\?").astype(int)
df["has_colon"] = t.str.contains(":").astype(int)
df["has_year_paren"] = t.str.contains(r"\((?:19|20)\d{2}\)").astype(int)   # e.g. "(2012)" = old content
df["has_brackets"] = t.str.contains(r"\[[^\]]+\]").astype(int)             # e.g. "[pdf]", "[video]"
df["starts_how_why_what"] = t.str.lower().str.match(r"(how|why|what)\b").astype(int)
df["caps_ratio"] = t.apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))

# --- Time features (UTC) ---
df["hour"] = df["created"].dt.hour
df["day_of_week"] = df["created"].dt.day_of_week      # 0 = Monday
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# --- Which engineered features move the hit rate? ---
binary = ["is_show", "is_ask", "has_url", "has_number", "has_question", "has_colon",
          "has_year_paren", "has_brackets", "starts_how_why_what", "is_weekend"]
rows = []
for c in binary:
    r = df.groupby(c)["hit"].mean()
    rows.append({"feature": c, "hit_rate_if_0": r.get(0, np.nan), "hit_rate_if_1": r.get(1, np.nan),
                 "share_with_1": df[c].mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\nHit rate by title length quintile:")
print(df.groupby(pd.qcut(df["title_len"], 5))["hit"].mean().round(3))

# --- Save ---
keep = ["objectID", "created", "title", "domain", "author", "hit", "points",
        "is_show", "is_ask", "has_url", "title_len", "word_count", "has_number",
        "has_question", "has_colon", "has_year_paren", "has_brackets",
        "starts_how_why_what", "caps_ratio", "hour", "day_of_week", "is_weekend"]
df[keep].to_csv("features.csv", index=False)
print("\nSaved features.csv", df[keep].shape)