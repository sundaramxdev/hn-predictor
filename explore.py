import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from urllib.parse import urlparse

sns.set_theme(style="whitegrid")
df = pd.read_csv("hn_stories.csv")

# --- Basic checks ---
print(df.shape)
print(df.isna().sum())
df["points"] = df["points"].fillna(0)
df["title"] = df["title"].fillna("")
df["created"] = pd.to_datetime(df["created_at_i"], unit="s", utc=True)
print("Date range:", df["created"].min(), "->", df["created"].max())

# --- How skewed are points? ---
print(df["points"].describe())
print("\nShare of stories reaching each threshold:")
for th in [10, 20, 50, 100, 200, 500]:
    print(f"  >= {th:>3} points: {(df['points'] >= th).mean():.1%}")

# --- Tentative target: 'hit' = 100+ points ---
THRESH = 100
df["hit"] = (df["points"] >= THRESH).astype(int)

# --- Simple features to explore ---
df["is_show"] = df["title"].str.startswith("Show HN")
df["is_ask"] = df["title"].str.startswith("Ask HN")
df["has_url"] = df["url"].notna()
df["hour"] = df["created"].dt.hour
df["weekday"] = df["created"].dt.dayofweek          # 0 = Monday
df["domain"] = df["url"].fillna("").apply(lambda u: urlparse(u).netloc.replace("www.", ""))

df["post_type"] = np.select([df.is_show, df.is_ask], ["Show HN", "Ask HN"], default="Link/other")
print("\nHit rate by post type:")
print(df.groupby("post_type")["hit"].agg(["mean", "count"]).round(3))

# --- Domains with enough stories to be meaningful ---
dom = df[df.domain != ""].groupby("domain")["hit"].agg(["mean", "count"])
dom = dom[dom["count"] >= 100].sort_values("mean", ascending=False)
print("\nBest domains (100+ stories):\n", dom.head(10).round(3))
print("\nWorst domains (100+ stories):\n", dom.tail(5).round(3))

# --- Plots ---
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

axes[0, 0].hist(np.log10(df["points"] + 1), bins=50, color="#6366f1")
axes[0, 0].axvline(np.log10(THRESH + 1), color="red", ls="--", label=f"{THRESH} pts")
axes[0, 0].set_title("Points distribution (log10 scale)"); axes[0, 0].legend()

df.groupby("hour")["hit"].mean().plot(ax=axes[0, 1], marker="o")
axes[0, 1].set_title("Hit rate by hour (UTC)")

df.groupby("weekday")["hit"].mean().plot.bar(ax=axes[1, 0], color="#10b981")
axes[1, 0].set_title("Hit rate by weekday (0 = Mon)")

df.groupby("post_type")["hit"].mean().plot.bar(ax=axes[1, 1], color="#f59e0b")
axes[1, 1].set_title("Hit rate by post type")

plt.tight_layout()
plt.show()