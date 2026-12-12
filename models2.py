import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import rankdata

df = pd.read_csv("features.csv")
df["created"] = pd.to_datetime(df["created"], utc=True)
df["domain"] = df["domain"].fillna("")
df = df.sort_values("created").reset_index(drop=True)
df["ts"] = (df["created"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()

# --- Leak-free history: count only stories posted >= 48h before this one ---
def lagged_history(df, key, lag_hours=48):
    n_prior, h_prior = np.zeros(len(df)), np.zeros(len(df))
    ts, hit = df["ts"].to_numpy(), df["hit"].to_numpy()
    for _, idx in df.groupby(key).indices.items():
        t, h = ts[idx], hit[idx]
        cum = np.concatenate([[0], np.cumsum(h)])
        pos = np.searchsorted(t, t - lag_hours * 3600, side="right")
        n_prior[idx], h_prior[idx] = pos, cum[pos]
    return n_prior, h_prior

train_mask = df.created < "2025-04-01"
base = df.loc[train_mask, "hit"].mean()
M = 10   # smoothing: acts like 10 "average" stories, so tiny histories don't dominate

for key in ["author", "domain"]:
    n, h = lagged_history(df, key)
    df[f"{key}_n"] = np.log1p(n)
    df[f"{key}_rate"] = (h + M * base) / (n + M)
df.loc[df.domain == "", "domain_rate"] = base      # text posts have no domain

train, val = df[train_mask], df[(df.created >= "2025-04-01") & (df.created < "2025-05-01")]

num = ["is_show", "is_ask", "has_url", "title_len", "word_count", "has_number", "has_question",
       "has_colon", "has_year_paren", "has_brackets", "starts_how_why_what", "caps_ratio",
       "is_weekend", "author_n", "author_rate", "domain_n", "domain_rate"]
cat = ["domain", "hour", "day_of_week"]

def precision_at_top(y, s, frac=0.05):
    k = int(len(y) * frac)
    return y.to_numpy()[np.argsort(s)[::-1][:k]].mean()

# Model A: logistic regression with title text + history features
pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True), "title"),
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), cat),
])
lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])
lr.fit(train[num + cat + ["title"]], train.hit)
p_lr = lr.predict_proba(val[num + cat + ["title"]])[:, 1]

# Model B: gradient boosting on numeric features (captures interactions)
gnum = num + ["hour", "day_of_week"]
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42)
gb.fit(train[gnum], train.hit)
p_gb = gb.predict_proba(val[gnum])[:, 1]

# Blend: average of the two models' ranks
p_blend = (rankdata(p_lr) + rankdata(p_gb)) / (2 * len(val))

rows = []
for name, p in [("Logistic (text + history)", p_lr), ("Gradient Boosting", p_gb), ("Blend", p_blend)]:
    rows.append({"model": name, "PR-AUC": average_precision_score(val.hit, p),
                 "ROC-AUC": roc_auc_score(val.hit, p), "precision@top5%": precision_at_top(val.hit, p)})
print(f"Base rate: {val.hit.mean():.3f}   (previous best: PR-AUC 0.095, precision@top5% 0.126)\n")
print(pd.DataFrame(rows).round(3).to_string(index=False))