import pandas as pd, numpy as np, joblib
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

def lagged_history(df, key, lag_hours=48):
    n_prior, h_prior = np.zeros(len(df)), np.zeros(len(df))
    ts, hit = df["ts"].to_numpy(), df["hit"].to_numpy()
    for _, idx in df.groupby(key).indices.items():
        t, h = ts[idx], hit[idx]
        cum = np.concatenate([[0], np.cumsum(h)])
        pos = np.searchsorted(t, t - lag_hours * 3600, side="right")
        n_prior[idx], h_prior[idx] = pos, cum[pos]
    return n_prior, h_prior

SPLIT = "2025-05-01"
train_mask = df.created < SPLIT
base = df.loc[train_mask, "hit"].mean()
M = 10
for key in ["author", "domain"]:
    n, h = lagged_history(df, key)
    df[f"{key}_n"] = np.log1p(n)
    df[f"{key}_rate"] = (h + M * base) / (n + M)
df.loc[df.domain == "", "domain_rate"] = base

train, test = df[train_mask], df[~train_mask]
print(f"train {len(train)} | test {len(test)} | test hit rate {test.hit.mean():.3f}")

num = ["is_show", "is_ask", "has_url", "title_len", "word_count", "has_number", "has_question",
       "has_colon", "has_year_paren", "has_brackets", "starts_how_why_what", "caps_ratio",
       "is_weekend", "author_n", "author_rate", "domain_n", "domain_rate"]
cat = ["domain", "hour", "day_of_week"]

pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True), "title"),
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), cat),
])
lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])
lr.fit(train[num + cat + ["title"]], train.hit)
p_lr = lr.predict_proba(test[num + cat + ["title"]])[:, 1]

gnum = num + ["hour", "day_of_week"]
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42)
gb.fit(train[gnum], train.hit)
p_gb = gb.predict_proba(test[gnum])[:, 1]

p = (rankdata(p_lr) + rankdata(p_gb)) / (2 * len(test))
y = test.hit.to_numpy()

def prec_top(y, s, frac=0.05):
    k = int(len(y) * frac)
    return y[np.argsort(s)[::-1][:k]].mean()

print(f"\nTEST  PR-AUC {average_precision_score(y, p):.3f} | ROC-AUC {roc_auc_score(y, p):.3f} "
      f"| precision@top5% {prec_top(y, p):.3f} | base rate {y.mean():.3f}")

# --- Bootstrap: how much would these numbers wobble on a different sample? ---
rng = np.random.default_rng(42)
pr, pt, lift = [], [], []
for _ in range(300):
    i = rng.integers(0, len(y), len(y))
    pr.append(average_precision_score(y[i], p[i]))
    pt_i = prec_top(y[i], p[i])
    pt.append(pt_i); lift.append(pt_i / y[i].mean())
ci = lambda a: f"{np.percentile(a, 2.5):.3f} to {np.percentile(a, 97.5):.3f}"
print(f"95% CI  PR-AUC: {ci(pr)} | precision@top5%: {ci(pt)} | lift@top5%: {ci(lift)}")

# --- What would a user actually see? Hit rate by model-score decile ---
deciles = pd.qcut(p, 10, labels=False, duplicates="drop")
print("\nActual hit rate by predicted-score decile (9 = model's top 10%):")
print(pd.Series(y).groupby(deciles).mean().round(3).to_string())

joblib.dump(lr, "lr.joblib")