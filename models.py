import pandas as pd, numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score

df = pd.read_csv("features.csv")
df["created"] = pd.to_datetime(df["created"], utc=True)
df["domain"] = df["domain"].fillna("")
df = df.sort_values("created")

# --- Time-based split ---
# train: Jan-Mar | validation: Apr | test: May-Jun (locked until the final step)
train = df[df.created < "2025-04-01"]
val = df[(df.created >= "2025-04-01") & (df.created < "2025-05-01")]
print(f"train {len(train)} (hit rate {train.hit.mean():.3f}) | val {len(val)} (hit rate {val.hit.mean():.3f})")

num = ["is_show", "is_ask", "has_url", "title_len", "word_count", "has_number", "has_question",
       "has_colon", "has_year_paren", "has_brackets", "starts_how_why_what", "caps_ratio", "is_weekend"]
cat = ["domain", "hour", "day_of_week"]
FEATURES = num + cat + ["title"]

pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True), "title"),
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), cat),
])

models = {
    "Dummy (base rate)": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(max_iter=2000),
}

def precision_at_top(y, scores, frac=0.05):
    k = int(len(y) * frac)
    top = np.argsort(scores)[::-1][:k]
    return y.to_numpy()[top].mean()

rows = []
for name, clf in models.items():
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(train[FEATURES], train["hit"])
    p = pipe.predict_proba(val[FEATURES])[:, 1]
    rows.append({"model": name,
                 "PR-AUC": average_precision_score(val.hit, p),
                 "ROC-AUC": roc_auc_score(val.hit, p),
                 "precision@top5%": precision_at_top(val.hit, p)})

print(f"\nBase rate in validation: {val.hit.mean():.3f}")
print(pd.DataFrame(rows).round(3).to_string(index=False))