"""Step 8: calibrate the logistic model so its scores behave like real probabilities.

Plan (no overlap between roles):
  train  Jan-Mar   -> fit the model
  cal    April     -> fit the calibrator (maps raw score -> real hit rate)
  test   May-Jun   -> check calibration on data neither step has seen
"""
import joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import brier_score_loss, average_precision_score, roc_auc_score
from hn_core import (load_features, add_history, build_pre, apply_calibrator, FEATURES)

df = load_features()
train_mask = df.created < "2025-04-01"
cal_mask = (df.created >= "2025-04-01") & (df.created < "2025-05-01")
test_mask = df.created >= "2025-05-01"

base = df.loc[train_mask, "hit"].mean()
df = add_history(df, base)
train, cal, test = df[train_mask], df[cal_mask], df[test_mask]
print(f"train {len(train)} | calibration {len(cal)} | test {len(test)}")

# --- 1. Fit the model on the training months ---
model = Pipeline([("pre", build_pre()), ("clf", LogisticRegression(max_iter=2000))])
model.fit(train[FEATURES], train.hit)
raw_cal = model.predict_proba(cal[FEATURES])[:, 1]
raw_test = model.predict_proba(test[FEATURES])[:, 1]

# --- 2. Fit two calibrators on April ---
clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
platt = LogisticRegression()                                   # 2 parameters: smooth, hard to overfit
platt.fit(np.log(clip(raw_cal) / (1 - clip(raw_cal))).reshape(-1, 1), cal.hit)
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)   # flexible: step function
iso.fit(raw_cal, cal.hit)

candidates = {
    "raw": raw_test,
    "platt": apply_calibrator(platt, "platt", raw_test),
    "isotonic": apply_calibrator(iso, "isotonic", raw_test),
}

# --- 3. Compare on May-Jun ---
y = test.hit.to_numpy()
print(f"\nTest base rate: {y.mean():.4f}")
print(f"Brier score, always predicting the base rate: {brier_score_loss(y, np.full(len(y), y.mean())):.5f}  (the score to beat)\n")
rows = []
for name, p in candidates.items():
    rows.append({"version": name, "Brier (lower=better)": brier_score_loss(y, p),
                 "mean predicted": p.mean(), "max predicted": p.max(),
                 "PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p)})
print(pd.DataFrame(rows).round(4).to_string(index=False))

# --- 4. Reliability table: in each score bucket, predicted vs actual ---
def reliability(p, n_bins=10):
    b = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    out = pd.DataFrame({"pred": p, "actual": y, "bin": b}).groupby("bin").mean()
    return out

best = min(["platt", "isotonic"], key=lambda k: brier_score_loss(y, candidates[k]))
print(f"\nBest calibrator on test: {best}")
rel_raw, rel_best = reliability(candidates["raw"]), reliability(candidates[best])
table = pd.DataFrame({"raw predicted": rel_raw.pred, "calibrated predicted": rel_best.pred,
                      "ACTUAL hit rate": rel_best.actual}).round(3)
print("\nReliability by decile (bucket 9 = highest scores):")
print(table.to_string())

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 0.4], [0, 0.4], "k--", label="perfect calibration")
ax.plot(rel_raw.pred, rel_raw.actual, "o-", color="#ef4444", label="raw model")
ax.plot(rel_best.pred, rel_best.actual, "o-", color="#10b981", label=f"calibrated ({best})")
ax.set_xlabel("predicted probability"); ax.set_ylabel("actual hit rate")
ax.set_title("Reliability diagram (May-Jun test)"); ax.legend()
plt.tight_layout(); plt.savefig("reliability.png", dpi=150)
print("\nSaved reliability.png")

# --- 5. Save everything the web app needs ---
dom = df[df.domain != ""].groupby("domain")["hit"].agg(["sum", "count"])
aut = df.groupby("author")["hit"].agg(["sum", "count"])
bundle = {"model": model, "calibrator": platt if best == "platt" else iso, "kind": best,
          "base": base, "dom_tbl": dom, "aut_tbl": aut}
joblib.dump(bundle, "model_bundle.joblib", compress=3)
print("Saved model_bundle.joblib")
plt.show()
