import joblib, numpy as np, pandas as pd

lr = joblib.load("lr.joblib")
names = lr.named_steps["pre"].get_feature_names_out()
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names)

def show(prefix, n=15):
    s = coef[coef.index.str.startswith(prefix)].sort_values()
    s.index = s.index.str.replace(prefix, "", regex=False)
    print(f"\n--- {prefix} : pushes toward FLOP ---\n{s.head(n).round(2).to_string()}")
    print(f"\n--- {prefix} : pushes toward HIT ---\n{s.tail(n).iloc[::-1].round(2).to_string()}")

show("title__")
show("cat__domain_")
print("\n--- numeric features ---")
print(coef[coef.index.str.startswith("num__")].sort_values().round(2).to_string())