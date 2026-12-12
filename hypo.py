import pandas as pd
df = pd.read_csv("features.csv")
for w in [r"\bhn\b", r"\boff\b"]:
    m = df.title.str.contains(w, case=False, regex=True)
    print(w, m.sum(), "stories | hit rate with:", round(df[m].hit.mean(), 3), "| without:", round(df[~m].hit.mean(), 3))

odd = df[(df.has_url == 0) & (df.is_ask == 0) & (df.is_show == 0)]
print("\nlink-less, non-Ask/Show posts:", len(odd), "| hit rate:", round(odd.hit.mean(), 3))
