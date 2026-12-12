import time
import requests
import pandas as pd
from datetime import datetime, timezone, timedelta

URL = "https://hn.algolia.com/api/v1/search_by_date"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 7, 1, tzinfo=timezone.utc)   # 6 months; we can extend later
STEP = timedelta(hours=6)                          # small windows: API returns max 1000 hits per query
FIELDS = ["objectID", "title", "url", "author", "points", "num_comments", "created_at_i"]

rows = []
t = START
n = 0
while t < END:
    t2 = t + STEP
    params = {
        "tags": "story",
        "numericFilters": f"created_at_i>={int(t.timestamp())},created_at_i<{int(t2.timestamp())}",
        "hitsPerPage": 1000,
    }
    for attempt in range(3):                       # simple retry
        try:
            r = requests.get(URL, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
            break
        except Exception as e:
            print("retry:", e)
            time.sleep(2)
    else:
        raise SystemExit(f"Failed at window starting {t}")

    if data["nbHits"] > 1000:
        print(f"WARNING: {data['nbHits']} stories in window {t} (only 1000 returned)")
    rows += [{k: h.get(k) for k in FIELDS} for h in data["hits"]]

    n += 1
    if n % 40 == 0:
        print(f"{t.date()}  |  {len(rows)} stories so far")
    t = t2
    time.sleep(0.2)                                # be polite to the API

df = pd.DataFrame(rows).drop_duplicates("objectID")
df.to_csv("hn_stories.csv", index=False)
print(df.shape)
print(df.head())