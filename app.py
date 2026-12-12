"""Hacker News hit predictor: a small Streamlit app.  Run with:  streamlit run app.py"""
import joblib
import numpy as np, pandas as pd
import streamlit as st
from hn_core import make_row, score_rows

st.set_page_config(page_title="HN Hit Predictor", page_icon="🔶", layout="centered")


@st.cache_resource
def load_bundle():
    return joblib.load("model_bundle.joblib")


bundle = load_bundle()
base = bundle["base"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def to_utc(local_hour, local_dow, offset_hours):
    """Convert a local weekday/hour to UTC weekday/hour."""
    minutes = local_hour * 60 - int(round(offset_hours * 60))
    return (minutes % 1440) // 60, (local_dow + minutes // 1440) % 7


def explain_title(title, top=5):
    """Which title words push this story's score up or down (logistic coefficients)."""
    pipe = bundle["model"]
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    names = pre.get_feature_names_out()
    title_idx = [i for i, n in enumerate(names) if n.startswith("title__")]
    vec = pre.named_transformers_["title"].transform([title])
    vocab = pre.named_transformers_["title"].get_feature_names_out()
    contrib = {vocab[j]: clf.coef_[0][title_idx[j]] * vec[0, j] for j in vec.nonzero()[1]}
    s = pd.Series(contrib).sort_values()
    return s[s < 0].head(top), s[s > 0].tail(top).iloc[::-1]


st.title("🔶 Hacker News Hit Predictor")
st.caption("How likely is a story to reach **100+ points**, judging only by what is known at submission time? "
           f"Trained on 146k stories from Jan-Jun 2025. Average story: **{base:.1%}**.")

with st.sidebar:
    st.header("Posting details")
    url = st.text_input("Link (leave empty for Ask HN / text posts)", "https://github.com/example/tinydb")
    author = st.text_input("Your HN username (optional)", "")
    day = st.selectbox("Day you will post (your local time)", DAYS, index=1)
    hour = st.slider("Hour you will post (your local time)", 0, 23, 9)
    offset = st.number_input("Your UTC offset (hours)", value=5.5, step=0.5,
                             help="India = 5.5, UK winter = 0, US Eastern winter = -5")

utc_hour, utc_dow = to_utc(hour, DAYS.index(day), offset)
st.sidebar.caption(f"= {DAYS[utc_dow]} {utc_hour:02d}:00 UTC (what the model sees)")

st.subheader("1. Score a title")
title = st.text_input("Title", "Show HN: I built a tiny database in 500 lines of Rust")

if title.strip():
    row = make_row(title.strip(), url.strip(), author.strip(), utc_hour, utc_dow, bundle)
    raw, cal = score_rows(bundle, [row])
    p = float(cal[0])
    c1, c2 = st.columns(2)
    c1.metric("Estimated chance of 100+ points", f"{p:.1%}")
    c2.metric("Compared with an average story", f"{p / base:.1f}x")
    st.progress(min(p / 0.25, 1.0))

    neg, pos = explain_title(title.strip())
    a, b = st.columns(2)
    with a:
        st.markdown("**Words helping**")
        st.write(", ".join(f"`{w}`" for w in pos.index) or "none notable")
    with b:
        st.markdown("**Words hurting**")
        st.write(", ".join(f"`{w}`" for w in neg.index) or "none notable")

    st.subheader("2. Compare title variants")
    variants = st.text_area("One title per line", "\n".join([
        title, "I built a tiny database in 500 lines of Rust", "A tiny database written in Rust"]), height=110)
    lines = [v.strip() for v in variants.splitlines() if v.strip()]
    if lines:
        rows = [make_row(v, url.strip(), author.strip(), utc_hour, utc_dow, bundle) for v in lines]
        _, cals = score_rows(bundle, rows)
        out = pd.DataFrame({"title": lines, "chance": cals}).sort_values("chance", ascending=False)
        out["chance"] = out["chance"].map("{:.1%}".format)
        st.dataframe(out, hide_index=True, width="stretch")
        st.caption("Variants often change several things at once (prefix, length, words), "
                   "so you cannot tell which edit moved the score.")

    st.subheader("3. Does posting time matter?")
    hrs = list(range(24))
    rows = []
    for h in hrs:
        uh, ud = to_utc(h, DAYS.index(day), offset)
        rows.append(make_row(title.strip(), url.strip(), author.strip(), uh, ud, bundle))
    _, by_hour = score_rows(bundle, rows)
    chart = pd.DataFrame({"hour (your local time)": [f"{h:02d}" for h in hrs], "chance": by_hour}).set_index("hour (your local time)")
    st.bar_chart(chart)
    st.caption("Treat differences of a few points as noise: hour effects in the data are small and jagged.")

with st.expander("How reliable is this?"):
    st.markdown(f"""
- Scores are **calibrated**: among stories the model gave ~10%, about 10% really reached 100 points (checked on May-Jun 2025 data it never saw).
- The model **ranks** well (its top-scoring decile hit ~3x the average rate) but cannot see the **first-hour votes**, which decide much of what happens. Even a high score is far from a guarantee.
- It reflects **past community habits** (Jan-Jun 2025). Topics go stale, so treat topic words with caution.
- It describes patterns, it is not a recipe for gaming titles.
""")
