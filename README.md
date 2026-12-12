# Hacker News Hit Predictor

A machine learning project that predicts whether a Hacker News story will reach **100+ points**, using only information available **at submission time**: the title, the linked domain, the author's track record, and when it was posted.

I collected the data myself from the public HN API, defined the target from the data, split by time to avoid leakage, and evaluated on months the model never saw.

## Headline result

Evaluated on **May-June 2025** (49,092 stories the model never saw during training or model selection):

| Metric | Result | 95% bootstrap CI |
|---|---|---|
| PR-AUC | 0.117 | 0.107 to 0.127 |
| ROC-AUC | 0.728 | |
| Precision @ top 5% of scores | 0.164 | 0.150 to 0.178 |
| Lift @ top 5% | ~3.8x | 3.5x to 4.1x |
| Base rate (random guessing) | 0.043 | |

The clearest picture is the actual hit rate by predicted-score decile on the test set:

| Score decile | 0 (lowest) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 (highest) |
|---|---|---|---|---|---|---|---|---|---|---|
| Actual hit rate | 0.7% | 1.1% | 1.7% | 2.4% | 2.5% | 3.9% | 4.5% | 5.5% | 7.4% | 13.6% |

Stories the model ranks in its top 10% hit about **3x more often than average**; stories in its bottom 10% hit about **6x less often**. The model ranks well, but it is not a crystal ball: even in the top decile, roughly 86% of stories do not reach 100 points.

## The problem

Most HN submissions disappear without a trace: the median story gets **3 points**, and only **4.6%** reach 100+. Can a model, knowing only what is visible when you hit "submit", tell the likely hits from the rest?

## Data

- **Source:** the HN Algolia search API (`hn.algolia.com`), no key required.
- **Size:** 145,998 stories posted between 2025-01-01 and 2025-06-30, collected in 6-hour windows (the API caps each query at 1,000 results, so small windows ensure nothing is truncated).
- **Target:** `hit = points >= 100`. I chose this threshold after looking at the distribution:

| Threshold | Share of stories reaching it |
|---|---|
| 10 points | 18.1% |
| 50 points | 7.4% |
| **100 points** | **4.6%** |
| 200 points | 2.3% |
| 500 points | 0.5% |

100 gives enough positives (~6,700) to learn from while still meaning something: a story with 20 points is not a success.

## Method

1. **Features (known at submission time only):** post type (Show HN / Ask HN / link), title length and style (numbers, questions, colons, brackets, a year in parentheses, capitalisation), posting hour and weekday (UTC), TF-IDF on title words and bigrams, domain, and smoothed historical hit rates for the author and the domain.
2. **Leakage control:**
   - `num_comments` was deliberately **excluded**. Comments accumulate after posting and track points closely, so using them would make the model look brilliant and be useless in practice.
   - Author and domain history only counts stories posted **at least 48 hours earlier**, so history is both final and genuinely in the past.
   - Rates are smoothed toward the global base rate so tiny histories do not dominate.
3. **Time-based split** (not random):
   - Train: Jan-Mar, validate: Apr, then retrain on Jan-Apr and test on May-Jun. The test set was used **once**.
4. **Models:** a dummy baseline, logistic regression (TF-IDF + features), histogram gradient boosting, and a rank-average blend of the last two.
5. **Metrics:** PR-AUC and precision at top 5%, not accuracy. With 4.6% positives, a model that always says "flop" is 95% accurate and worthless.

### Validation results (April)

| Model | PR-AUC | ROC-AUC | Precision @ top 5% |
|---|---|---|---|
| Dummy (base rate) | 0.045 | 0.500 | 0.044 |
| Logistic (title + timing) | 0.095 | 0.683 | 0.126 |
| Logistic (+ history features) | 0.107 | 0.701 | 0.136 |
| Gradient boosting | 0.098 | 0.676 | 0.131 |
| **Blend** | **0.109** | **0.706** | **0.140** |

Gains from history features and model blending were small, which is consistent with a ceiling on what submission-time information can tell you.

## What the model learned

From the logistic regression (coefficients; association, not causation):

- **Domains:** eff.org, quantamagazine.org, anthropic.com, nist.gov and jeffgeerling.com push scores up. web.archive.org, YouTube, Wikipedia and sciencedirect.com push them down.
- **Words pushing toward a hit:** `launch hn`, `yc`, `wasm`, `transformer`, `reverse`, `esp32`.
- **Words pushing toward a flop:** `china`, `trump`, `ai`, `tool`, `app`, `generator`. My hypothesis (untested) is that these topics are heavily over-submitted relative to the attention available.

## Where my intuition was wrong

- I expected titles with an old year in parentheses, like "(2012)", to do badly. They do the **opposite**: 8.0% hit rate vs 4.5%. Classic old posts often resonate on HN.
- Titles with `[brackets]` such as [pdf] or [video] do worse (2.0% vs 4.7%).
- Ask HN posts underperform ordinary links (2.1% vs 4.8%).

## Limitations

- **"Hit" is a proxy.** Historical front-page status is not available from the API, so a hit means 100+ final points.
- **No early-vote signal.** Final success depends heavily on the first hour of votes, which is not observable at submission time. This is the main reason performance plateaus.
- **Six months of data.** Topic words go stale (for example, `doge` scored as a strong hit word in early 2025). A real deployment would need regular retraining.
- **Scores are not calibrated probabilities.** The scorer can output values like 25%, far above the 13.6% hit rate of the top test decile. Use scores to **rank** titles, not to quote odds. A calibration check is the obvious next step.
- **The saved scorer uses logistic regression only** (`lr.joblib`), not the blend used in the reported test result.
- **Bootstrap intervals** treat stories as independent, which they are not quite (same authors, same news cycles), so the true uncertainty is somewhat wider.
- **Descriptive, not prescriptive.** The model reflects past community habits. It is not a recipe for gaming titles.

## Reproducing it

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python collect.py      # downloads stories -> hn_stories.csv (a few minutes)
python explore.py      # distribution, hit rates, plots
python features.py     # feature engineering -> features.csv
python models.py       # baseline vs logistic on validation
python models2.py      # + history features, gradient boosting, blend
python final.py        # one-time test evaluation, saves lr.joblib
python interpret.py    # top words and domains
python score.py        # score your own titles
```

To score your own title, edit the `title` and `url` at the bottom of `score.py`. Hours are in **UTC**.

## Ideas for extending it

- Add a calibration curve and calibrated probabilities (`CalibratedClassifierCV`).
- Collect more months and test whether topic drift hurts accuracy over time.
- Replace TF-IDF with sentence embeddings for the title.
- Predict the amount of points (regression) or time-to-first-comment instead of a binary hit.
- Wrap `score.py` in a small web app.

## Tech

Python, pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn.
