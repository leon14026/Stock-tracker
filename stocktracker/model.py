"""Training and walk-forward validation (works with any model in models.py).

WALK-FORWARD VALIDATION: the only honest way to test a trading model.
    train on 2020-2022  -> test on the next block
    train on 2020-2022 + that block -> test on the block after
    ... and so on.
The model is always tested on days it has never seen, in time order, the same
way it would be used live. Ordinary k-fold shuffles dates, so the model trains
on the future and tests on the past, which gives fake-good results.

LOCKED HOLDOUT: everything from config "holdout_start" onward is kept out of
tuning. `dev_only()` cuts it off; `final-test` uses it exactly once.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

from . import models
from .features import FEATURES, TARGET, TARGET_RET


def day_rows(data: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """All stocks' rows for one date, KEEPING the (Date, ticker) index.
    Models that look things up by date (pretrained forecasts, HN's news)
    need the date; `data.xs(date)` would drop it."""
    return data[data.index.get_level_values("Date") == date]


def require_date_index(index: pd.Index, who: str):
    """Fail loudly instead of silently scoring every stock 0."""
    if not isinstance(index, pd.MultiIndex) or "Date" not in index.names:
        raise ValueError(f"{who} needs rows indexed by (Date, ticker); got {list(index.names)}. "
                         "Use model.day_rows(), not .xs().")


def dev_only(data: pd.DataFrame, holdout_start: pd.Timestamp, hold_days: int) -> pd.DataFrame:
    """Rows before the holdout, minus the last few whose trades would finish
    inside the holdout (otherwise holdout prices leak into training)."""
    d = data.index.get_level_values("Date")
    dev = data[d < holdout_start].copy()
    dates = dev.index.get_level_values("Date").unique().sort_values()
    if hold_days and len(dates):
        tail = dates[-hold_days:]
        dev.loc[dev.index.get_level_values("Date").isin(tail), [TARGET, TARGET_RET]] = float("nan")
    return dev


def walk_forward(data: pd.DataFrame, min_train_days: int = 500, step_days: int = 21,
                 hold_days: int = 1, model_name: str = "gbm",
                 start_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Out-of-sample predictions.

    Testing starts after min_train_days of history, or at start_date if given.
    A row dated d has a trade that finishes hold_days trading days later. At
    the close of the first test day only finished trades are known, so
    training stops (hold_days - 1) rows earlier (an "embargo").
    """
    labelled = data.dropna(subset=[TARGET])
    dates = labelled.index.get_level_values("Date").unique().sort_values()
    first = dates.searchsorted(start_date) if start_date is not None else min_train_days
    if first < 50 or first >= len(dates):
        raise ValueError(f"Not enough history: test would start at day {first} of {len(dates)}")

    d = labelled.index.get_level_values("Date")
    out = []
    for start in range(first, len(dates), step_days):
        block_start = dates[start]
        block_end = dates[min(start + step_days, len(dates)) - 1]
        train = labelled[d < dates[start - (hold_days - 1)]]
        test = labelled[(d >= block_start) & (d <= block_end)]
        m = models.make(model_name, hold_days=hold_days)
        cols = getattr(m, "features", FEATURES)          # ECHO models name their own inputs
        y = train[TARGET_RET] if getattr(m, "target", "label") == "return" else train[TARGET]
        m.fit(train[cols], y)
        pred = test[[TARGET, TARGET_RET]].copy()
        pred["prob"] = m.predict_proba(test[cols])[:, 1]
        out.append(pred)
    return pd.concat(out)


def auc(preds: pd.DataFrame) -> float:
    """Area under the ROC curve. 0.5 = coin flip, 1.0 = perfect. In daily stock
    prediction, anything steadily above ~0.52 is already unusual."""
    y = preds[TARGET]
    if y.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y, preds["prob"]))


def fit_full(data: pd.DataFrame, model_name: str = "gbm", hold_days: int = 1):
    labelled = data.dropna(subset=[TARGET])
    return models.make(model_name, hold_days=hold_days).fit(labelled[FEATURES], labelled[TARGET])


def feature_importance(model, data: pd.DataFrame, n_repeats: int = 3) -> pd.Series:
    """Permutation importance: shuffle one feature, see how much worse the
    model gets. Bigger drop = the model leans on that feature more."""
    from sklearn.inspection import permutation_importance

    labelled = data.dropna(subset=[TARGET])
    sample = labelled.sample(min(20000, len(labelled)), random_state=0)
    r = permutation_importance(model, sample[FEATURES], sample[TARGET],
                               n_repeats=n_repeats, random_state=0, scoring="roc_auc")
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
