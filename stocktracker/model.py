"""The ML model and walk-forward validation.

MODEL: gradient-boosted decision trees (scikit-learn's
HistGradientBoostingClassifier). It builds hundreds of small if/then trees,
each one fixing the mistakes of the last. It handles missing values and odd
scales well, which suits messy market data. Output: a probability (0-1) that
tomorrow's open-to-close move beats our trading cost.

WALK-FORWARD VALIDATION: the only honest way to test a trading model.
    train on 2020-2022  -> test on next month
    train on 2020-2022 + that month -> test on the month after
    ... and so on.
The model is always tested on days it has never seen, in time order, the same
way it would be used live. Shuffling dates randomly (normal ML practice)
leaks the future into training and gives fake-good results.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .features import FEATURES, TARGET, TARGET_RET


def make_model(seed: int = 0) -> HistGradientBoostingClassifier:
    # Heavily regularised on purpose: market data is mostly noise, and a
    # flexible model will happily "learn" noise (overfitting).
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=200,
        l2_regularization=1.0,
        random_state=seed,
    )


def walk_forward(data: pd.DataFrame, min_train_days: int = 500,
                 step_days: int = 21, hold_days: int = 1) -> pd.DataFrame:
    """Out-of-sample predictions for every day after the first min_train_days.

    A row dated d has a target that finishes at the close hold_days trading
    days later. When we stand at the close of the first test day, only rows
    whose trade has already finished are known, so training stops
    (hold_days - 1) rows earlier. That gap is called an "embargo".
    """
    labelled = data.dropna(subset=[TARGET])
    dates = labelled.index.get_level_values("Date").unique().sort_values()
    if len(dates) <= min_train_days:
        raise ValueError(f"Need more than {min_train_days} days of history, have {len(dates)}")

    out = []
    for start in range(min_train_days, len(dates), step_days):
        train_end, test_end = dates[start], dates[min(start + step_days, len(dates)) - 1]
        train_cut = dates[start - (hold_days - 1)]
        d = labelled.index.get_level_values("Date")
        train = labelled[d < train_cut]
        test = labelled[(d >= train_end) & (d <= test_end)]
        model = make_model().fit(train[FEATURES], train[TARGET])
        pred = test[[TARGET, TARGET_RET]].copy()
        pred["prob"] = model.predict_proba(test[FEATURES])[:, 1]
        out.append(pred)
    return pd.concat(out)


def auc(preds: pd.DataFrame) -> float:
    """Area under the ROC curve. 0.5 = coin flip, 1.0 = perfect. In daily stock
    prediction, anything consistently above ~0.52 is already unusual."""
    y = preds[TARGET]
    if y.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y, preds["prob"]))


def fit_full(data: pd.DataFrame) -> HistGradientBoostingClassifier:
    labelled = data.dropna(subset=[TARGET])
    return make_model().fit(labelled[FEATURES], labelled[TARGET])


def feature_importance(model, data: pd.DataFrame, n_repeats: int = 3) -> pd.Series:
    """Permutation importance: shuffle one feature, see how much worse the
    model gets. Bigger drop = the model leans on that feature more."""
    from sklearn.inspection import permutation_importance

    labelled = data.dropna(subset=[TARGET])
    sample = labelled.sample(min(20000, len(labelled)), random_state=0)
    r = permutation_importance(model, sample[FEATURES], sample[TARGET],
                               n_repeats=n_repeats, random_state=0, scoring="roc_auc")
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
