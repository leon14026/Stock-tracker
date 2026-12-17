"""The model zoo: several common ML approaches plus no-ML rules to beat.

Every entry turns the same 23 features into a probability (0-1) that a trade
beats its costs. Comparing them on the same data, the same way, tells you
whether the fancy model is earning its complexity.

ML MODELS
  gbm       Gradient-boosted trees. Hundreds of small decision trees, each
            fixing the last one's mistakes. The usual winner on tabular data.
  rf        Random forest. Many deep-ish trees trained on random slices of the
            data, then averaged. Steadier, less prone to chase noise than gbm.
  logreg    Logistic regression. A weighted sum of the features squashed into
            0-1. Simple, fast, and a strong reality check: if trees can't beat
            it, the "pattern" is probably just noise.

RULES (no learning at all)
  momentum  Pick last week's biggest winners ("the trend is your friend").
  reversal  Pick yesterday's biggest losers ("what falls too far snaps back").
  random    Pick at random. Any model that can't beat this has no skill.

PRETRAINED OPEN-SOURCE MODELS (see foundation.py; not trained on our data)
  kronos    Kronos-small, a finance foundation model (MIT licence).
  chronos   Amazon's Chronos-Bolt-small forecaster (Apache 2.0).

OUR NEWS MODEL (see news.py)
  hn        Harbinger Northwire: our own model (logistic regression by
            default) on the price features PLUS news features from headlines
            scored with our own word list.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, PEER_FEATURES

DESCRIPTIONS = {
    "gbm": "Gradient-boosted trees",
    "rf": "Random forest",
    "logreg": "Logistic regression",
    "momentum": "Rule: buy last week's winners",
    "reversal": "Rule: buy yesterday's losers",
    "random": "Rule: random picks",
    "kronos": "Kronos-small, open-source finance model",
    "chronos": "Amazon Chronos-Bolt-small, open-source",
    "hn": "Harbinger Northwire: our model + our news scores (news up to Friday's close)",
    "hn_sun": "Harbinger Northwire, Sunday timing: same, but weekend news counts and it picks Sunday evening",
    "gbm_r": "ECHO: gbm predicting the trade's return instead of yes/no",
    "gbm_rank": "ECHO: gbm predicting the return's rank among that day's stocks",
    "gbm_r_peer": "ECHO: gbm_r plus peer features (how the same industry moved)",
    "gbm_rank_peer": "ECHO: gbm_rank plus peer features",
}
ML_MODELS = {"gbm", "rf", "logreg"}
FOUNDATION_MODELS = {"kronos", "chronos"}
NEWS_MODELS = {"hn", "hn_sun"}
ECHO_MODELS = ("gbm_r", "gbm_rank", "gbm_r_peer", "gbm_rank_peer")   # research only, see PLAN.md
COVERAGE_MODELS = FOUNDATION_MODELS | NEWS_MODELS   # scored only where their inputs exist


class RuleModel:
    """Looks like a scikit-learn classifier but just scores a feature."""

    def __init__(self, kind: str, seed: int = 0):
        self.kind, self.seed = kind, seed

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        if self.kind == "momentum":
            s = X["rank_ret_5d"].fillna(0.5).to_numpy()
        elif self.kind == "reversal":
            s = 1 - X["rank_ret_1d"].fillna(0.5).to_numpy()
        else:  # random, seeded by the data so reruns give the same picks
            seed = (self.seed + len(X)) % (2**32)
            s = np.random.default_rng(seed).uniform(size=len(X))
        s = np.asarray(s, dtype=float)
        return np.column_stack([1 - s, s])


class ReturnGBM:
    """The same regularised gradient-boosted trees as `gbm`, but predicting a
    NUMBER instead of yes/no. Two flavours (kind):
      "return"  the trade's return, with the most extreme training returns
                clipped (1st and 99th percentile) so a few wild days don't
                dominate.
      "rank"    the trade's return ranked among that day's stocks, 0 (worst)
                to 1 (best). Only the order inside a day matters for picking.
    It borrows the classifier interface: predict_proba's second column is the
    SCORE (a predicted return or rank), not a probability. The scorers know
    which gate to use (see echo.py). It is trained on the trade's return, not
    the yes/no label (`target = "return"`), and names its own feature list.
    """

    target = "return"

    def __init__(self, kind: str, features: list[str], seed: int = 0):
        self.kind, self.features, self.seed = kind, list(features), seed

    def fit(self, X, y, sample_weight=None):
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        if self.kind == "rank":
            y = y.groupby(level="Date").rank(pct=True)
        else:
            lo, hi = y.quantile([0.01, 0.99])
            y = y.clip(lo, hi)
        self.model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=200, l2_regularization=1.0, random_state=self.seed)
        # No weight is the original fit. A weight is only the decay comparison.
        if sample_weight is None:
            self.model.fit(X[self.features], y)
        else:
            weight = np.asarray(sample_weight, dtype=float)
            if len(weight) != len(y):
                raise ValueError("sample_weight must match the training rows")
            self.model.fit(X[self.features], y, sample_weight=weight)
        return self

    def predict_proba(self, X):
        s = self.model.predict(X[self.features])
        return np.column_stack([-s, s])


def make(name: str, seed: int = 0, hold_days: int = 1):
    if name in FOUNDATION_MODELS:
        from .foundation import CachedForecast
        return CachedForecast(name, hold_days)
    if name in NEWS_MODELS or name.removesuffix("_twin") in NEWS_MODELS:
        from .news import NewsModel
        base = name.removesuffix("_twin")
        return NewsModel(hold_days, seed=seed, news=name in NEWS_MODELS,   # "hn_twin": no news
                         variant="sun" if base == "hn_sun" else "fri")
    if name == "gbm":
        # Heavily regularised on purpose: market data is mostly noise.
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=200, l2_regularization=1.0, random_state=seed)
    if name in ECHO_MODELS:
        kind = "rank" if "rank" in name else "return"
        cols = FEATURES + PEER_FEATURES if name.endswith("_peer") else FEATURES
        return ReturnGBM(kind, cols, seed)
    if name == "rf":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=100,
                                   max_features="sqrt", n_jobs=-1, random_state=seed))
    if name == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=1000))
    if name in ("momentum", "reversal", "random"):
        return RuleModel(name, seed)
    raise ValueError(f"Unknown model {name!r}. Options: {', '.join(DESCRIPTIONS)}")


__all__ = ["make", "DESCRIPTIONS", "ML_MODELS", "FOUNDATION_MODELS", "NEWS_MODELS", "ECHO_MODELS", "FEATURES"]
