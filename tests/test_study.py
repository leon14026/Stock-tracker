"""The funded ECHO-versus-reversal comparison. These tests use toy scores.
They do not train on the frozen prices and they do not promote a model."""

import numpy as np
import pandas as pd
import pytest

from stocktracker import model, replay, study
from stocktracker.features import TARGET, TARGET_RET


def _preds(rows):
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(d), t) for d, t, _ in rows], names=["Date", "ticker"])
    return pd.DataFrame({"prob": [s for *_, s in rows], TARGET_RET: 0.01, TARGET: 1.0}, index=idx)


def _world():
    days = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"])
    def frame(o, c):
        return pd.DataFrame({"Open": o, "High": max(o, c), "Low": min(o, c), "Close": c, "Volume": 1.0},
                            index=pd.DatetimeIndex(days))
    bars = {"AAA.TO": frame(100.0, 110.0), "BBB.TO": frame(100.0, 100.0)}
    market = frame(10.0, 10.0)
    return days, bars, market


def test_average_probs_is_the_mean_on_the_shared_rows():
    a = _preds([("2024-01-05", "AAA.TO", 0.2), ("2024-01-05", "BBB.TO", 0.4)])
    b = _preds([("2024-01-05", "AAA.TO", 0.8), ("2024-01-05", "BBB.TO", 0.0)])
    b = b.drop(("2024-01-05", "BBB.TO"))
    out = study.average_probs([a, b])
    assert list(out.index.get_level_values("ticker")) == ["AAA.TO"]
    assert out["prob"].iloc[0] == 0.5


def test_primary_comparison_is_not_a_promotion():
    _days, bars, market = _world()
    echo_r = _preds([("2024-01-05", "AAA.TO", 0.9), ("2024-01-05", "BBB.TO", 0.1)])
    rev = _preds([("2024-01-05", "BBB.TO", 0.9), ("2024-01-05", "AAA.TO", 0.1)])
    gbm = _preds([("2024-01-05", "AAA.TO", 0.6), ("2024-01-05", "BBB.TO", 0.4)])
    rank = _preds([("2024-01-05", "AAA.TO", 0.7), ("2024-01-05", "BBB.TO", 0.3)])
    settings = {"holdout_start": pd.Timestamp("2025-12-01"),
                "styles": {"weekly-swing": type("S", (), {"hold_days": 5, "top_n": 1})()}}
    accounts = {name: replay.replay(frame, bars, market, hold_days=5, top_n=1, cost=0.001,
                                    holdout_start=settings["holdout_start"])
                for name, frame in (("gbm", gbm), ("gbm_r", echo_r), ("gbm_rank", rank), ("reversal", rev))}
    report = study.summarise(accounts)
    assert report["promoted"] is False
    assert report["protocol"]["primary"] == ("gbm_r", "reversal")
    assert report["overlap"]["jaccard_echo_r_vs_reversal"] == 0.0
    assert report["accounts"]["gbm_r"]["total_return"] > report["accounts"]["reversal"]["total_return"]
    assert report["overlap"]["discordant"]["signals"] == 1
    assert "moving-block" in report["primary"]["interval"]


def test_a_higher_cost_is_recorded_separately_from_the_primary():
    _days, bars, market = _world()
    preds = _preds([("2024-01-05", "AAA.TO", 0.8)])
    settings = {"holdout_start": None, "styles": {"weekly-swing": type("S", (), {"hold_days": 5, "top_n": 1})()}}
    cheap = study._replay_one(preds, bars, market, settings, 0.001)
    dear = study._replay_one(preds, bars, market, settings, 0.003)
    assert dear["stats"]["total_return"] < cheap["stats"]["total_return"]


def test_drop_features_is_what_the_model_is_fit_on(monkeypatch):
    seen = {}

    class Fake:
        features = ["ret_1d", "ret_5d"]
        target = "label"

        def fit(self, X, y):
            seen["cols"] = list(X.columns)
            return self

        def predict_proba(self, X):
            return np.column_stack([np.zeros(len(X)), np.ones(len(X))])

    monkeypatch.setattr(model.models, "make", lambda *a, **k: Fake())
    dates = pd.bdate_range("2020-01-01", periods=80)
    idx = pd.MultiIndex.from_product([dates, ["AAA.TO", "BBB.TO"]], names=["Date", "ticker"])
    data = pd.DataFrame({"ret_1d": 0.0, "ret_5d": 0.1, TARGET: 1.0, TARGET_RET: 0.01}, index=idx)
    model.walk_forward(data, min_train_days=50, step_days=10, hold_days=1,
                       drop_features=("ret_1d",))
    assert seen["cols"] == ["ret_5d"]


def test_the_calendar_includes_the_holding_week_and_matches_the_ledger():
    days, bars, market = _world()
    preds = _preds([("2024-01-05", "AAA.TO", 0.9)])
    account = replay.replay(preds, bars, market, hold_days=5, top_n=1, cost=0.0,
                            holdout_start=pd.Timestamp("2024-02-01"))
    signal = pd.Timestamp("2024-01-05")
    exit_ = pd.Timestamp("2024-01-12")
    short = study.development_weeks(market, signal, signal, pd.Timestamp("2024-02-01"))
    full = study.development_weeks(market, signal, account["daily"].index.max(),
                                   pd.Timestamp("2024-02-01"))
    assert exit_ not in short
    assert exit_ in full
    weeks = study.weeks_from_equity(account["daily"], account["stats"]["capital"], full)
    study.assert_reconciles("echo", account, weeks)
    short_weeks = study.weeks_from_equity(account["daily"], account["stats"]["capital"], short)
    compounded = float((1 + short_weeks).prod() - 1)
    assert compounded != pytest.approx(account["stats"]["total_return"])


def test_a_skip_marker_is_not_a_validated_seed(tmp_path):
    (tmp_path / "gbm_r-s0.csv.gz").write_bytes(b"skip\n")
    assert study.validated_seeds(tmp_path, "gbm_r") == []


def test_the_calendar_must_reach_the_last_mark():
    daily = pd.DataFrame({"equity": [1.0, 1.1]}, index=pd.to_datetime(["2024-01-08", "2024-01-12"]))
    account = {"daily": daily}
    short = pd.to_datetime(["2024-01-05"])
    with pytest.raises(replay.ReplayError, match="still held"):
        study.assert_calendar_covers_marks(short, {"echo": account}, pd.Timestamp("2024-02-01"))


def test_an_unresolved_exit_fails_the_evaluation():
    account = {"stats": {"capital": 100.0, "ending_equity": 100.0, "unresolved_exits": 1},
               "daily": pd.DataFrame({"equity": [100.0]}),
               "ledger": pd.DataFrame({"status": ["unresolved_exit"]})}
    with pytest.raises(replay.ReplayError, match="unresolved"):
        study.assert_reconciles("echo", account, pd.Series([0.0]))


def test_paired_weeks_keep_cash_weeks_the_other_account_did_not_mark():
    idx = pd.bdate_range("2024-01-05", periods=3, freq="W-FRI")
    echo = pd.Series([0.01, 0.02], index=idx[:2])
    rev = pd.Series([0.0], index=idx[1:2])
    paired = study.paired_weeks(echo, rev, idx)
    assert paired["weeks"] == 3
    # The last week is cash for both, so it does not add a gap.
    # The first week exists only for ECHO and counts in full.
    assert paired["mean_diff"] == pytest.approx((0.01 + 0.02 + 0.0) / 3)


def test_frozen_prices_are_required(monkeypatch):
    monkeypatch.setattr("stocktracker.freeze.exists", lambda: False)
    with pytest.raises(replay.ReplayError, match="frozen"):
        study.require_frozen({})


def test_a_name_with_a_price_but_no_score_is_reported_and_not_refit():
    days = pd.bdate_range("2024-01-05", periods=2)
    bars = {t: pd.DataFrame({"Close": 1.0}, index=days) for t in ("AAA.TO", "BBB.TO", "CCC.TO")}
    idx = pd.MultiIndex.from_tuples([(days[0], "AAA.TO"), (days[0], "BBB.TO")], names=["Date", "ticker"])
    preds = pd.DataFrame({"prob": [0.2, 0.9]}, index=idx)
    found = study.audit_eligibility(preds, bars, top_n=2)
    assert found["dates_with_unscored_names"] == 1
    assert found["material"] is False


def test_the_job_list_is_the_reduced_grid():
    paths = [j["path"] for j in study.jobs()]
    assert any(p.endswith("gbm-s4.csv.gz") for p in paths)
    assert any(p.endswith("gbm_r-s0.csv.gz") for p in paths)
    assert not any(p.endswith("gbm_r-s1.csv.gz") for p in paths)
    assert any(p.endswith("gbm_rank-s0-ablate.csv.gz") for p in paths)
    assert not any("noise" in p for p in paths)
    assert study.PROTOCOL["promoted"] is False
