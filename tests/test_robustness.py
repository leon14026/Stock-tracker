"""The nomination rule. A passing toy report still has promoted = false."""

import pandas as pd

from stocktracker import robustness


def _weeks(n=40, edge=0.01):
    idx = pd.bdate_range("2021-01-08", periods=n, freq="W-FRI")
    return pd.Series(edge, index=idx), pd.Series(0.0, index=idx)


def _ledger(names):
    rows = [{"status": "filled", "ticker": t, "signal": i, "shares": 1.0,
             "entry_px": 10.0, "exit_px": 10.0, "cost_paid": 0.0} for i, t in enumerate(names)]
    return pd.DataFrame(rows)


def _report():
    return {
        "primary": {"ci_lo": 0.005, "ci_hi": 0.02, "first_half": 0.01, "second_half": 0.01},
        "accounts": {
            "gbm_r": {"total_return": 0.20, "ahead_of_xiu": True},
            "reversal": {"total_return": 0.05},
        },
        "costs": {"gbm_r": {"0.003": 0.12}, "reversal": {"0.003": 0.04}},
        "seeds": {"gbm_r": [{"seed": i, "total_return": 0.15} for i in range(5)]},
        "ablation": {"gbm_r": {"total_return": 0.08}},
    }


def _market(index):
    close = pd.Series(range(len(index)), index=index, dtype=float) + 100
    # Make the second half fall so both regimes exist.
    close.iloc[len(close) // 2:] = close.iloc[len(close) // 2] - pd.Series(
        range(len(close) - len(close) // 2), index=close.index[len(close) // 2:], dtype=float)
    return pd.DataFrame({"Close": close, "Open": close})


def test_a_clean_result_is_nominated_and_still_not_promoted():
    echo, rev = _weeks()
    names = ["RY.TO", "ENB.TO", "ABX.TO"] * 12
    groups = {"RY.TO": "banks", "ENB.TO": "pipelines", "ABX.TO": "gold"}
    out = robustness.assess(_report(), echo, rev, _ledger(names), _market(echo.index), groups, list(groups))
    assert out["promoted"] is False
    assert out["candidate"] == "gbm_r"
    assert out["reasons"] == []
    assert out["survivorship"]["delisted_names_in_the_frozen_set"] == 0
    assert out["regimes"]["paired_difference"]["weeks"] == 40


def test_one_seed_is_not_robustness_evidence():
    echo, rev = _weeks()
    report = _report()
    report["seeds"] = {"gbm_r": [{"seed": 0, "total_return": 0.15}]}
    names = ["RY.TO", "ENB.TO", "ABX.TO"] * 12
    groups = {"RY.TO": "banks", "ENB.TO": "pipelines", "ABX.TO": "gold"}
    out = robustness.assess(report, echo, rev, _ledger(names), _market(echo.index), groups, list(groups))
    assert out["promoted"] is False
    assert out["candidate"] is None
    assert out["seed_stability"] == "not_evaluated"
    assert out["nomination"] == "withheld"
    assert any("not robustness evidence" in r for r in out["reasons"])


def test_a_positive_half_mean_whose_interval_crosses_zero_is_not_enough():
    first = [0.02] * 8
    second = [1.0, 1.0, 1.0, 1.0, -0.9, -0.9, -0.9, -0.9]
    diff = pd.Series(first + second)
    halves = robustness.half_intervals(diff)
    assert halves["first_half"]["mean"] > 0 and halves["first_half"]["ci_lo"] > 0
    assert halves["second_half"]["mean"] > 0
    assert halves["second_half"]["ci_lo"] is None or halves["second_half"]["ci_lo"] <= 0
    idx = pd.bdate_range("2021-01-08", periods=16, freq="W-FRI")
    echo = pd.Series(diff.to_numpy(), index=idx)
    rev = pd.Series(0.0, index=idx)
    report = _report()
    names = ["RY.TO", "ENB.TO", "ABX.TO"] * 8
    groups = {"RY.TO": "banks", "ENB.TO": "pipelines", "ABX.TO": "gold"}
    out = robustness.assess(report, echo, rev, _ledger(names), _market(idx), groups, list(groups))
    assert out["candidate"] is None
    assert any("second half" in r for r in out["reasons"])


def test_a_zero_interval_or_a_concentrated_book_is_not_nominated():
    echo, rev = _weeks()
    report = _report()
    report["primary"]["ci_lo"] = -0.001
    groups = {"RY.TO": "banks"}
    out = robustness.assess(report, echo, rev, _ledger(["RY.TO"] * 10), _market(echo.index), groups, ["RY.TO"])
    assert out["promoted"] is False
    assert out["candidate"] is None
    assert any("interval" in r.lower() or "zero" in r.lower() for r in out["reasons"])
    assert any("industry" in r for r in out["reasons"])


def test_five_great_weeks_do_not_count_as_an_edge():
    idx = pd.bdate_range("2021-01-08", periods=40, freq="W-FRI")
    diff = pd.Series(0.0, index=idx)
    diff.iloc[:5] = 0.2
    band = robustness.uncertainty(diff)
    assert band["mean_without_best_weeks"] == 0.0


def test_the_recommendation_is_not_a_trading_config(tmp_path):
    robustness.save_does_not_touch_trading(tmp_path / "reports" / "replay" / "robustness")
    try:
        robustness.save_does_not_touch_trading(tmp_path / "config")
    except robustness.replay.ReplayError:
        return
    raise AssertionError("a recommendation must not be written into config")
