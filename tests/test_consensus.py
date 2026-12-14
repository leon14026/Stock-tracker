"""ECHO Consensus v1 uses one fixed rule. These tests do not train a model."""

import pandas as pd

from stocktracker import consensus, replay
from stocktracker.features import TARGET, TARGET_RET


def _frame(rows):
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(d), t) for d, t, _ in rows], names=["Date", "ticker"])
    return pd.DataFrame({"prob": [s for *_, s in rows], TARGET: 1.0, TARGET_RET: 0.01}, index=idx)


def test_equal_percentiles_pick_the_name_that_ranks_high_on_all_three():
    day = "2024-01-05"
    frames = {
        "gbm_r": _frame([(day, "AAA.TO", 0.9), (day, "BBB.TO", 0.1), (day, "CCC.TO", 0.5)]),
        "gbm_rank": _frame([(day, "AAA.TO", 0.1), (day, "BBB.TO", 0.9), (day, "CCC.TO", 0.5)]),
        "reversal": _frame([(day, "AAA.TO", 0.2), (day, "BBB.TO", 0.2), (day, "CCC.TO", 0.8)]),
    }
    scores = consensus.combine(frames)
    day_scores = scores.xs(pd.Timestamp(day))
    assert list(replay.select(day_scores, 1)) == ["CCC.TO"]
    assert list(replay.select(day_scores, 2)) == ["CCC.TO", "AAA.TO"]


def test_consensus_replay_reconciles_and_is_not_a_promotion():
    days = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"])
    def bars_for(close):
        return pd.DataFrame({"Open": 100.0, "High": 110.0, "Low": 90.0, "Close": close, "Volume": 1.0},
                            index=pd.DatetimeIndex(days))
    bars = {"AAA.TO": bars_for(110.0), "BBB.TO": bars_for(100.0), "CCC.TO": bars_for(105.0)}
    market = bars_for(100.0)
    day = "2024-01-05"
    frames = {
        "gbm_r": _frame([(day, "AAA.TO", 0.2), (day, "BBB.TO", 0.3), (day, "CCC.TO", 0.9)]),
        "gbm_rank": _frame([(day, "AAA.TO", 0.2), (day, "BBB.TO", 0.4), (day, "CCC.TO", 0.8)]),
        "reversal": _frame([(day, "AAA.TO", 0.1), (day, "BBB.TO", 0.2), (day, "CCC.TO", 0.7)]),
    }
    scores = consensus.combine(frames)
    account = replay.replay(scores, bars, market, hold_days=5, top_n=1, cost=0.001,
                            holdout_start=pd.Timestamp("2024-02-01"))
    calendar = consensus.study.development_weeks(
        market, pd.Timestamp(day), account["daily"].index.max(), pd.Timestamp("2024-02-01"))
    weeks = consensus.study.weeks_from_equity(account["daily"], account["stats"]["capital"], calendar)
    consensus.study.assert_reconciles("consensus", account, weeks)
    assert list(account["ledger"]["ticker"]) == ["CCC.TO"]
    assert account["stats"]["unresolved_exits"] == 0
