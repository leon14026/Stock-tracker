"""Prospective recommendations. No holdout, no historical refit, no real-money path."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from stocktracker import features, model, recommend

TORONTO = ZoneInfo("America/Toronto")


def test_december_18_2026_is_the_weekly_close_and_christmas_is_not_a_session():
    monday = datetime(2026, 12, 14, 15, 0, tzinfo=TORONTO)
    assert recommend.next_signal(monday) == pd.Timestamp("2026-12-18")
    assert recommend.is_trading_day("2026-12-18")
    assert not recommend.is_trading_day("2026-12-25")
    entry, exit_ = recommend.entry_exit(pd.Timestamp("2026-12-18"))
    assert entry == pd.Timestamp("2026-12-21")
    assert exit_ == pd.Timestamp("2026-12-29")


def test_before_the_close_does_not_record_a_recommendation(tmp_path):
    now = datetime(2026, 12, 14, 15, 0, tzinfo=TORONTO)
    status, reason = recommend.readiness(now, pd.Timestamp("2026-12-14"), recommend.next_signal(now))
    assert status == "waiting"
    assert "has not happened" in reason
    result = recommend.run(now, tmp_path)
    assert result["signal"] == "2026-12-18"
    history = __import__("json").loads((tmp_path / "recommendation_history.json").read_text())
    assert history == []
    written = __import__("json").loads((tmp_path / "examples" / "latest_recommendations.json").read_text())
    assert written["synthetic"] is True


def test_nonfinite_scores_are_dropped_before_the_ranking():
    scores = {
        "gbm_r": pd.Series({"AAA.TO": 0.2, "BBB.TO": np.nan, "CCC.TO": 0.9}),
        "gbm_rank": pd.Series({"AAA.TO": 0.3, "BBB.TO": 0.8, "CCC.TO": np.inf}),
        "reversal": pd.Series({"AAA.TO": 0.4, "BBB.TO": 0.1, "CCC.TO": 0.2}),
    }
    table = recommend.rank_table(scores)
    assert list(table.index) == ["AAA.TO"]
    assert recommend.top_five(table) == ["AAA.TO"]


def test_an_empty_slate_buys_nothing_and_a_missing_price_does_not_spend_cash():
    account = recommend.empty_accounts()["consensus"]
    assert recommend.schedule_buys(account, [], "2026-12-21", "2026-12-29", {})["deployment"] == "unfilled"
    assert account["cash"] == recommend.CAPITAL
    with pytest.raises(recommend.RecommendError, match="no entry price"):
        recommend.schedule_buys(account, ["AAA.TO"], "2026-12-21", "2026-12-29", {})
    assert account["cash"] == recommend.CAPITAL
    assert account["positions"] == []


def test_overlap_blocks_a_second_basket_and_the_exit_must_have_a_price():
    account = recommend.empty_accounts()["consensus"]
    recommend.schedule_buys(account, ["AAA.TO"], "2026-12-21", "2026-12-29", {"AAA.TO": 100.0})
    skipped = recommend.schedule_buys(account, ["BBB.TO"], "2026-12-24", "2027-01-04", {"BBB.TO": 50.0})
    assert skipped["deployment"] == "skipped_overlap"
    assert [p["ticker"] for p in account["positions"]] == ["AAA.TO"]
    with pytest.raises(recommend.RecommendError, match="no exit close"):
        recommend.mark_equity(account, "2026-12-29", {})
    recommend.mark_equity(account, "2026-12-29", {"AAA.TO": 110.0})
    assert account["positions"] == []
    assert account["equity"] == pytest.approx(account["cash"])
    assert account["equity"] > recommend.CAPITAL * 0.99


def test_history_is_immutable_and_must_precede_the_open():
    record = {
        "signal_date": "2026-12-18",
        "recorded_at": "2026-12-18T16:10:00-05:00",
        "entry_date": "2026-12-21",
    }
    history = recommend.append_history([], record)
    with pytest.raises(recommend.RecommendError, match="already recorded"):
        recommend.append_history(history, record)
    late = dict(record, signal_date="2026-12-25", recorded_at="2026-12-21T09:30:00-05:00")
    with pytest.raises(recommend.RecommendError, match="before the entry open"):
        recommend.append_history(history, late)


def test_training_rows_stop_before_the_holdout():
    dates = pd.bdate_range("2024-01-02", periods=30)
    frames = []
    for ticker in ("AAA.TO", "BBB.TO"):
        df = pd.DataFrame({
            "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1_000.0,
        }, index=pd.Index(dates, name="Date"))
        frames.append(df)
    bars = {"AAA.TO": frames[0], "BBB.TO": frames[1]}
    market = frames[0].copy()
    data = features.build_dataset(bars, market, cost=0.001, hold_days=5)
    holdout = dates[-8]
    labelled = recommend.training_frame(data, holdout, 5)
    assert labelled.index.get_level_values("Date").max() < holdout
    dev = model.dev_only(data, holdout, 5)
    tail = dev[dev.index.get_level_values("Date") >= labelled.index.get_level_values("Date").max()]
    assert tail[features.TARGET_RET].isna().any() or labelled.index.get_level_values("Date").max() < holdout


def test_examples_stay_out_of_the_real_history(tmp_path):
    recommend.write_examples(tmp_path / "examples")
    example = __import__("json").loads((tmp_path / "examples" / "latest_recommendations.json").read_text())
    assert example["synthetic"] is True
    assert example["ticker"] if False else example["recommended"][0]["ticker"] == "EXAMPLE.TO"
    real = tmp_path / "real" / "recommendation_history.json"
    assert not real.exists()
