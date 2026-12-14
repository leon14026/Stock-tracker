"""Prospective recommendations. No holdout, no historical refit, no real-money path."""

import argparse
import json
from datetime import datetime
from pathlib import Path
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
    before_early = datetime(2026, 12, 24, 12, 59, tzinfo=TORONTO)
    after_early = datetime(2026, 12, 24, 13, 0, tzinfo=TORONTO)
    assert recommend.readiness(before_early, pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-24"))[0] == "waiting"
    assert recommend.readiness(after_early, pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-24"))[0] == "ready"


def test_before_the_close_does_not_record_a_recommendation(tmp_path):
    now = datetime(2026, 12, 14, 15, 0, tzinfo=TORONTO)
    status, reason = recommend.readiness(now, pd.Timestamp("2026-12-14"), recommend.next_signal(now))
    assert status == "waiting"
    assert "has not happened" in reason
    result = recommend.run(now, tmp_path)
    assert result["signal"] == "2026-12-18"
    history = json.loads((tmp_path / "recommendation_history.json").read_text())
    assert history == []
    assert not (tmp_path / "latest_recommendations.json").exists()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["status"] == "waiting"
    written = json.loads((tmp_path / "examples" / "latest_recommendations.json").read_text())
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
    missed = recommend.schedule_buys(account, ["AAA.TO", "BBB.TO"], "2026-12-21", "2026-12-29", {"AAA.TO": 100.0})
    assert missed["unfilled"] == ["BBB.TO"]
    assert [row["ticker"] for row in account["positions"]] == ["AAA.TO"]
    assert account["cash"] == pytest.approx(recommend.CAPITAL * 4 / 5)


def test_overlap_blocks_a_second_basket_and_the_exit_must_have_a_price():
    account = recommend.empty_accounts()["consensus"]
    recommend.schedule_buys(account, ["AAA.TO", "BBB.TO"], "2026-12-21", "2026-12-29",
                            {"AAA.TO": 100.0, "BBB.TO": 50.0})
    skipped = recommend.schedule_buys(account, ["CCC.TO"], "2026-12-24", "2027-01-04", {"CCC.TO": 50.0})
    assert skipped["deployment"] == "skipped_overlap"
    assert [p["ticker"] for p in account["positions"]] == ["AAA.TO", "BBB.TO"]
    cash_before = account["cash"]
    with pytest.raises(recommend.RecommendError, match="no exit close"):
        recommend.mark_equity(account, "2026-12-29", {"AAA.TO": 110.0})
    assert account["cash"] == cash_before
    assert [p["ticker"] for p in account["positions"]] == ["AAA.TO", "BBB.TO"]
    recommend.mark_equity(account, "2026-12-29", {"AAA.TO": 110.0, "BBB.TO": 55.0})
    sold = account["cash"]
    recommend.mark_equity(account, "2026-12-29", {"AAA.TO": 110.0, "BBB.TO": 55.0})
    assert account["cash"] == sold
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


def _sessions():
    days = pd.bdate_range("2026-09-01", "2026-12-31")
    return [day for day in days if recommend.is_trading_day(day)]


def _write_tape(directory: Path, sessions, aaa_exit=110.0):
    directory.mkdir(parents=True, exist_ok=True)
    names = ["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO",
             "FFF.TO", "GGG.TO", "HHH.TO", "III.TO", "JJJ.TO", "XIU.TO"]
    for ticker in names:
        rows = []
        for day in sessions:
            price = 30.0 if ticker == "XIU.TO" else 100.0
            close = price
            opened = price
            if ticker == "XIU.TO" and day == pd.Timestamp("2026-12-29"):
                close = 31.0
            if ticker in {"AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO"} and day == pd.Timestamp("2026-12-29"):
                close = 110.0 if ticker != "AAA.TO" else aaa_exit
            if ticker == "EEE.TO" and day == pd.Timestamp("2026-12-21"):
                opened = float("nan")
            rows.append({"Date": day, "Open": opened, "High": max(opened, close) if pd.notna(opened) else close,
                         "Low": min(opened, close) if pd.notna(opened) else close, "Close": close, "Volume": 1_000_000})
        pd.DataFrame(rows).set_index("Date").to_csv(directory / f"{ticker}.csv")


def _scores():
    names = ["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO",
             "FFF.TO", "GGG.TO", "HHH.TO", "III.TO", "JJJ.TO"]

    def ranked(order):
        scores = {ticker: 0.0 for ticker in names}
        for place, ticker in enumerate(order):
            scores[ticker] = float(len(order) - place)
        return scores

    return {
        "2026-12-18": ranked(["EEE.TO", "DDD.TO", "CCC.TO", "BBB.TO", "AAA.TO"]),
        "2026-12-24": ranked(["JJJ.TO", "III.TO", "HHH.TO", "GGG.TO", "FFF.TO"]),
        "2026-12-31": ranked(["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO"]),
    }


def _clock(day, hour, minute):
    return datetime(2026, int(day[5:7]), int(day[8:10]), hour, minute, tzinfo=TORONTO).isoformat()


def _command(when, prices, out, models):
    from stocktracker.cli import cmd_recommend
    cmd_recommend(argparse.Namespace(as_of=when, prices=str(prices), directory=str(out), models=str(models)))


def test_command_tracks_the_december_book(tmp_path):
    import joblib
    prices = tmp_path / "prices"
    out = tmp_path / "book"
    sessions = _sessions()
    _write_tape(prices, sessions)
    by_date = _scores()
    models = tmp_path / "models.joblib"
    joblib.dump({name: recommend.ScriptedScores(by_date) for name in recommend.COMPONENTS}, models)

    _command(_clock("2026-12-18", 15, 0), prices, out, models)
    assert json.loads((out / "recommendation_history.json").read_text()) == []
    assert not (out / "latest_recommendations.json").exists()
    assert json.loads((out / "status.json").read_text())["status"] == "waiting"

    _command(_clock("2026-12-18", 16, 5), prices, out, models)
    history = json.loads((out / "recommendation_history.json").read_text())
    assert [row["signal_date"] for row in history] == ["2026-12-18"]
    assert history[0]["entry_date"] == "2026-12-21"
    assert history[0]["exit_date"] == "2026-12-29"
    assert [row["ticker"] for row in history[0]["recommended"]] == ["EEE.TO", "DDD.TO", "CCC.TO", "BBB.TO", "AAA.TO"]
    assert history[0]["synthetic"] is False
    first_sha = history[0]["sha256"]
    assert datetime.fromisoformat(history[0]["recorded_at"]) < datetime(2026, 12, 21, 9, 30, tzinfo=TORONTO)

    _command(_clock("2026-12-18", 16, 10), prices, out, models)
    again = json.loads((out / "recommendation_history.json").read_text())
    assert len(again) == 1 and again[0]["sha256"] == first_sha

    _command(_clock("2026-12-21", 10, 0), prices, out, models)
    portfolio = json.loads((out / "portfolio.json").read_text())
    held = [row["ticker"] for row in portfolio["accounts"]["consensus"]["positions"]]
    assert held == ["DDD.TO", "CCC.TO", "BBB.TO", "AAA.TO"]
    assert portfolio["accounts"]["consensus"]["cash"] == pytest.approx(recommend.CAPITAL / 5)
    assert json.loads((out / "latest_recommendations.json").read_text())["signal_date"] == "2026-12-18"
    assert json.loads((out / "status.json").read_text())["status"] == "waiting"

    _command(_clock("2026-12-24", 12, 59), prices, out, models)
    assert [row["signal_date"] for row in json.loads((out / "recommendation_history.json").read_text())] == ["2026-12-18"]

    _command(_clock("2026-12-24", 13, 5), prices, out, models)
    history = json.loads((out / "recommendation_history.json").read_text())
    assert [row["signal_date"] for row in history] == ["2026-12-18", "2026-12-24"]
    assert history[1]["entry_date"] == "2026-12-29"
    assert json.loads((out / "latest_recommendations.json").read_text())["signal_date"] == "2026-12-24"

    _write_tape(prices, sessions, aaa_exit=float("nan"))
    with pytest.raises(SystemExit) as failure:
        _command(_clock("2026-12-29", 16, 5), prices, out, models)
    assert failure.value.code == 1
    portfolio = json.loads((out / "portfolio.json").read_text())
    assert portfolio["accounts"]["consensus"]["cash"] == pytest.approx(recommend.CAPITAL / 5)
    assert "AAA.TO" in [row["ticker"] for row in portfolio["accounts"]["consensus"]["positions"]]
    assert json.loads((out / "status.json").read_text())["status"] == "error"

    _write_tape(prices, sessions, aaa_exit=110.0)
    _command(_clock("2026-12-29", 16, 5), prices, out, models)
    portfolio = json.loads((out / "portfolio.json").read_text())
    slot = recommend.CAPITAL / 5
    notional = slot / (1 + recommend.COST)
    expected = slot + 4 * notional * 1.1
    consensus = portfolio["accounts"]["consensus"]
    assert consensus["positions"] == []
    assert consensus["cash"] == pytest.approx(expected)
    assert consensus["equity"] == pytest.approx(consensus["cash"])
    for name in ("gbm_r", "gbm_rank", "reversal"):
        assert portfolio["accounts"][name]["cash"] == pytest.approx(expected)
    xiu_notional = recommend.CAPITAL / (1 + recommend.COST)
    held_xiu = portfolio["accounts"]["XIU"]
    assert held_xiu["role"] == "XIU buy and hold"
    assert len(held_xiu["positions"]) == 1 and held_xiu["positions"][0]["exit"] is None
    assert held_xiu["equity"] == pytest.approx((xiu_notional / 30) * 31)
    matched = portfolio["accounts"]["XIU_matched"]
    assert matched["role"] == "XIU matched timing"
    assert matched["positions"] == []
    assert matched["cash"] == pytest.approx((xiu_notional / 30) * 31)
    transactions = json.loads((out / "transactions.json").read_text())
    assert sum(1 for row in transactions if row["account"] == "consensus" and row["kind"] == "filled"
               and row["signal"] == "2026-12-18") == 1
    assert any(row["account"] == "consensus" and row["kind"] == "skipped_overlap" and row["signal"] == "2026-12-24"
               for row in transactions)
    assert not any(row["ticker"] == "FFF.TO" for row in portfolio["accounts"]["consensus"]["positions"])

    _command(_clock("2026-12-29", 16, 10), prices, out, models)
    rerun = json.loads((out / "portfolio.json").read_text())["accounts"]["consensus"]["cash"]
    assert rerun == pytest.approx(expected)

    _command(_clock("2026-12-31", 16, 5), prices, out, models)
    history = json.loads((out / "recommendation_history.json").read_text())
    assert [row["signal_date"] for row in history] == ["2026-12-18", "2026-12-24", "2026-12-31"]
    assert history[-1]["entry_date"] == "2027-01-04"
    assert json.loads((out / "portfolio.json").read_text())["accounts"]["consensus"]["positions"] == []
    example = json.loads((out / "examples" / "latest_recommendations.json").read_text())
    assert example["synthetic"] is True
    assert all(not row.get("synthetic") for row in history)
    assert "EXAMPLE.TO" not in json.dumps(history)

    stale_prices = tmp_path / "stale-prices"
    stale_out = tmp_path / "stale-book"
    short = [day for day in sessions if day <= pd.Timestamp("2026-12-17")]
    _write_tape(stale_prices, short)
    with pytest.raises(SystemExit):
        _command(_clock("2026-12-18", 16, 5), stale_prices, stale_out, models)
    assert json.loads((stale_out / "status.json").read_text())["status"] == "stale"
    assert json.loads((stale_out / "recommendation_history.json").read_text()) == []
    assert not (stale_out / "latest_recommendations.json").exists()


def _flat_tape(directory: Path, sessions, names, xiu_close, blank=None):
    directory.mkdir(parents=True, exist_ok=True)
    for ticker in list(names) + ["XIU.TO"]:
        rows = []
        for day in sessions:
            price = float(xiu_close.get(str(pd.Timestamp(day).date()), 30.0) if ticker == "XIU.TO" else 100.0)
            opened = price
            close = price
            if blank and blank[0] == ticker and pd.Timestamp(blank[1]) == pd.Timestamp(day):
                close = float("nan")
            high = max(x for x in (opened, close) if pd.notna(x))
            low = min(x for x in (opened, close) if pd.notna(x))
            rows.append({"Date": day, "Open": opened, "High": high, "Low": low, "Close": close, "Volume": 1_000_000})
        pd.DataFrame(rows).set_index("Date").to_csv(directory / f"{ticker}.csv")


def test_buy_and_hold_keeps_the_gap_and_a_late_restart_matches(tmp_path):
    """XIU jumps over the weekend between two baskets, then a later exit is missed.

    Buy-and-hold keeps the shares it bought at the first fill, so it keeps the
    jump and pays once. Matched timing sold before the jump and pays again.
    A second book skips that later exit and restarts after the next entry. Its
    cash, positions, transactions and equity curves match the book that did not skip.
    """
    import joblib
    first = pd.Timestamp("2026-03-06")
    assert recommend.week_signal(first) == first
    _entry, first_exit = recommend.entry_exit(first)
    second = first_exit
    second_entry, second_exit = recommend.entry_exit(second)
    third_entry, _third_exit = recommend.entry_exit(second_exit)
    assert str(second_entry.date()) == "2026-03-16"
    assert str(second_exit.date()) == "2026-03-20"
    assert str(third_entry.date()) == "2026-03-23"
    sessions = [day for day in pd.bdate_range("2026-01-05", "2026-03-27") if recommend.is_trading_day(day)]
    names = ["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO", "FFF.TO"]
    xiu = {str(day.date()): (40.0 if day >= second_entry else 30.0) for day in sessions}
    order = {ticker: 0.0 for ticker in names}
    for place, ticker in enumerate(["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO"]):
        order[ticker] = float(5 - place)
    by_date = {str(day.date()): dict(order) for day in (first, second, second_exit)}
    models = tmp_path / "models.joblib"
    joblib.dump({name: recommend.ScriptedScores(by_date) for name in recommend.COMPONENTS}, models)
    prices = tmp_path / "prices"
    _flat_tape(prices, sessions, names, xiu)

    def run_days(out, days):
        for day in days:
            _command(_clock(str(pd.Timestamp(day).date()), 16, 5), prices, out, models)

    full, late = tmp_path / "full", tmp_path / "late"
    shared = ["2026-03-06", "2026-03-09", "2026-03-12", "2026-03-13", "2026-03-16", "2026-03-19"]
    run_days(full, shared)
    run_days(late, shared)
    held = json.loads((full / "portfolio.json").read_text())["accounts"]
    shares = (recommend.CAPITAL / (1 + recommend.COST)) / 30
    assert held["XIU"]["equity"] == pytest.approx(shares * 40)
    assert held["XIU_matched"]["equity"] == pytest.approx((recommend.CAPITAL / (1 + recommend.COST)) / (1 + recommend.COST))
    txs = json.loads((full / "transactions.json").read_text())
    assert sum(1 for row in txs if row["account"] == "XIU" and row["kind"] == "filled") == 1
    assert sum(1 for row in txs if row["account"] == "XIU_matched" and row["kind"] == "filled") == 2

    run_days(full, ["2026-03-20", "2026-03-23"])
    history = json.loads((full / "recommendation_history.json").read_text())
    late_history = json.loads((late / "recommendation_history.json").read_text())
    late_history.append(history[-1])
    (late / "recommendation_history.json").write_text(json.dumps(late_history, indent=2) + "\n")
    _command(_clock("2026-03-23", 16, 5), prices, late, models)

    full_book = json.loads((full / "portfolio.json").read_text())
    late_book = json.loads((late / "portfolio.json").read_text())
    assert late_book["accounts"] == full_book["accounts"]
    assert json.loads((late / "transactions.json").read_text()) == json.loads((full / "transactions.json").read_text())
    assert late_book["settled_through"] == "2026-03-23"


def test_real_estimators_score_and_reload_from_cache(tmp_path):
    rng = np.random.default_rng(1)
    sessions = [day for day in pd.bdate_range("2024-01-02", periods=140) if recommend.is_trading_day(day)]
    signal = [day for day in sessions if int(day.day_of_week) == 4][-1]
    names = ["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO", "FFF.TO", "GGG.TO", "HHH.TO"]
    prices = tmp_path / "prices"
    prices.mkdir()
    for index, ticker in enumerate(names + ["XIU.TO"]):
        walk = 100 * np.cumprod(1 + (index - 4) * 0.001 + rng.normal(0, 0.01, len(sessions)))
        frame = pd.DataFrame({
            "Open": walk, "High": walk * 1.01, "Low": walk * 0.99, "Close": walk, "Volume": 1_000_000.0,
        }, index=pd.Index(sessions, name="Date"))
        frame.to_csv(prices / f"{ticker}.csv")
    bars, market = recommend.load_price_dir(prices)
    stocks = {ticker: frame for ticker, frame in bars.items() if ticker != "XIU.TO"}
    labelled = recommend.training_frame(
        features.build_dataset(stocks, market, cost=recommend.COST, hold_days=recommend.HOLD_DAYS), signal, 5)
    assert labelled.index.get_level_values("Date").max() < signal
    assert not (labelled.index.get_level_values("Date") >= pd.Timestamp("2025-12-01")).any()
    cache = tmp_path / "cache"
    fitted, trained = recommend.load_or_fit(labelled, "smoke-v1", cache)
    assert trained is True
    now = datetime(signal.year, signal.month, signal.day, 16, 5, tzinfo=TORONTO)
    out = tmp_path / "out"
    recommend.run(now=now, directory=out, bars=bars, market=market, fitted=fitted)
    card = json.loads((out / "latest_recommendations.json").read_text())
    picks = [row["ticker"] for row in card["recommended"]]
    assert len(picks) == 5 and len(set(picks)) == 5
    for row in card["ranking"]:
        for name in recommend.COMPONENTS:
            score = row["component_scores"][name]
            assert score is not None and np.isfinite(score)
    reloaded, trained_again = recommend.load_or_fit(labelled, "smoke-v1", cache)
    assert trained_again is False
    again = tmp_path / "again"
    recommend.run(now=now, directory=again, bars=bars, market=market, fitted=reloaded)
    second = json.loads((again / "latest_recommendations.json").read_text())
    assert second["sha256"] == card["sha256"]
    assert [row["ticker"] for row in second["recommended"]] == picks


def test_examples_stay_out_of_the_real_history(tmp_path):
    recommend.write_examples(tmp_path / "examples")
    example = json.loads((tmp_path / "examples" / "latest_recommendations.json").read_text())
    assert example["synthetic"] is True
    assert example["ticker"] if False else example["recommended"][0]["ticker"] == "EXAMPLE.TO"
    real = tmp_path / "real" / "recommendation_history.json"
    assert not real.exists()
