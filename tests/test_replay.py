"""Funded-account replay. The old backtest is left alone on purpose: it still
compounds overlapping weeks as separate money, which is how the saved
leaderboard and ECHO report were built."""

import pandas as pd
import pytest

from stocktracker import audit, backtest, features, model, replay, synthetic
from stocktracker.features import TARGET_RET


def _frame(index, mapping):
    rows = []
    for day in index:
        if day not in mapping:
            continue
        o, c = mapping[day]
        rows.append({"Date": day, "Open": o, "High": max(o, c), "Low": min(o, c),
                     "Close": c, "Volume": 1_000_000})
    return pd.DataFrame(rows).set_index("Date")


def _market(days, open_=100.0, close=100.0):
    idx = pd.DatetimeIndex(days)
    return pd.DataFrame({"Open": open_, "High": close, "Low": open_, "Close": close, "Volume": 1.0},
                        index=idx)


def _preds(rows):
    """rows: (date, ticker, score)."""
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(d), t) for d, t, _ in rows], names=["Date", "ticker"])
    return pd.DataFrame({"prob": [s for *_, s in rows], TARGET_RET: 0.01}, index=idx)


def _flat(days, ticker, open_=100.0, close=100.0, skip=()):
    return {pd.Timestamp(d): (open_, close) for d in days if pd.Timestamp(d) not in {pd.Timestamp(s) for s in skip}}


DAYS = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"])


def test_entry_day_uses_the_open_not_the_previous_close():
    # Previous close is 50. The buy is at 100 and the close is 110, so the
    # account is up 10% before cost, not up 120%.
    prices = {d: (110.0, 110.0) for d in DAYS}
    prices[pd.Timestamp("2024-01-05")] = (50.0, 50.0)
    prices[pd.Timestamp("2024-01-08")] = (100.0, 110.0)
    bars = {"AAA.TO": _frame(DAYS, prices)}
    market = _market(DAYS, open_=20.0, close=20.0)
    market.loc[pd.Timestamp("2024-01-08"), "Open"] = 10.0
    market.loc[pd.Timestamp("2024-01-12"), "Close"] = 12.0
    out = replay.replay(_preds([("2024-01-05", "AAA.TO", 0.9)]), bars, market, top_n=1, cost=0.001)
    assert out["stats"]["total_return"] == pytest.approx(1.10 / 1.001 - 1, rel=1e-9)
    assert out["xiu"]["entry"] == pd.Timestamp("2024-01-08")
    assert out["xiu"]["exit"] == pd.Timestamp("2024-01-12")
    assert out["xiu"]["gross_return"] == pytest.approx(0.2)
    assert out["xiu"]["net_return"] == pytest.approx(1.2 / 1.001 - 1)
    assert "signal close" in out["xiu"]["convention"]


def test_holiday_overlap_is_skipped_and_the_old_backtest_still_counts_both():
    # Friday 12 January is a holiday, so the five-session hold ends Monday 15,
    # the same morning the next basket would be bought.
    days = pd.bdate_range("2024-01-05", "2024-01-26")
    days = days[days != pd.Timestamp("2024-01-12")]
    bars = {"AAA.TO": _frame(days, _flat(days, "AAA.TO", 100, 101))}
    preds = _preds([("2024-01-05", "AAA.TO", 0.9), ("2024-01-11", "AAA.TO", 0.8)])
    out = replay.replay(preds, bars, _market(days), top_n=1, cost=0.0)
    assert out["stats"]["accepted"] == 1
    assert out["stats"]["rejected"] == 1
    assert "cannot fund" in out["signals"].loc[out["signals"]["status"] == "rejected", "reason"].iloc[0]
    assert (out["ledger"]["status"] == "filled").sum() == 1
    old, _, table = backtest.run(preds, top_n=1, min_prob=None, cost=0.0, weekly=True)
    assert old["periods"] == 2
    assert len(table) == 2


def test_missing_open_stays_in_cash_and_is_not_replaced():
    days = DAYS
    aaa = _flat(days, "AAA", 100, 100, skip=["2024-01-08"])
    bbb = _flat(days, "BBB", 100, 100)
    ccc = _flat(days, "CCC", 50, 80)  # would have been the profitable substitute
    bars = {"AAA.TO": _frame(days, aaa), "BBB.TO": _frame(days, bbb), "CCC.TO": _frame(days, ccc)}
    preds = _preds([
        ("2024-01-05", "AAA.TO", 0.9),
        ("2024-01-05", "BBB.TO", 0.8),
        ("2024-01-05", "CCC.TO", 0.1),
    ])
    out = replay.replay(preds, bars, _market(days), top_n=2, cost=0.0)
    led = out["ledger"].set_index("ticker")
    assert led.loc["AAA.TO", "note"] == "missing entry open"
    assert led.loc["BBB.TO", "status"] == "filled"
    assert "CCC.TO" not in led.index
    # One of two slots filled, price unchanged: about half the capital sits in cash.
    assert out["daily"]["cash"].iloc[0] == pytest.approx(50_000)


def test_a_missing_exit_close_delays_the_sale_and_cannot_fund_the_same_morning():
    days = pd.bdate_range("2024-01-05", "2024-01-31")
    # No close on the planned exit (12 Jan). The next close is 15 Jan, which is
    # also the next basket's entry open.
    px = _flat(days, "AAA", 100, 100, skip=["2024-01-12"])
    bars = {"AAA.TO": _frame(days, px)}
    preds = _preds([("2024-01-05", "AAA.TO", 0.9), ("2024-01-12", "AAA.TO", 0.8)])
    out = replay.replay(preds, bars, _market(days), top_n=1, cost=0.0)
    first = out["ledger"].iloc[0]
    assert first["status"] == "filled"
    assert first["exit"] == pd.Timestamp("2024-01-15")
    assert "delayed" in first["note"]
    second = out["ledger"].iloc[1]
    assert second["status"] == "unfilled"
    assert "no free cash" in second["note"]
    assert out["daily"]["cash"].min() >= -1e-6
    assert out["daily"]["exposure"].max() <= 1 + 1e-9


def test_higher_cost_lowers_terminal_equity_and_cash_never_goes_negative():
    bars = {"AAA.TO": _frame(DAYS, {d: (100.0, 101.0) for d in DAYS})}
    preds = _preds([("2024-01-05", "AAA.TO", 0.4)])
    cheap = replay.replay(preds, bars, _market(DAYS), top_n=1, cost=0.001)
    dear = replay.replay(preds, bars, _market(DAYS), top_n=1, cost=0.003)
    assert dear["stats"]["ending_equity"] < cheap["stats"]["ending_equity"]
    assert cheap["stats"]["min_cash"] >= -1e-6
    assert cheap["stats"]["max_exposure"] <= 1 + 1e-9
    filled = cheap["ledger"].iloc[0]
    pnl = filled["shares"] * (filled["exit_px"] - filled["entry_px"]) - filled["cost_paid"]
    assert cheap["stats"]["ending_equity"] == pytest.approx(100_000 + pnl)


def test_equal_scores_break_toward_the_earlier_ticker():
    bars = {t: _frame(DAYS, _flat(DAYS, t)) for t in ("MMM.TO", "AAA.TO")}
    preds = _preds([("2024-01-05", "MMM.TO", 0.5), ("2024-01-05", "AAA.TO", 0.5)])
    out = replay.replay(preds, bars, _market(DAYS), top_n=1, cost=0.0)
    assert list(out["ledger"]["ticker"]) == ["AAA.TO"]


def test_universe_book_uses_the_same_week_and_every_eligible_name():
    bars = {t: _frame(DAYS, _flat(DAYS, t, 100, 100)) for t in ("AAA.TO", "BBB.TO", "CCC.TO")}
    preds = _preds([("2024-01-05", t, s) for t, s in (("AAA.TO", 0.9), ("BBB.TO", 0.2), ("CCC.TO", 0.1))])
    out = replay.replay(preds, bars, _market(DAYS), top_n=1, cost=0.0)
    assert out["stats"]["filled"] == 1
    assert out["universe_stats"]["filled"] == 3
    assert out["universe_stats"]["total_return"] == pytest.approx(0.0, abs=1e-9)


def test_holdout_scores_and_exits_are_refused():
    preds = _preds([("2025-12-01", "AAA.TO", 0.9)])
    days = pd.bdate_range("2025-11-28", periods=8)
    bars = {"AAA.TO": _frame(days, _flat(days, "AAA"))}
    with pytest.raises(replay.ReplayError, match="holdout"):
        replay.replay(preds, bars, _market(days), holdout_start=pd.Timestamp("2025-12-01"))


def test_training_rows_finish_before_the_test_block_and_the_replay_stays_before_the_holdout():
    bars, market = synthetic.make_bars(n_tickers=4, n_days=180, signal=0.0, seed=1)
    holdout = bars["SYN00.TO"].index[-20]
    ds = features.build_dataset(bars, market, cost=0.001, hold_days=5)
    dev = model.dev_only(ds, holdout, 5)
    folded = audit.fold_audit(dev, bars, market.index, 5, min_train_days=60, step_days=21, holdout_start=holdout)
    assert folded["embargo_violations"] == 0
    assert folded["labelled_rows_exiting_in_holdout"] == 0
    preds = model.walk_forward(dev, min_train_days=60, step_days=21, hold_days=5, model_name="reversal")
    out = replay.replay(preds, bars, market, hold_days=5, top_n=2, cost=0.001, holdout_start=holdout)
    if len(out["ledger"]):
        assert out["ledger"]["exit"].max() < holdout
    leaked = preds.copy()
    leaked.loc[(holdout, "SYN00.TO"), "prob"] = 0.99
    with pytest.raises(replay.ReplayError, match="holdout"):
        replay.replay(leaked, bars, market, holdout_start=holdout)


def test_the_first_loss_is_a_drawdown_from_the_starting_cash():
    prices = {d: (100.0, 100.0) for d in DAYS}
    prices[pd.Timestamp("2024-01-08")] = (100.0, 100.0)
    bars = {"AAA.TO": _frame(DAYS, prices)}
    out = replay.replay(_preds([("2024-01-05", "AAA.TO", 0.9)]), bars, _market(DAYS), top_n=1, cost=0.001)
    # The open equals the close, so the only loss is the round-trip cost.
    # That loss is measured from the starting capital, not from a peak that
    # begins after the cost has already been paid.
    assert out["stats"]["max_drawdown"] < -0.0005


def test_a_missing_exit_is_unresolved_and_a_delay_may_not_enter_the_holdout():
    days = pd.bdate_range("2024-01-05", "2024-01-31")
    holdout = pd.Timestamp("2024-01-12")
    px = _flat(days, "AAA", 100, 100, skip=["2024-01-12"])
    bars = {"AAA.TO": _frame(days, px)}
    # Planned exit is 12 Jan, which is before the holdout, but the close is
    # missing and the next close is the holdout day.
    preds = _preds([("2024-01-05", "AAA.TO", 0.9)])
    # The signal's planned exit is 12 Jan. holdout is 12 Jan, so plan() rejects
    # the trade before the delay logic. Use a holdout just after the planned
    # exit and delete the close on the planned exit and every later day
    # before the holdout... planned exit 12 Jan, holdout 15 Jan, no close on
    # 12 Jan, next close 15 Jan which is the holdout.
    holdout = pd.Timestamp("2024-01-15")
    out = replay.replay(preds, bars, _market(days), top_n=1, cost=0.0, holdout_start=holdout)
    row = out["ledger"].iloc[0]
    assert row["status"] == "unresolved_exit"
    assert row["status"] != "unfilled"
    assert "holdout" in row["note"]


def test_save_refuses_to_overwrite_the_historical_reports(tmp_path):
    preds = _preds([("2024-01-05", "AAA.TO", 0.2)])
    bars = {"AAA.TO": _frame(DAYS, _flat(DAYS, "AAA", 100, 100))}
    out = replay.replay(preds, bars, _market(DAYS), top_n=1, cost=0.0)
    replay.save_run(out, tmp_path / "replay" / "demo")
    assert (tmp_path / "replay" / "demo" / "summary.json").exists()
    assert (tmp_path / "replay" / "demo" / "ledger.csv").exists()
    with pytest.raises(replay.ReplayError):
        replay.save_run(out, tmp_path / "leaderboard.json")
