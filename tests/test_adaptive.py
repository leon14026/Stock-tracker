"""Adaptive 2Y: window boundaries, embargo, isolation, restart, and leakage."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from stocktracker import adaptive, features, recommend, study, synthetic
from stocktracker.config import ROOT
from stocktracker.features import TARGET, TARGET_RET

TORONTO = ZoneInfo("America/Toronto")


def _labelled(periods, tickers=("AAA.TO",)):
    dates = pd.bdate_range("2018-01-01", periods=periods)
    index = pd.MultiIndex.from_product([dates, list(tickers)], names=["Date", "ticker"])
    frame = pd.DataFrame({TARGET: 1, TARGET_RET: 0.01, "ret_1d": 0.0}, index=index)
    for name in features.FEATURES:
        frame[name] = 0.0
    return frame, dates


def test_the_window_is_504_sessions_and_the_embargo_matches_the_existing_rule():
    frame, dates = _labelled(700)
    folds = adaptive.rolling_fold_plan(dates, adaptive.WINDOW, adaptive.STEP, hold_days=5)
    first = folds[0]
    train = adaptive.training_slice(frame, first)
    got = pd.DatetimeIndex(train.index.get_level_values("Date").unique())
    assert len(got) == 504
    assert got.min() == first["train_start"]
    assert got.max() == first["last_train"]
    assert got.max() < first["train_before"]
    assert first["label_exit"] == first["block_start"]
    assert first["block_start"] == dates[504 + 4]
    assert dates.get_loc(first["train_before"]) - dates.get_loc(first["train_start"]) == 504
    test = adaptive.test_slice(frame, first)
    assert train.index.intersection(test.index).empty
    assert folds[1]["block_start"] == dates[504 + 4 + 63]


def test_a_short_tail_stays_inside_its_own_block():
    _frame, dates = _labelled(30)
    folds = adaptive.rolling_fold_plan(dates, window=10, step=8, hold_days=5)
    assert folds[-1]["block_end"] == dates[-1]
    assert folds[-1]["block_start"] > folds[-2]["block_end"]


def test_holdout_rows_cannot_enter_the_frozen_window():
    frame, dates = _labelled(40)
    holdout = dates[30]
    window = adaptive.frozen_window(frame[frame.index.get_level_values("Date") < holdout], 10, holdout)
    assert window.index.get_level_values("Date").max() < holdout
    assert len(pd.DatetimeIndex(window.index.get_level_values("Date").unique())) == 10
    leaked = frame.copy()
    with pytest.raises(adaptive.AdaptiveError, match="locked holdout"):
        adaptive.frozen_window(leaked, 10, holdout)


def test_the_gap_is_not_described_as_contiguous_and_launch_labels_are_refused_early():
    gap = adaptive.describe_gap("2025-11-21", "2025-12-01")
    assert gap["contiguous"] is False
    assert gap["locked_period_used"] is False
    assert gap["retraining"] == "not implemented"
    with pytest.raises(adaptive.AdaptiveError, match="locked holdout"):
        adaptive.assert_prospective_label("2025-12-05", "2025-12-01")
    with pytest.raises(adaptive.AdaptiveError, match="2026-12-18"):
        adaptive.assert_prospective_label("2025-11-01", "2025-12-01")


def test_a_finished_fold_is_not_fit_again(tmp_path):
    frame, dates = _labelled(40)
    folds = adaptive.rolling_fold_plan(dates, window=10, step=8, hold_days=5)
    calls = []

    def fitter(labelled, fold, model_name, seed, hold_days):
        calls.append(str(pd.Timestamp(fold["block_start"]).date()))
        pred = adaptive.test_slice(labelled, fold)[[TARGET, TARGET_RET]].copy()
        pred["prob"] = 0.2
        return pred

    first, info = adaptive.walk_rolling(frame, "gbm_r", folds, tmp_path, fitter=fitter, hold_days=5)
    assert info["fitted"] == len(folds) and info["reused"] == 0
    assert not first.index.has_duplicates
    second, again = adaptive.walk_rolling(frame, "gbm_r", folds, tmp_path, fitter=fitter, hold_days=5)
    assert again["fitted"] == 0 and again["reused"] == len(folds)
    assert len(calls) == len(folds)
    pd.testing.assert_frame_equal(first, second)
    meta = next(tmp_path.glob("*.meta.json"))
    stored = json.loads(meta.read_text())
    stored["window"] = 100
    meta.write_text(json.dumps(stored))
    _third, repaired = adaptive.walk_rolling(frame, "gbm_r", folds, tmp_path, fitter=fitter, hold_days=5)
    assert repaired["fitted"] == 1
    assert len(calls) == len(folds) + 1


def test_predictions_cannot_include_a_training_session(tmp_path):
    frame, dates = _labelled(40)
    folds = adaptive.rolling_fold_plan(dates, window=10, step=8, hold_days=5)

    def leaky(labelled, fold, model_name, seed, hold_days):
        pred = adaptive.training_slice(labelled, fold)[[TARGET, TARGET_RET]].copy()
        pred["prob"] = 0.2
        return pred

    with pytest.raises(adaptive.AdaptiveError, match="test block"):
        adaptive.walk_rolling(frame, "gbm_r", folds[:1], tmp_path, fitter=leaky, hold_days=5)


def test_adaptive_does_not_write_the_consensus_book(tmp_path):
    sentinel = ROOT / "recommendations" / "status.json"
    before = sentinel.read_bytes()
    with pytest.raises(adaptive.AdaptiveError, match="consensus"):
        adaptive.run_shadow(now=datetime(2026, 12, 14, 15, tzinfo=TORONTO), directory=recommend.REAL_DIR)
    assert sentinel.read_bytes() == before
    out = tmp_path / "adaptive"
    result = adaptive.run_shadow(now=datetime(2026, 12, 14, 15, tzinfo=TORONTO), directory=out)
    assert result["status"] == "waiting"
    assert result["signal"] == "2026-12-18"
    assert json.loads((out / "recommendation_history.json").read_text()) == []
    assert json.loads((out / "status.json").read_text())["model_version"] == adaptive.VERSION
    assert json.loads((out / "model_metadata.json").read_text())["retraining"] == "not implemented"
    assert sentinel.read_bytes() == before
    portfolio = json.loads((out / "portfolio.json").read_text())
    assert "consensus" not in portfolio["accounts"]
    assert portfolio["accounts"]["adaptive"]["capital"] == 100_000


def test_a_card_is_not_backdated_and_a_second_run_does_not_fill_twice(tmp_path):
    sessions = [day for day in pd.bdate_range("2026-01-05", "2026-03-13") if recommend.is_trading_day(day)]
    names = ["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO", "FFF.TO"]
    prices = tmp_path / "prices"
    prices.mkdir()
    for ticker in names + ["XIU.TO"]:
        price = 30.0 if ticker == "XIU.TO" else 100.0
        rows = [{"Date": day, "Open": price, "High": price, "Low": price, "Close": price, "Volume": 1_000_000}
                for day in sessions]
        pd.DataFrame(rows).set_index("Date").to_csv(prices / f"{ticker}.csv")
    bars, market = recommend.load_price_dir(prices)
    order = {ticker: float(6 - place) for place, ticker in enumerate(names)}
    fitted = {name: recommend.ScriptedScores({"2026-03-06": order}) for name in recommend.COMPONENTS}
    out = tmp_path / "book"
    early = adaptive.run_shadow(now=datetime(2026, 3, 6, 15, 0, tzinfo=TORONTO), directory=out,
                                bars=bars, market=market, fitted=fitted)
    assert early["status"] == "waiting"
    assert json.loads((out / "recommendation_history.json").read_text()) == []
    late_clock = datetime(2026, 3, 9, 9, 30, tzinfo=TORONTO)
    assert recommend.next_signal(late_clock) != pd.Timestamp("2026-03-06")
    recorded = adaptive.run_shadow(now=datetime(2026, 3, 6, 16, 5, tzinfo=TORONTO), directory=out,
                                   bars=bars, market=market, fitted=fitted)
    assert recorded["status"] == "published"
    history = json.loads((out / "recommendation_history.json").read_text())
    assert len(history) == 1
    assert history[0]["model_version"] == adaptive.VERSION
    assert history[0]["contiguous_with_live_tape"] is False
    assert history[0]["signal_date"] == "2026-03-06"
    settled = adaptive.run_shadow(now=datetime(2026, 3, 13, 16, 5, tzinfo=TORONTO), directory=out,
                                  bars=bars, market=market, fitted=fitted)
    assert settled["status"] == "published"
    assert len(json.loads((out / "recommendation_history.json").read_text())) == 2
    txs = json.loads((out / "transactions.json").read_text())
    fills = [row for row in txs if row["account"] == "adaptive" and row["kind"] == "filled"]
    assert len(fills) == 1
    again = adaptive.run_shadow(now=datetime(2026, 3, 13, 16, 5, tzinfo=TORONTO), directory=out,
                                bars=bars, market=market, fitted=fitted)
    assert again["status"] == "published"
    assert len(json.loads((out / "recommendation_history.json").read_text())) == 2
    txs = json.loads((out / "transactions.json").read_text())
    assert len([row for row in txs if row["account"] == "adaptive" and row["kind"] == "filled"]) == 1
    book = json.loads((out / "portfolio.json").read_text())
    assert book["model_version"] == adaptive.VERSION
    assert "consensus" not in book["accounts"]


def test_adaptive_and_expanding_share_every_block_and_the_embargo():
    frame, dates = _labelled(700, tickers=("AAA.TO", "BBB.TO"))
    folds = adaptive.rolling_fold_plan(dates, adaptive.WINDOW, adaptive.STEP, hold_days=5)
    saved = __import__("stocktracker.model", fromlist=["fold_plan"]).fold_plan(dates, 500, 63, 5)
    assert folds[0]["block_start"] != saved[0]["block_start"]
    for fold in folds:
        adaptive.assert_shared_block(fold)
        window = adaptive.training_slice(frame, fold)
        history = adaptive.expanding_slice(frame, fold)
        adaptive.assert_window(window, fold)
        adaptive.assert_expanding(history, fold)
        assert len(pd.DatetimeIndex(window.index.get_level_values("Date").unique())) == 504
        assert window.index.get_level_values("Date").max() == history.index.get_level_values("Date").max()
        assert history.index.get_level_values("Date").min() == dates[0]
        assert window.index.intersection(adaptive.test_slice(frame, fold).index).empty
        assert history.index.intersection(adaptive.test_slice(frame, fold).index).empty
    assert len(pd.DatetimeIndex(adaptive.training_slice(frame, folds[0]).index.get_level_values("Date").unique())) == 504


def test_decay_weights_are_one_half_and_a_quarter_at_the_fixed_ages():
    dates = pd.bdate_range("2016-01-04", periods=505)
    index = pd.MultiIndex.from_product([dates, ["AAA.TO", "BBB.TO"]], names=["Date", "ticker"])
    frame = pd.DataFrame({TARGET: 1}, index=index)
    weights = adaptive.sample_weights(frame, dates[-1], half_life=252)
    by_date = pd.Series(weights, index=frame.index).groupby(level="Date").first()
    assert by_date.loc[dates[-1]] == pytest.approx(1.0)
    assert by_date.loc[dates[-1 - 252]] == pytest.approx(0.5)
    assert by_date.loc[dates[-1 - 504]] == pytest.approx(0.25)
    same_day = pd.Series(weights, index=frame.index).xs(dates[10], level="Date")
    assert same_day.nunique() == 1


def test_a_mismatched_checkpoint_is_refit(tmp_path):
    frame, dates = _labelled(40)
    folds = adaptive.rolling_fold_plan(dates, window=10, step=8, hold_days=5)

    def fitter(labelled, fold, model_name, seed, hold_days):
        pred = adaptive.test_slice(labelled, fold)[[TARGET, TARGET_RET]].copy()
        pred["prob"] = 0.3
        return pred

    adaptive.walk_rolling(frame, "gbm_r", folds[:1], tmp_path, fitter=fitter, hold_days=5)
    meta_path = next(tmp_path.glob("*.meta.json"))
    stored = json.loads(meta_path.read_text())
    stored["train_before"] = "1999-01-01"
    meta_path.write_text(json.dumps(stored))
    _out, info = adaptive.walk_rolling(frame, "gbm_r", folds[:1], tmp_path, fitter=fitter, hold_days=5)
    assert info["fitted"] == 1 and info["reused"] == 0


def test_matched_xiu_is_fully_funded_and_keeps_the_strategy_dates():
    dates = pd.bdate_range("2024-01-05", periods=6)
    signal = dates[0]
    entry = dates[1]
    exit_ = dates[5]
    assert entry == pd.Timestamp("2024-01-08")
    assert exit_ == pd.Timestamp("2024-01-12")
    market = pd.DataFrame({"Open": 100.0, "Close": 100.0}, index=dates)
    market.loc[exit_, "Close"] = 110.0
    names = ["AAA.TO", "BBB.TO", "CCC.TO", "DDD.TO", "EEE.TO"]
    bars = {ticker: market.copy() for ticker in names}
    bars["XIU.TO"] = market.copy()
    index = pd.MultiIndex.from_product([dates, names], names=["Date", "ticker"])
    scores = pd.DataFrame({TARGET: 1.0, TARGET_RET: 0.01, "prob": 0.5}, index=index)
    holdout = dates[-1] + pd.Timedelta(days=30)
    settings = {"holdout_start": holdout, "cost": 0.0,
                "styles": {"weekly-swing": type("S", (), {"hold_days": 5, "top_n": 5})()}}
    free = adaptive.replay_matched_xiu(scores, bars, market, settings, cost=0.0)
    strategy = adaptive._replay(scores, bars, market, settings, 0.0)
    adaptive.assert_same_timing(strategy, free)
    assert free["stats"]["total_return"] == pytest.approx(0.10)
    assert free["stats"]["max_exposure"] == pytest.approx(1.0)
    costly = adaptive.replay_matched_xiu(scores, bars, market, settings, cost=0.001)
    assert costly["stats"]["total_return"] == pytest.approx(1.10 / 1.001 - 1)
    adaptive.assert_same_timing(strategy, costly)
    weeks = study.weeks_from_equity(
        free["daily"], free["stats"]["capital"],
        study.development_weeks(market, dates[0], free["daily"].index.max(), holdout))
    study.assert_reconciles("xiu", free, weeks)


def test_peer_features_and_other_seeds_are_not_the_adaptive_fit():
    estimator = __import__("stocktracker.models", fromlist=["make"]).make("gbm_r", seed=0, hold_days=5)
    assert estimator.seed == 0
    assert estimator.kind == "return"
    assert list(estimator.features) == list(features.FEATURES)
    assert not any(name in features.PEER_FEATURES for name in estimator.features)


def test_the_workflow_cannot_let_adaptive_block_consensus():
    text = (ROOT / ".github" / "workflows" / "update.yml").read_text()
    recommend_at = text.index("python -m stocktracker recommend")
    shadow_at = text.index("python -m stocktracker adaptive-shadow")
    site_at = text.index("python -m stocktracker build-site")
    assert recommend_at < shadow_at < site_at
    step = text[text.index("ECHO Adaptive 2Y shadow"):shadow_at]
    assert "continue-on-error: true" in step
    assert "python -m stocktracker adaptive\n" not in text


def test_shared_dates_are_compared_without_opening_the_holdout():
    bars, market = synthetic.make_bars(n_tickers=4, n_days=90, seed=2)
    dates = pd.DatetimeIndex(market.index)
    tickers = [name for name in bars if name != "XIU.TO"]
    index = pd.MultiIndex.from_product([dates, tickers], names=["Date", "ticker"])
    base = pd.DataFrame({TARGET: 1, TARGET_RET: 0.01, "prob": 0.4}, index=index)
    adaptive_scores = base.copy()
    adaptive_scores["prob"] = [0.9 if ticker == tickers[0] else 0.1 for _, ticker in index]
    expanding = base.copy()
    reversal = base.copy()
    reversal["prob"] = [0.9 if ticker == tickers[-1] else 0.1 for _, ticker in index]
    holdout = dates[-1] + pd.Timedelta(days=30)
    settings = {"holdout_start": holdout, "cost": 0.001,
                "styles": {"weekly-swing": type("S", (), {"hold_days": 5, "top_n": 1})()}}
    report = adaptive.evaluate_frames(adaptive_scores, expanding, reversal, bars, market, settings)
    assert report["promoted"] is False
    assert report["holdout_opened"] is False
    assert report["accounts"]["adaptive"]["total_return"] is not None
    assert "adaptive_minus_expanding" in report["paired"]
    assert report["paired"]["adaptive_minus_expanding"]["block_weeks"] == 4
    extra = pd.DataFrame(
        {TARGET: 1, TARGET_RET: 0.01, "prob": 0.5},
        index=pd.MultiIndex.from_tuples([(holdout, tickers[0])], names=["Date", "ticker"]))
    with pytest.raises(adaptive.AdaptiveError, match="locked holdout"):
        adaptive.evaluate_frames(pd.concat([adaptive_scores, extra]), expanding, reversal, bars, market, settings)
