"""Coverage, freeze, audit and reproducibility checks, on synthetic prices.

Each check is tested twice: it passes on clean data, and it FAILS when we plant
the exact problem it exists to catch (a truncated history, an edited frozen
file, a missing row, a training set that is too close to the test block...).
A check that cannot fail proves nothing.
"""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from stocktracker import adaptive, audit, cli, coverage, data, evaluate, features, freeze, model, recommend, repro, synthetic
from stocktracker import config as cfg
from stocktracker.config import ROOT

TODAY = pd.Timestamp("2024-06-17")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A tiny research cache on disk: 5 stocks + XIU, patched in as the real one."""
    bars, market = synthetic.make_bars(n_tickers=5, n_days=900, signal=0.3, seed=3)
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setattr(data, "DATA_DIR", d)
    uni = tmp_path / "universe.txt"
    uni.write_text("\n".join(bars) + "\n")
    monkeypatch.setattr(data, "UNIVERSE_FILE", uni)
    monkeypatch.setattr(freeze, "PRICES_DIR", tmp_path / "research" / "prices")
    monkeypatch.setattr(freeze, "MANIFEST", tmp_path / "research" / "MANIFEST.json")
    monkeypatch.setattr(freeze, "REQUESTS", tmp_path / "requests.json")
    monkeypatch.setattr(evaluate, "REPORTS", tmp_path / "reports")
    for t, df in bars.items():
        df.to_csv(data._cache_path(t))
    market.to_csv(data._cache_path(data.MARKET_TICKER))
    s = cfg.load()
    s.update(trackers={}, holdout_start=pd.Timestamp("2024-03-01"), min_train_days=250)
    return {"bars": bars, "market": market, "settings": s, "dir": d, "root": tmp_path}


def cov(world, **kw):
    return coverage.run(world["settings"], today=TODAY, picks=kw.pop("picks", []), cfg=coverage.load_config(None) | kw.pop("cfg", {}))


# ---- coverage ------------------------------------------------------------------------------

def test_coverage_passes_on_complete_history(world):
    r = cov(world)
    assert r["ok"], r["failures"]
    assert r["summary"]["rows_histogram"] == {"900": 6}


def test_coverage_catches_a_truncated_history(world):
    """The 2026-12-12 bug: a stock whose 8-year file was replaced by 1 year."""
    t = next(iter(world["bars"]))
    world["bars"][t].iloc[-243:].to_csv(data._cache_path(t))
    r = cov(world)
    assert not r["ok"]
    assert any(t in f and "truncated" in f for f in r["failures"])
    assert r["summary"]["rows_histogram"] == {"243": 1, "900": 5}


def test_coverage_allows_a_real_late_listing(world):
    t = next(iter(world["bars"]))
    late = world["bars"][t].iloc[400:]
    late.to_csv(data._cache_path(t))
    assert not cov(world)["ok"]
    assert cov(world, cfg={"late_listings": {t: str(late.index[0].date())}})["ok"]


def test_coverage_catches_holes_bad_prices_and_stale_data(world):
    t0, t1, t2 = list(world["bars"])[:3]
    world["bars"][t0].drop(world["bars"][t0].index[300:306]).to_csv(data._cache_path(t0))       # 6 days in a row
    bad = world["bars"][t1].copy()
    bad.iloc[200, bad.columns.get_loc("Close")] = -1.0
    bad.to_csv(data._cache_path(t1))
    split = world["bars"][t2].copy()
    split.iloc[500:, :4] *= 0.3                                                                   # a 70% one-day drop
    split.to_csv(data._cache_path(t2))
    r = cov(world)
    text = " | ".join(r["failures"])
    assert "market days missing in a row" in text and t0 in text
    assert "zero or negative" in text and t1 in text
    assert "unadjusted split" in text and t2 in text
    stale = coverage.run(world["settings"], today=pd.Timestamp("2024-09-01"), picks=[])
    assert any("days old" in f for f in stale["failures"])


def test_coverage_cross_checks_the_market_call_cache(world):
    t = next(iter(world["bars"]))
    mc = data.market_call_path(t)
    mc.parent.mkdir(parents=True)
    short = world["bars"][t].iloc[-240:].copy()
    short.to_csv(mc)
    r = cov(world, picks=[t])
    assert r["ok"] and r["cross_cache"][t]["max_rel_diff"] == 0 and r["cross_cache"][t]["overlap_days"] == 240
    short["Close"] *= 1.01
    short.to_csv(mc)
    r = cov(world, picks=[t])
    assert r["ok"]                                     # a market-call mismatch warns, never stops research
    assert any("differ by up to" in w for w in r["warnings"])


# ---- freeze --------------------------------------------------------------------------------

def test_freeze_cuts_at_the_holdout_and_verifies(world):
    m = freeze.freeze(world["settings"], today=TODAY)
    assert len(m["files"]) == 6 and m["last_date_included"] < "2024-03-01"
    assert freeze.verify(world["settings"])["manifest_sha256"] == m["manifest_sha256"]
    bars, market, _ = freeze.load(world["settings"])
    assert market.index.max() < pd.Timestamp("2024-03-01")
    live = world["bars"][next(iter(bars))]
    pd.testing.assert_frame_equal(bars[next(iter(bars))], live[live.index < "2024-03-01"], check_freq=False)


def test_freeze_detects_any_tampering(world):
    freeze.freeze(world["settings"], today=TODAY)
    t = next(iter(world["bars"]))
    p = freeze.PRICES_DIR / data._cache_path(t).name
    original = p.read_text()

    p.write_text(original.replace("\n", "\n", 1)[:-1] + "0\n")                        # change one digit
    with pytest.raises(freeze.FreezeError, match="checksum differs"):
        freeze.verify(world["settings"])
    p.write_text(original)
    freeze.verify(world["settings"])

    (freeze.PRICES_DIR / "EXTRA_TO.csv").write_text(original)
    with pytest.raises(freeze.FreezeError, match="not in the manifest"):
        freeze.verify(world["settings"])
    (freeze.PRICES_DIR / "EXTRA_TO.csv").unlink()

    p.unlink()
    with pytest.raises(freeze.FreezeError, match="missing"):
        freeze.verify(world["settings"])
    p.write_text(original)

    m = json.loads(freeze.MANIFEST.read_text())
    m["files"][data._cache_path(t).name]["sha256"] = "0" * 64
    freeze.MANIFEST.write_text(json.dumps(m))
    with pytest.raises(freeze.FreezeError, match="edited"):
        freeze.verify(world["settings"])


def test_without_the_price_files_research_stops_and_says_why(world):
    freeze.freeze(world["settings"], today=TODAY)
    for p in freeze.PRICES_DIR.glob("*.csv"):
        p.unlink()
    assert freeze.exists()  # the manifest alone must not count as having the prices
    with pytest.raises(freeze.FreezeError, match="not in research/prices"):
        freeze.verify(world["settings"])
    with pytest.raises(SystemExit, match="not in research/prices"):  # and never fall back to live prices
        cli.Project(world["settings"], research=True)
    with pytest.raises(recommend.RecommendError, match="not in research/prices"):  # run() records this one
        recommend.fit_frozen()
    with pytest.raises(adaptive.AdaptiveError, match="not in research/prices"):
        adaptive.fit_shadow()


def test_the_prices_stay_out_of_this_repo():
    tracked = subprocess.run(["git", "ls-files", "research"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert not [f for f in tracked if f.startswith("research/prices")]
    assert "research/prices/" in (ROOT / ".gitignore").read_text().splitlines()
    text = (ROOT / ".github" / "workflows" / "update.yml").read_text()
    assert "python -m stocktracker freeze --if-requested" not in text  # it would write prices and then lose them
    for command in ("compare", "echo", "audit", "repro"):
        step = text[:text.index(f"python -m stocktracker {command}")].rsplit("- name:", 1)[1]
        assert "steps.prices.outcome == 'success'" in step, command


def test_freeze_refuses_bad_coverage_a_second_freeze_and_a_moved_holdout(world):
    t = next(iter(world["bars"]))
    world["bars"][t].iloc[-100:].to_csv(data._cache_path(t))
    with pytest.raises(freeze.FreezeError, match="coverage failed"):
        freeze.freeze(world["settings"], today=TODAY)
    assert not freeze.exists()
    world["bars"][t].to_csv(data._cache_path(t))
    freeze.freeze(world["settings"], today=TODAY)
    with pytest.raises(freeze.FreezeError, match="already frozen"):
        freeze.freeze(world["settings"], today=TODAY)
    moved = dict(world["settings"], holdout_start=pd.Timestamp("2024-02-01"))
    with pytest.raises(freeze.FreezeError, match="holdout_start"):
        freeze.verify(moved)


def test_frozen_data_gives_the_same_dataset_as_the_live_dev_cut(world):
    """Freezing must not change a single number the research sees."""
    s = world["settings"]
    freeze.freeze(s, today=TODAY)
    bars, market, _ = freeze.load(s)
    for hold in (1, 5):
        frozen = features.build_dataset(bars, market, cost=s["cost"], hold_days=hold)
        live = model.dev_only(features.build_dataset(world["bars"], world["market"], cost=s["cost"], hold_days=hold),
                              s["holdout_start"], hold)
        assert frozen.index.max()[0] < s["holdout_start"]
        pd.testing.assert_frame_equal(frozen, live, check_exact=False, atol=1e-12)


def test_research_projects_read_frozen_prices_and_refuse_a_tampered_set(world):
    s = world["settings"]
    assert cli.Project(s, research=True).source == "live"          # nothing frozen yet
    freeze.freeze(s, today=TODAY)
    p = cli.Project(s, research=True)
    assert p.source == "frozen" and p.data_info()["manifest_sha256"] == freeze.verify(s)["manifest_sha256"]
    assert cli.Project(s).source == "live"                          # paper trading keeps fresh prices
    f = next(freeze.PRICES_DIR.glob("SYN00*"))
    f.write_text(f.read_text() + "\n")
    with pytest.raises(SystemExit, match="do not verify"):
        cli.Project(s, research=True)


def test_one_time_requests_run_once(world):
    freeze.REQUESTS.write_text(json.dumps({"freeze": "requested", "repro": "not_requested"}))
    assert freeze.request_state("freeze") == "requested" and freeze.request_state("repro") == "not_requested"
    freeze.mark_done("freeze", "abc")
    assert freeze.request_state("freeze").startswith("done ") and freeze.request_state("repro") == "not_requested"


# ---- audit ---------------------------------------------------------------------------------

@pytest.fixture
def proj(world):
    s = world["settings"]
    return cli.Project(s, world["bars"], world["market"])


def test_audit_is_clean_on_clean_data_and_embargo_is_tight(proj, world):
    s = world["settings"]
    r = audit.run(proj, s, step_days=63, with_paper=False)
    assert r["ok"], r["problems"]
    f5, f1 = r["folds"]["5"], r["folds"]["1"]
    assert f5["embargo_violations"] == 0 and f5["tightest_slack_trading_days"] == 0
    assert f5["rows_that_would_leak_without_embargo_total"] > 0     # the embargo is doing real work at 5 days
    assert f1["rows_that_would_leak_without_embargo_total"] == 0    # and is not needed at 1 day
    assert f5["labelled_rows_exiting_in_holdout"] == 0
    assert r["labels"]["5"]["mismatched"] == 0 and f5["test_blocks_disjoint"]


def test_audit_catches_a_missing_row_that_moves_an_entry_or_exit(proj, world):
    t = next(iter(world["bars"]))
    broken = dict(world["bars"])
    broken[t] = world["bars"][t].drop(world["bars"][t].index[300])
    lab = audit.label_timing(broken, world["market"].index, 5, world["settings"]["holdout_start"])
    assert lab["mismatched"] >= 5 and list(lab["by_ticker"]) == [t]      # every label whose window spans the hole


def test_audit_fails_when_the_embargo_is_removed(proj, world, monkeypatch):
    real = model.fold_plan

    def no_embargo(dates, first, step, hold):
        return real(dates, first, step, 1)                              # train right up to the block
    monkeypatch.setattr(model, "fold_plan", no_embargo)
    r = audit.run(proj, world["settings"], step_days=63, with_paper=False)
    assert not r["ok"] and r["folds"]["5"]["embargo_violations"] > 0
    assert any("still open" in p for p in r["problems"])


def test_weekly_overlap_appears_in_weeks_with_a_market_holiday():
    cal = pd.bdate_range("2025-01-06", "2025-03-28")
    test = cal[cal >= "2025-01-10"]
    clean = audit.weekly_overlaps(cal, test, 5)
    assert clean["overlapping_pairs"] == 0 and clean["signal_dates_are_last_trading_day_of_week"]
    holiday = cal.drop(pd.Timestamp("2025-02-17"))                       # a Monday market holiday
    w = audit.weekly_overlaps(holiday, holiday[holiday >= "2025-01-10"], 5)
    assert w["overlapping_pairs"] == 1
    o = w["overlaps"][0]
    assert o["signal_dates"] == ["2025-02-14", "2025-02-21"] and o["first_exit"] == o["second_entry"] == "2025-02-24"
    assert w["share_of_weeks_overlapping"] > 0
    # a Friday holiday overlaps too: Monday's 5-day trade runs four sessions plus the next Monday,
    # and the next batch (signalled Thursday) is bought that same Monday
    fri = cal.drop(pd.Timestamp("2025-02-14"))
    f = audit.weekly_overlaps(fri, fri[fri >= "2025-01-10"], 5)
    assert f["overlapping_pairs"] == 1 and f["overlaps"][0]["signal_dates"] == ["2025-02-07", "2025-02-13"]
    assert f["overlaps"][0]["first_exit"] == f["overlaps"][0]["second_entry"] == "2025-02-17"
    assert audit.weekly_overlaps(holiday, holiday[holiday >= "2025-01-10"], 1)["overlapping_pairs"] == 0
    # the last test week may stop on a Thursday where the dev data ends: noted, not an error
    cut = audit.weekly_overlaps(cal, cal[(cal >= "2025-01-10") & (cal <= "2025-03-20")], 1)
    assert cut["final_week_cut_short_by_holdout"] == ["2025-03-20"] and cut["signal_dates_are_last_trading_day_of_week"]
    # a mid-sample signal on a non-final day of its week is still caught
    odd = pd.DatetimeIndex([d for d in cal if d != pd.Timestamp("2025-02-14")])      # test dates miss a Friday...
    assert not audit.weekly_overlaps(cal, odd[odd >= "2025-01-10"], 1)["signal_dates_are_last_trading_day_of_week"]


def _git(cwd, *args, when=None):
    env = {"GIT_COMMITTER_DATE": when, "GIT_AUTHOR_DATE": when, "PATH": "/usr/bin:/bin:/usr/local/bin",
           "HOME": str(cwd)} if when else None
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True, env=env)


def test_paper_audit_checks_commit_times_against_the_open_and_the_close(tmp_path):
    cal = pd.bdate_range("2026-01-05", periods=30)
    (tmp_path / "paper").mkdir()
    cols = "signal_date,model,ticker,prob,hold_days,entry_date,entry_open,exit_date,exit_close,ret_pct\n"
    _git(tmp_path, "init", "-q")
    # Friday 2026-01-09 signal: on time (Friday 17:00 ET), late (Monday 10:00 ET), and too early (Friday 12:00 ET)
    rows = ["2026-01-09,gbm,AAA.TO,0.6,5,2026-01-12,10,2026-01-16,11,1\n"]
    (tmp_path / "paper" / "weekly-swing.csv").write_text(cols + "".join(rows))
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "a", when="2026-01-09T22:30:00+00:00")                   # 17:30 Toronto
    rows += ["2026-01-09,rf,BBB.TO,0.6,5,2026-01-12,10,2026-01-16,11,1\n"]
    (tmp_path / "paper" / "weekly-swing.csv").write_text(cols + "".join(rows))
    _git(tmp_path, "commit", "-q", "-am", "b", when="2026-01-12T15:00:00+00:00")                  # 10:00 Toronto Monday
    rows += ["2026-01-09,logreg,CCC.TO,0.6,5,2026-01-12,10,2026-01-16,11,1\n"]
    (tmp_path / "paper" / "weekly-swing.csv").write_text(cols + "".join(rows))
    _git(tmp_path, "commit", "-q", "-am", "c", when="2026-01-09T17:00:00+00:00")                  # 12:00 Toronto Friday
    r = audit.paper_audit(cal, tmp_path / "paper", cwd=tmp_path)["styles"]["weekly-swing"]
    assert r["commit_timing"] == "checked" and r["entry_exit_checked"] == 3
    assert [x[1] for x in r["committed_after_entry_open"]] == ["rf"]
    assert [x[1] for x in r["committed_before_signal_close"]] == ["logreg"]
    assert not r["ok"]


def test_paper_audit_flags_wrong_entry_dates_and_double_held_stocks(tmp_path):
    cal = pd.bdate_range("2026-01-05", periods=30).drop(pd.Timestamp("2026-01-19"))              # Monday holiday
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "weekly-swing.csv").write_text(
        "signal_date,model,ticker,prob,hold_days,entry_date,entry_open,exit_date,exit_close,ret_pct\n"
        "2026-01-16,gbm,AAA.TO,0.6,5,2026-01-19,10,2026-01-23,11,1\n"        # entry on the holiday: wrong
        "2026-01-16,rf,AAA.TO,0.6,5,2026-01-20,10,2026-01-26,11,1\n"         # right: Tue..Mon
        "2026-01-23,rf,AAA.TO,0.6,5,2026-01-26,10,2026-01-30,11,1\n")        # buys it again while still held
    r = audit.paper_audit(cal, tmp_path / "paper", cwd=tmp_path)["styles"]["weekly-swing"]
    assert r["commit_timing"].startswith("skipped")                            # no git history here
    assert len(r["entry_mismatch"]) == 1 and r["entry_mismatch"][0][1] == "gbm"
    assert r["same_stock_overlaps"] == [["rf", "AAA.TO", "2026-01-16", "2026-01-23"]]


# ---- reproducibility -------------------------------------------------------------------------

def test_perturbations_are_small_reproducible_and_keep_prices_valid(world):
    bars, market = world["bars"], world["market"]
    a, am = repro.perturb(bars, market, "noise", 1e-4, 0)
    b, _ = repro.perturb(bars, market, "noise", 1e-4, 0)
    c, _ = repro.perturb(bars, market, "noise", 1e-4, 1)
    t = next(iter(bars))
    pd.testing.assert_frame_equal(a[t], b[t])                                  # same recipe, same numbers
    assert not a[t]["Close"].equals(c[t]["Close"])                              # another replicate differs
    rel = (a[t]["Close"] / bars[t]["Close"] - 1).abs()
    assert 0 < rel.max() < 1e-3 and 5e-5 < rel.mean() < 2e-4
    assert (a[t]["High"] >= a[t]["Low"]).all() and a[t]["Volume"].equals(bars[t]["Volume"])
    assert ((a[t]["Close"] / a[t]["Open"]) / (bars[t]["Close"] / bars[t]["Open"])).sub(1).abs().max() < 1e-12
    s, _ = repro.perturb(bars, market, "step", 1e-3, 0)
    ratio = (s[t]["Close"] / bars[t]["Close"]).round(12)
    assert 2 <= ratio.nunique() <= 5 and ratio.iloc[-1] == 1.0                  # a few steps; the newest prices are untouched
    with pytest.raises(ValueError):
        repro.perturb(bars, market, "other", 1e-4, 0)


def test_measure_reports_identical_runs_as_identical():
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=60), list("ABCDEFGH")],
                                     names=["Date", "ticker"])
    p = pd.DataFrame({"prob": rng.uniform(0.3, 0.7, len(idx)), "trade_ret": rng.normal(0, 0.03, len(idx))}, index=idx)
    p["target_up"] = (p["trade_ret"] > 0.001).astype(float)
    style = cfg.load()["styles"]["weekly-swing"]
    s = cfg.load()
    rec, picks = repro.measure(p, None, None, style, s)
    rec2, _ = repro.measure(p.copy(), p, picks, style, s)
    assert rec2["max_abs_prob_diff"] == 0 and rec2["pick_jaccard_min"] == 1.0 and rec2["rank_corr"] == 1.0
    q = p.copy()
    q["prob"] = rng.uniform(0.3, 0.7, len(idx))
    rec3, _ = repro.measure(q, p, picks, style, s)
    assert rec3["pick_jaccard_mean"] < 0.6 and abs(rec3["rank_corr"]) < 0.3


def test_repro_runs_end_to_end_and_flags_a_nondeterministic_model(world, monkeypatch):
    s = world["settings"]
    proj = cli.Project(s, world["bars"], world["market"])
    rcfg = {"style": "weekly-swing", "models": ["logreg", "gbm"], "seeds": [0, 1], "repeat_runs": 2,
            "noise_levels": [1e-6], "noise_replicates": 1, "step_levels": [1e-4], "step_replicates": 1,
            "equal_tolerance": 1e-9}
    saved = []
    r = repro.run(proj, s, rcfg, save=lambda res: saved.append(res["generated_utc"]), log=lambda *_: None)
    assert saved and not r["incomplete"]
    ident = r["experiments"]["identical"]["same data, same seed"]
    assert ident["logreg"]["summary"]["deterministic"] and ident["gbm"]["summary"]["deterministic"]
    assert set(r["experiments"]["seeds"]["different seeds"]) == {"gbm"}          # logreg has no seed
    assert set(r["experiments"]["noise"]["1e-06"]) == {"logreg", "gbm"} and "1e-04" in r["experiments"]["step"]
    assert r["noise_floor"]["gbm"]["largest_move_overall_pp"] is not None
    json.dumps(r)                                                               # must be saveable

    # a model whose answers change from run to run must be reported as not deterministic
    real, calls = model.walk_forward, {"n": 0}

    def jittery(*a, **k):
        p = real(*a, **k)
        calls["n"] += 1
        if calls["n"] > 1:
            p["prob"] = (p["prob"] + 1e-3 * np.random.default_rng(calls["n"]).standard_normal(len(p))).clip(0, 1)
        return p
    monkeypatch.setattr(model, "walk_forward", jittery)
    rcfg.update(models=["logreg"], seeds=[0], noise_levels=[], step_levels=[])
    r2 = repro.run(proj, s, rcfg, log=lambda *_: None)
    assert not r2["experiments"]["identical"]["same data, same seed"]["logreg"]["summary"]["deterministic"]


def test_repro_stops_starting_new_runs_when_time_is_up(world):
    s = world["settings"]
    proj = cli.Project(s, world["bars"], world["market"])
    rcfg = repro.load_config() | {"models": ["logreg"], "seeds": [0], "noise_levels": [1e-6], "step_levels": []}
    r = repro.run(proj, s, rcfg, minutes=1e-9, log=lambda *_: None)
    assert r["incomplete"] and not r["experiments"]["noise"]
