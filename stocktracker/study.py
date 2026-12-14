"""Does ECHO beat short-term reversal on one funded account?

The rules below are the comparison. They are not chosen from the result.
Development prices only. The locked holdout is not read. Nothing in here
changes which model paper trading runs.

Primary question: on paired weekly net returns of the funded account,
including weeks that were entirely cash, is ECHO-R (gbm_r) ahead of the
reversal rule? One 95% moving-block interval, blocks of 4 weeks. ECHO-Rank
and the plain gradient-boosted classifier are reported beside it. Holding
XIU over the same entry and exit is the economic hurdle, not the thing the
interval is about.

A result is not a promotion. `promoted` is always false.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, echo, features, fingerprint, model, replay, repro
from .config import ROOT
from .features import TARGET, TARGET_RET

MODELS = ("gbm", "gbm_r", "gbm_rank", "reversal")
PRIMARY = ("gbm_r", "reversal")
# GBM keeps five seeds because those fits were already running or saved.
# ECHO-R and ECHO-Rank use seed 0 only. That cut was made on 2026-12-13
# because each extra fit takes about two hours, and no ECHO score had been
# read yet. The price nudges were dropped at the same time.
GBM_SEEDS = (0, 1, 2, 3, 4)
SEEDS = GBM_SEEDS
COSTS = (0.001, 0.002, 0.003)
PRIMARY_COST = 0.001
BLOCK = 4
N_BOOT = 5000
BOOT_SEED = 0
ALPHA = 0.05
ABLATION = ("ret_1d", "rank_ret_1d")
PERTURB = ()
PREDS = ROOT / "reports" / "replay" / "predictions"
OUT = ROOT / "reports" / "replay" / "study"

PROTOCOL = {
    "models": MODELS,
    "primary": PRIMARY,
    "seeds": {"gbm": GBM_SEEDS, "gbm_r": (0,), "gbm_rank": (0,), "reversal": (0,)},
    "costs": COSTS,
    "primary_cost": PRIMARY_COST,
    "bootstrap": {"block_weeks": BLOCK, "draws": N_BOOT, "seed": BOOT_SEED, "alpha": ALPHA},
    "ablation_dropped": ABLATION,
    "perturbations": [{"kind": k, "eps": e, "replicates": n} for k, e, n in PERTURB],
    "promoted": False,
    "holdout": "not read",
}


def average_probs(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean score across seeds, on the dates and names present in every seed.
    Selection uses this average, not a vote of the baskets."""
    if not frames:
        raise ValueError("no score frames to average")
    idx = frames[0].index
    for frame in frames[1:]:
        idx = idx.intersection(frame.index)
    out = frames[0].loc[idx, [TARGET, TARGET_RET]].copy()
    out["prob"] = sum(frame.loc[idx, "prob"] for frame in frames) / len(frames)
    return out


def signal_returns(ledger: pd.DataFrame, capital: float) -> pd.Series:
    if ledger is None or ledger.empty or "status" not in ledger.columns:
        return pd.Series(dtype=float)
    filled = ledger[ledger["status"] == "filled"]
    if filled.empty:
        return pd.Series(dtype=float)
    pnl = filled["shares"] * (filled["exit_px"] - filled["entry_px"]) - filled["cost_paid"]
    return pnl.groupby(filled["signal"]).sum() / capital


def picks(ledger: pd.DataFrame) -> dict:
    if ledger is None or ledger.empty:
        return {}
    filled = ledger[ledger["status"] == "filled"]
    return {sig: set(g["ticker"]) for sig, g in filled.groupby("signal")}


def mean_jaccard(a: dict, b: dict) -> float:
    vals = []
    for key in set(a) & set(b):
        union = a[key] | b[key]
        vals.append(1.0 if not union else len(a[key] & b[key]) / len(union))
    return float(np.mean(vals)) if vals else float("nan")


def discordant(a_ledger, b_ledger, capital: float) -> dict:
    """Where the two baskets differ, how their funded returns differed."""
    pa, pb = picks(a_ledger), picks(b_ledger)
    ra, rb = signal_returns(a_ledger, capital), signal_returns(b_ledger, capital)
    keys = [k for k in set(pa) & set(pb) if pa[k] != pb[k] and k in ra.index and k in rb.index]
    diff = [(ra[k] - rb[k]) for k in keys]
    return {"signals": len(keys),
            "mean_return_diff": float(np.mean(diff)) if diff else float("nan")}


def development_weeks(market: pd.DataFrame, start, end, holdout) -> pd.DatetimeIndex:
    """Week-ends from the first scored session through the last funded mark.

    `end` is the last day the account still holds a position, not the last
    signal date. The signal is a Friday; the sale is the Friday after. The
    calendar stops strictly before the holdout.
    """
    cal = pd.DatetimeIndex(pd.to_datetime(market.index)).sort_values()
    if holdout is not None:
        cal = cal[cal < pd.Timestamp(holdout)]
    cal = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    if len(cal) == 0:
        return pd.DatetimeIndex([])
    return backtest.weekly_signal_dates(cal)


def weeks_from_equity(daily: pd.DataFrame, capital: float, calendar: pd.DatetimeIndex) -> pd.Series:
    """Account return at each common week-end, from the equity curve.

    Before the first mark the account is still the starting cash. After the
    last mark it stays at the ending equity, so a later week-end is a cash week.
    """
    prev = float(capital)
    equity = daily["equity"] if len(daily) else pd.Series(dtype=float)
    out = {}
    for day in pd.DatetimeIndex(calendar):
        have = equity.index[equity.index <= day] if len(equity) else []
        value = float(capital) if len(have) == 0 else float(equity.loc[have[-1]])
        out[day] = value / prev - 1.0
        prev = value
    return pd.Series(out, dtype=float)


def assert_calendar_covers_marks(calendar: pd.DatetimeIndex, accounts: dict, holdout) -> None:
    """The shared calendar must reach each account's last mark, and that mark
    must stay strictly before the holdout."""
    if holdout is not None:
        holdout = pd.Timestamp(holdout)
    for name, acc in accounts.items():
        daily = acc.get("daily")
        if daily is None or len(daily) == 0:
            continue
        last = pd.Timestamp(daily.index.max())
        if holdout is not None and last >= holdout:
            raise replay.ReplayError(f"{name} is marked on or after the locked holdout")
        if len(calendar) == 0 or pd.Timestamp(calendar.max()) < last:
            raise replay.ReplayError(
                f"{name} is still held on {last.date()}, after the evaluation calendar ends")


def validated_seeds(directory: Path, name: str) -> list[int]:
    """Seed files that are real score files. Skip markers are not seeds."""
    found = []
    for seed in range(5):
        path = Path(directory) / f"{name}-s{seed}.csv.gz"
        if not path.exists():
            continue
        try:
            validate_prediction_file(path)
        except replay.ReplayError:
            continue
        found.append(seed)
    return found


def assert_reconciles(name: str, account: dict, weeks: pd.Series) -> None:
    """Compounded weekly returns must equal the ledger's ending equity."""
    unresolved = int(account["stats"].get("unresolved_exits") or 0)
    ledger = account.get("ledger")
    if ledger is not None and len(ledger) and (ledger["status"] == "unresolved_exit").any():
        unresolved = max(unresolved, int((ledger["status"] == "unresolved_exit").sum()))
    if unresolved:
        raise replay.ReplayError(
            f"{name} has {unresolved} unresolved exits; those positions were bought "
            "and cannot be left out of the result")
    compounded = float((1.0 + weeks.fillna(0.0)).prod() - 1.0)
    book = account["stats"]["ending_equity"] / account["stats"]["capital"] - 1.0
    if abs(compounded - book) > 1e-6:
        raise replay.ReplayError(
            f"{name} weekly returns compound to {compounded:.6f} "
            f"but the ledger ended at {book:.6f}")


def align_weeks(series: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Cash weeks are zero, including weeks before the first trade, gaps, and
    weeks after the account has already exited."""
    if len(calendar) == 0:
        return pd.Series(dtype=float)
    return series.reindex(pd.DatetimeIndex(calendar)).fillna(0.0)


def paired_weeks(a: pd.Series, b: pd.Series, calendar: pd.DatetimeIndex | None = None) -> dict:
    if calendar is not None and len(calendar):
        a = align_weeks(a, calendar)
        b = align_weeks(b, calendar)
    else:
        idx = a.index.union(b.index).sort_values()
        a = a.reindex(idx).fillna(0.0)
        b = b.reindex(idx).fillna(0.0)
    both = pd.concat({"a": a, "b": b}, axis=1)
    diff = both["a"] - both["b"]
    lo, hi = echo.block_bootstrap_ci(diff.to_numpy(), block=BLOCK, n_boot=N_BOOT,
                                     alpha=ALPHA, seed=BOOT_SEED)
    half = len(diff) // 2
    return {"weeks": int(len(diff)),
            "mean_diff": float(diff.mean()) if len(diff) else float("nan"),
            "ci_lo": lo, "ci_hi": hi,
            "first_half": float(diff.iloc[:half].mean()) if half else float("nan"),
            "second_half": float(diff.iloc[half:].mean()) if half else float("nan")}


def _r(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), 6)


def summarise(accounts: dict[str, dict], extras: dict | None = None) -> dict:
    """accounts: model name -> replay() result at the primary cost, seed 0
    (or the ensemble, when that is what was passed). extras holds seeds,
    cost stress, ablation and perturbation notes."""
    extras = extras or {}
    left, right = PRIMARY
    primary = paired_weeks(accounts[left]["week_returns"], accounts[right]["week_returns"])
    rows = {}
    for name, acc in accounts.items():
        xiu = acc.get("xiu") or {}
        rows[name] = {
            "total_return": _r(acc["stats"]["total_return"]),
            "cagr": _r(acc["stats"]["cagr"]),
            "max_drawdown": _r(acc["stats"]["max_drawdown"]),
            "sharpe_daily": _r(acc["stats"]["sharpe_daily"]),
            "accepted": acc["stats"]["accepted"],
            "rejected": acc["stats"]["rejected"],
            "filled": acc["stats"]["filled"],
            "xiu_net_return": _r(xiu.get("net_return")),
            "ahead_of_xiu": None if not xiu else bool(acc["stats"]["total_return"] > xiu["net_return"]),
        }
    overlap = {
        "jaccard_echo_r_vs_reversal": _r(mean_jaccard(picks(accounts[left]["ledger"]),
                                                     picks(accounts[right]["ledger"]))),
        "discordant": discordant(accounts[left]["ledger"], accounts[right]["ledger"],
                                 accounts[left]["stats"]["capital"]),
    }
    report = {
        "protocol": PROTOCOL,
        "promoted": False,
        "accounts": rows,
        "primary": {k: _r(v) if isinstance(v, float) else v for k, v in primary.items()},
        "overlap": overlap,
        "seeds": extras.get("seeds", {}),
        "ensemble": extras.get("ensemble", {}),
        "costs": extras.get("costs", {}),
        "ablation": extras.get("ablation", {}),
        "perturbation_jaccard": extras.get("perturbation_jaccard", []),
        "env": fingerprint.env(),
    }
    report["primary"]["question"] = "ECHO-R weekly funded return minus reversal, cash weeks included"
    report["primary"]["interval"] = "moving-block bootstrap, 4-week blocks, 95%, seed 0"
    return report


def _replay_one(preds, bars, market, settings, cost):
    style = settings["styles"]["weekly-swing"]
    result = replay.replay(preds, bars, market, hold_days=style.hold_days, top_n=style.top_n,
                           cost=cost, holdout_start=settings["holdout_start"])
    if result["stats"].get("unresolved_exits"):
        raise replay.ReplayError(
            "evaluation stopped: a purchased position has no exit before the holdout")
    return result


def provenance_path(path: Path) -> Path:
    return path.parent / (path.name + ".provenance.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_prediction_file(path: Path) -> pd.DataFrame:
    """A finished score file: the columns the replay reads, and not a skip marker."""
    path = Path(path)
    raw = path.read_bytes()
    if raw.startswith(b"skip") or path.stat().st_size < 100_000:
        raise replay.ReplayError(f"{path.name} is not a completed prediction file")
    frame = pd.read_csv(path, parse_dates=["Date"]).set_index(["Date", "ticker"]).sort_index()
    missing = {"prob", TARGET, TARGET_RET} - set(frame.columns)
    if missing or frame.empty or frame["prob"].isna().all():
        raise replay.ReplayError(f"{path.name} is missing scores ({sorted(missing)})")
    return frame


def _load_preds(path: Path) -> pd.DataFrame:
    return validate_prediction_file(path)


def prediction_record(path: Path, job: dict | None = None) -> dict:
    frame = validate_prediction_file(path)
    dates = frame.index.get_level_values("Date")
    record = {
        "file": path.name,
        "sha256": _sha256(path),
        "rows": int(len(frame)),
        "first_date": str(pd.Timestamp(dates.min()).date()),
        "last_date": str(pd.Timestamp(dates.max()).date()),
        "repeated_fit": False,
    }
    if job:
        record.update(model=job.get("model"), seed=job.get("seed"),
                      drop=list(job.get("drop") or []),
                      perturb=job.get("perturb"))
    return record


def require_frozen(settings) -> dict:
    """Replay, the comparison and the nomination all read the checksummed prices."""
    from . import freeze
    if not freeze.exists():
        raise replay.ReplayError("verified frozen research prices are required")
    return freeze.verify(settings)


def audit_eligibility(preds: pd.DataFrame, bars: dict, top_n: int = 5) -> dict:
    """Names with a price that day but no score were not eligible. If we still
    filled every slot, a lower-ranked scored name may have taken a place.
    This does not refit anything."""
    scored = {}
    for date, day in preds.groupby(level="Date"):
        scored[pd.Timestamp(date)] = set(day.index.get_level_values("ticker"))
    flagged = []
    for date, names in scored.items():
        priced = {t for t, df in bars.items() if date in df.index and pd.notna(df.at[date, "Close"])}
        missing = priced - names
        if missing and len(names) >= top_n:
            flagged.append({"date": str(date.date()), "unscored": len(missing),
                            "scored": len(names)})
    return {"dates": len(scored), "dates_with_unscored_names": len(flagged),
            "examples": flagged[:8],
            "material": len(flagged) > max(5, len(scored) // 20)}


def fit_job(job: dict) -> str:
    """One walk-forward, in a worker process. Writes scores and returns the path."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    path = Path(job["path"])
    if path.exists() and not job.get("overwrite"):
        return str(path)
    from . import freeze
    from . import config as cfg
    settings = cfg.load()
    bars, market, _manifest = freeze.load(settings)
    if job.get("perturb"):
        kind, eps, rep = job["perturb"]
        bars, market = repro.perturb(bars, market, kind, float(eps), int(rep))
    hold = settings["styles"]["weekly-swing"].hold_days
    data = features.build_dataset(bars, market, cost=settings["cost"], hold_days=hold,
                                  peers=features.load_peers())
    dev = model.dev_only(data, settings["holdout_start"], hold)
    preds = model.walk_forward(dev, min_train_days=settings["min_train_days"],
                              step_days=settings["leaderboard_step_days"], hold_days=hold,
                              model_name=job["model"], seed=int(job["seed"]),
                              drop_features=tuple(job.get("drop") or ()))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (path.name + ".tmp")
    preds.to_csv(temporary)
    os.replace(temporary, path)
    record = prediction_record(path, job)
    record_path = provenance_path(path)
    temporary_record = record_path.parent / (record_path.name + ".tmp")
    temporary_record.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temporary_record, record_path)
    return str(path)


def _seeds_for(name: str) -> tuple[int, ...]:
    if name == "gbm":
        return GBM_SEEDS
    return (0,)


def jobs(directory: Path | None = None) -> list[dict]:
    """Fits still in the reduced grid. Reversal is one deterministic pass."""
    directory = directory or PREDS
    out = []
    for name in MODELS:
        for seed in _seeds_for(name):
            out.append({"model": name, "seed": seed, "drop": (), "perturb": None,
                        "path": str(directory / f"{name}-s{seed}.csv.gz")})
    for name in ("gbm_r", "gbm_rank"):
        out.append({"model": name, "seed": 0, "drop": ABLATION, "perturb": None,
                    "path": str(directory / f"{name}-s0-ablate.csv.gz")})
    return out


def run_fits(todo: list[dict] | None = None, workers: int = 3) -> list[str]:
    todo = todo if todo is not None else jobs()
    pending = [j for j in todo if not Path(j["path"]).exists()]
    done = [j["path"] for j in todo if Path(j["path"]).exists()]
    if not pending:
        return done
    if workers <= 1:
        return done + [fit_job(j) for j in pending]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fit_job, j): j for j in pending}
        for fut in as_completed(futures):
            done.append(fut.result())
            print(f"  fitted {futures[fut]['model']} seed {futures[fut]['seed']} -> {fut.result()}",
                  flush=True)
    return done


def _account_bundle(paths: dict[str, Path], bars, market, settings, cost=PRIMARY_COST) -> dict[str, dict]:
    return {name: _replay_one(_load_preds(path), bars, market, settings, cost)
            for name, path in paths.items()}


def build(settings, bars, market, directory: Path | None = None) -> dict:
    """Replay the saved scores. Training happens in run_fits, before this."""
    directory = directory or PREDS
    primary_paths = {name: directory / f"{name}-s0.csv.gz" for name in MODELS}
    missing = [str(p) for p in primary_paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("missing scores: " + ", ".join(missing))
    accounts = _account_bundle(primary_paths, bars, market, settings)
    extras: dict = {"seeds": {}, "ensemble": {}, "costs": {}, "ablation": {}, "perturbation_jaccard": []}
    for name in MODELS:
        seeds = _seeds_for(name)
        frames, totals = [], []
        for seed in seeds:
            frame = _load_preds(directory / f"{name}-s{seed}.csv.gz")
            frames.append(frame)
            if seed == 0:
                total = accounts[name]["stats"]["total_return"]
            else:
                total = _replay_one(frame, bars, market, settings, PRIMARY_COST)["stats"]["total_return"]
            totals.append({"seed": int(seed), "total_return": _r(total)})
        extras["seeds"][name] = totals
        if name != "reversal":
            ens = _replay_one(average_probs(frames), bars, market, settings, PRIMARY_COST)
            extras["ensemble"][name] = _r(ens["stats"]["total_return"])
        extras["costs"][name] = {}
        for cost in COSTS:
            if cost == PRIMARY_COST:
                extras["costs"][name][str(cost)] = _r(accounts[name]["stats"]["total_return"])
            else:
                acc = _replay_one(_load_preds(primary_paths[name]), bars, market, settings, cost)
                extras["costs"][name][str(cost)] = _r(acc["stats"]["total_return"])
    for name in ("gbm_r", "gbm_rank"):
        path = directory / f"{name}-s0-ablate.csv.gz"
        if path.exists():
            acc = _replay_one(_load_preds(path), bars, market, settings, PRIMARY_COST)
            extras["ablation"][name] = {
                "dropped": list(ABLATION),
                "total_return": _r(acc["stats"]["total_return"]),
                "full_model_total_return": _r(accounts[name]["stats"]["total_return"]),
            }
    base_picks = {name: picks(accounts[name]["ledger"]) for name in ("gbm_r", "gbm_rank", "reversal")}
    for kind, eps, reps in PERTURB:
        for rep in range(reps):
            tag = f"{kind}-{eps:.0e}-r{rep}"
            for name in ("gbm_r", "gbm_rank"):
                path = directory / f"{name}-s0-{tag}.csv.gz"
                rev = directory / f"reversal-s0-{tag}.csv.gz"
                if not path.exists() or not rev.exists():
                    continue
                led = _replay_one(_load_preds(path), bars, market, settings, PRIMARY_COST)["ledger"]
                rev_led = _replay_one(_load_preds(rev), bars, market, settings, PRIMARY_COST)["ledger"]
                extras["perturbation_jaccard"].append({
                    "model": name, "kind": kind, "eps": eps, "replicate": rep,
                    "jaccard_vs_unperturbed": _r(mean_jaccard(picks(led), base_picks[name])),
                    "jaccard_vs_reversal": _r(mean_jaccard(picks(led), picks(rev_led))),
                })
    echo_frame = _load_preds(primary_paths["gbm_r"])
    scored_dates = echo_frame.index.get_level_values("Date")
    last_mark = max(acc["daily"].index.max() for acc in accounts.values() if len(acc["daily"]))
    calendar = development_weeks(market, scored_dates.min(), last_mark,
                                 settings.get("holdout_start"))
    assert_calendar_covers_marks(calendar, accounts, settings.get("holdout_start"))
    for name, acc in accounts.items():
        acc["week_returns"] = weeks_from_equity(acc["daily"], acc["stats"]["capital"], calendar)
        assert_reconciles(name, acc, acc["week_returns"])
    report = summarise(accounts, extras)
    files = {}
    for name, path in primary_paths.items():
        files[path.name] = prediction_record(path, {"model": name, "seed": 0, "drop": ()})
    for seed in GBM_SEEDS:
        if seed == 0:
            continue
        path = directory / f"gbm-s{seed}.csv.gz"
        if path.exists() and path.stat().st_size >= 100_000:
            files[path.name] = prediction_record(path, {"model": "gbm", "seed": seed, "drop": ()})
    for name in ("gbm_r", "gbm_rank"):
        path = directory / f"{name}-s0-ablate.csv.gz"
        if path.exists() and path.stat().st_size >= 100_000:
            files[path.name] = prediction_record(path, {"model": name, "seed": 0, "drop": list(ABLATION)})
    report["prediction_files"] = files
    report["week_calendar"] = [str(pd.Timestamp(d).date()) for d in calendar]
    report["week_returns"] = {name: [None if pd.isna(v) else round(float(v), 12)
                                     for v in acc["week_returns"]]
                              for name, acc in accounts.items()}
    report["eligibility"] = audit_eligibility(
        echo_frame, bars, top_n=settings["styles"]["weekly-swing"].top_n)
    echo_seeds = validated_seeds(directory, "gbm_r")
    report["validated_seeds"] = {
        "gbm": validated_seeds(directory, "gbm"),
        "gbm_r": echo_seeds,
        "gbm_rank": validated_seeds(directory, "gbm_rank"),
        "reversal": validated_seeds(directory, "reversal"),
    }
    report["seed_stability"] = "evaluated" if len(echo_seeds) >= 2 else "not_evaluated"
    report["manifest"] = {
        "preds_dir": str(directory),
        "revision": replay._git_rev(),
        "xiu_cost_convention": replay.XIU_CONVENTION,
        "cost_convention": "one round trip charged on the entry notional; the leaderboard is unchanged",
        "evaluation_calendar_end": str(pd.Timestamp(calendar.max()).date()) if len(calendar) else None,
    }
    report["_accounts"] = accounts
    return report


def save_accounts(accounts: dict, directory: Path | None = None) -> Path:
    """Daily equity and the trade ledger for an independent check of the totals."""
    directory = (directory or OUT) / "accounts"
    directory.mkdir(parents=True, exist_ok=True)
    for name, acc in accounts.items():
        acc["daily"].to_csv(directory / f"{name}_daily.csv")
        acc["ledger"].to_csv(directory / f"{name}_ledger.csv", index=False)
    return directory


def save_report(report: dict, directory: Path | None = None) -> Path:
    directory = directory or OUT
    directory.mkdir(parents=True, exist_ok=True)
    accounts = report.pop("_accounts", None)
    path = directory / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    if accounts:
        save_accounts(accounts, directory)
    return path


def execute(settings, bars, market, workers: int = 3) -> dict:
    require_frozen(settings)
    print(f"Funded comparison: {', '.join(MODELS)}. Holdout is not read. Nothing is promoted.")
    run_fits(jobs(), workers=workers)
    report = build(settings, bars, market)
    path = save_report(report)
    print(f"Saved {path.relative_to(ROOT)}")
    prim = report["primary"]
    print(f"ECHO-R minus reversal: {prim['mean_diff']} per week "
          f"[{prim['ci_lo']}, {prim['ci_hi']}] over {prim['weeks']} weeks. promoted={report['promoted']}")
    return report
