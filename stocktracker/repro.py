"""Controlled reproducibility experiments (rules pre-registered in PLAN.md).

QUESTION
    How much of a backtest result is the model's signal, and how much is noise
    that has nothing to do with markets: random seeds, thread timing, or
    last-digit changes in the prices? Until we know the size of that noise
    (the "noise floor"), a difference between two models smaller than it
    cannot be told apart from luck.

WHAT RUNS (existing models only: gbm, rf, logreg; weekly-swing; frozen prices)
    identical   the same data, the same seed, run again          -> is it deterministic?
    seeds       the same data, different random seeds            -> noise from the model
    noise       prices nudged by tiny random amounts             -> noise from the data
    step        earlier prices rescaled at a few random dates,   -> what a Yahoo
                the way a dividend re-adjustment rescales them      re-adjustment does

    "Seed": the number that starts a model's random choices (which rows each
    tree sees, how the validation split falls). Same seed, same choices.
    "Perturb": change the input a tiny, controlled amount and see whether the
    output moves.

    Every run is compared with the first run (reference): same data, seed 0.
    The locked holdout is never touched (the frozen prices stop before it).
"""

from __future__ import annotations

import json
import time
import zlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import audit, backtest, features, fingerprint, model
from .config import ROOT

CONFIG_FILE = ROOT / "config" / "repro.json"
SEEDED = ("gbm", "rf")           # logreg has no random seed: its solver is deterministic


def load_config(path=None) -> dict:
    return {k: v for k, v in json.loads((path or CONFIG_FILE).read_text()).items() if not k.startswith("_")}


# ---- perturbing prices ------------------------------------------------------------------------

def _rng(kind: str, eps: float, rep: int, ticker: str) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(kind.encode()), int(round(-np.log10(eps) * 10)), rep,
                                  zlib.crc32(ticker.encode())])


def _scaled(df: pd.DataFrame, factor: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    for c in ("Open", "High", "Low", "Close"):
        out[c] = out[c].to_numpy() * factor        # one factor per row, so High >= Low still holds
    return out


def perturb(bars: dict, market: pd.DataFrame, kind: str, eps: float, rep: int, n_steps: int = 4):
    """kind 'noise': every day's prices times (1 + eps * z), z ~ N(0, 1), independently.
    kind 'step':  at n_steps random dates per stock, everything before that date is
    times (1 + eps * z). A dividend re-adjustment does just this."""
    def one(t, df):
        r, n = _rng(kind, eps, rep, t), len(df)
        if kind == "noise":
            f = 1 + eps * r.standard_normal(n)
        elif kind == "step":
            f = np.ones(n)
            for p in r.integers(1, n, n_steps):
                f[:p] *= 1 + eps * r.standard_normal()
        else:
            raise ValueError(kind)
        return _scaled(df, f)
    return {t: one(t, df) for t, df in bars.items()}, one(market.attrs.get("name", "XIU.TO"), market)


# ---- measuring a run --------------------------------------------------------------------------

def picks_by_date(preds: pd.DataFrame, top_n: int, min_prob: float | None, weekly: bool) -> dict:
    p = preds
    if weekly:
        dates = p.index.get_level_values("Date")
        p = p[dates.isin(backtest.weekly_signal_dates(dates.unique()))]
    out = {}
    for date, day in p.groupby(level="Date"):
        top = day if min_prob is None else day[day["prob"] >= min_prob]
        out[date] = frozenset(top.nlargest(top_n, "prob").index.get_level_values("ticker"))
    return out


def jaccard(a: dict, b: dict) -> tuple[float, float]:
    """Mean and minimum over weeks of |A and B| / |A or B| (1.0 = the same stocks)."""
    vals = []
    for d in a.keys() & b.keys():
        u = a[d] | b[d]
        vals.append(1.0 if not u else len(a[d] & b[d]) / len(u))
    return (float(np.mean(vals)), float(np.min(vals))) if vals else (float("nan"), float("nan"))


def measure(preds: pd.DataFrame, ref: pd.DataFrame | None, ref_picks: dict | None, style, settings) -> dict:
    kw = dict(top_n=style.top_n, min_prob=settings["min_prob"], cost=settings["cost"], weekly=style.weekly)
    ms, bs, _ = backtest.run(preds, **kw)
    capped, _, _ = backtest.run(preds, cap=True, **kw)
    rec = {"total_pct": round(ms["total_return_%"], 3), "total_pct_capped": round(capped["total_return_%"], 3),
           "avg_net_pct": round(ms["avg_net_per_trade_%"], 5), "trades": ms["trades"],
           "weeks_traded": ms["periods_traded"], "auc": round(model.auc(preds), 6),
           "buy_all_total_pct": round(bs["total_return_%"], 3)}
    picks = picks_by_date(preds, style.top_n, settings["min_prob"], style.weekly)
    if ref is not None:
        both = preds.index.intersection(ref.index)
        diff = (preds.loc[both, "prob"] - ref.loc[both, "prob"]).abs()
        rec["max_abs_prob_diff"] = float(diff.max())
        rec["rank_corr"] = round(float(preds.loc[both, "prob"].corr(ref.loc[both, "prob"], method="spearman")), 6)
        rec["pick_jaccard_mean"], rec["pick_jaccard_min"] = (round(v, 4) for v in jaccard(picks, ref_picks))
    return rec, picks


def summarise(runs: list[dict], ref: dict) -> dict:
    """Spread across replicates, in the units of the result itself."""
    def col(k):
        return np.array([r[k] for r in runs], dtype=float)
    out = {"runs": len(runs)}
    for k in ("total_pct", "total_pct_capped", "avg_net_pct"):
        v = col(k)
        out[k] = {"min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
                  "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0,
                  "max_abs_vs_reference": round(float(np.abs(v - ref[k]).max()), 4)}
    out["max_abs_prob_diff"] = float(col("max_abs_prob_diff").max())
    out["min_rank_corr"] = float(col("rank_corr").min())
    out["min_pick_jaccard_mean"] = float(col("pick_jaccard_mean").min())
    out["min_pick_jaccard_min"] = float(col("pick_jaccard_min").min())
    return out


# ---- the experiments --------------------------------------------------------------------------

def run(proj, settings: dict, cfg: dict | None = None, minutes: float | None = None,
        log=print, save=None) -> dict:
    cfg = cfg or load_config()
    style = settings["styles"][cfg["style"]]
    hold, step = style.hold_days, settings["leaderboard_step_days"]
    holdout, mtd = settings["holdout_start"], settings["min_train_days"]
    peers = features.load_peers()
    calendar = proj.market.index
    t0 = time.time()
    deadline = t0 + minutes * 60 if minutes else None
    models = cfg["models"]

    result = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "style": style.name, "hold_days": hold, "step_days": step, "config": cfg,
              "data": proj.data_info(), "env": fingerprint.env(), "reference": {}, "experiments": {},
              "incomplete": False, "seconds": None}

    def out_of_time() -> bool:
        if deadline and time.time() > deadline:
            result["incomplete"] = True
            return True
        return False

    def dev_for(bars, market):
        ds = features.build_dataset(bars, market, cost=settings["cost"], hold_days=hold, peers=peers)
        return model.dev_only(ds, holdout, hold)

    def fit(dev, name, seed):
        return model.walk_forward(dev, min_train_days=mtd, step_days=step, hold_days=hold,
                                  model_name=name, seed=seed)

    log(f"Reproducibility: {style.name}, models {models}, frozen prices ({proj.data_info().get('manifest_sha256', '')[:12]})")
    base = dev_for(proj.bars, proj.market)
    refs, ref_picks, ref_stats = {}, {}, {}
    groups = {"identical": {}, "seeds": {}, "noise": {}, "step": {}}

    # ---- identical data, identical seed: the reference run, then the same again
    for name in models:
        refs[name] = fit(base, name, 0)
        ref_stats[name], ref_picks[name] = measure(refs[name], None, None, style, settings)
        ref_stats[name]["same_stock_in_overlapping_weeks"] = audit.same_ticker_overlaps(
            refs[name], calendar, hold, style.top_n, settings["min_prob"])
        log(f"  reference {name}: total {ref_stats[name]['total_pct']}%, avg/trade {ref_stats[name]['avg_net_pct']}%")
    result["reference"] = ref_stats

    def record(group, key, name, rec_list):
        s = summarise(rec_list, ref_stats[name])
        groups[group].setdefault(key, {})[name] = {"summary": s, "runs": rec_list}
        result["experiments"] = groups
        if save:
            save(result)

    for name in models:
        recs = []
        for r in range(int(cfg["repeat_runs"])):
            if out_of_time():
                break
            p = fit(base, name, 0)
            rec, _ = measure(p, refs[name], ref_picks[name], style, settings)
            recs.append({"replicate": r, **rec})
        if recs:
            record("identical", "same data, same seed", name, recs)
            tol = cfg["equal_tolerance"]
            s = groups["identical"]["same data, same seed"][name]["summary"]
            s["deterministic"] = bool(s["max_abs_prob_diff"] <= tol and s["min_pick_jaccard_min"] == 1.0)
            log(f"  identical {name}: max |prob diff| {s['max_abs_prob_diff']:.2e}, deterministic={s['deterministic']}")

    for name in [m for m in models if m in SEEDED]:
        recs = []
        for seed in cfg["seeds"]:
            if seed == 0:
                continue
            if out_of_time():
                break
            p = fit(base, name, seed)
            rec, _ = measure(p, refs[name], ref_picks[name], style, settings)
            recs.append({"seed": seed, **rec})
        if recs:
            record("seeds", "different seeds", name, recs)
            s = groups["seeds"]["different seeds"][name]["summary"]
            log(f"  seeds {name}: total {s['total_pct']['min']}..{s['total_pct']['max']}%, "
                f"min pick overlap {s['min_pick_jaccard_mean']:.2f}")

    for kind, key_eps, key_reps in (("noise", "noise_levels", "noise_replicates"),
                                    ("step", "step_levels", "step_replicates")):
        for eps in cfg[key_eps]:
            per_model = {m: [] for m in models}
            for rep in range(int(cfg[key_reps])):
                if out_of_time():
                    break
                bars, market = perturb(proj.bars, proj.market, kind, eps, rep)
                dev = dev_for(bars, market)
                for name in models:
                    p = fit(dev, name, 0)
                    rec, _ = measure(p, refs[name], ref_picks[name], style, settings)
                    per_model[name].append({"replicate": rep, **rec})
            for name in models:
                if per_model[name]:
                    record(kind, f"{eps:.0e}", name, per_model[name])
                    s = groups[kind][f"{eps:.0e}"][name]["summary"]
                    log(f"  {kind} {eps:.0e} {name}: total {s['total_pct']['min']}..{s['total_pct']['max']}% "
                        f"(ref {ref_stats[name]['total_pct']}%), min pick overlap {s['min_pick_jaccard_mean']:.2f}")
            if out_of_time():
                break

    result["experiments"] = groups
    result["seconds"] = round(time.time() - t0)
    result["noise_floor"] = noise_floor(result)
    return result


def noise_floor(result: dict) -> dict:
    """Per model: the widest range of weekly-swing totals seen under any one source of
    noise, as percentage points around the reference. Differences between models (or
    variants) smaller than this are not distinguishable from noise."""
    out = {}
    for name, ref in result["reference"].items():
        sources = {}
        for group, keys in result["experiments"].items():
            for key, per_model in keys.items():
                if name in per_model:
                    s = per_model[name]["summary"]
                    sources[f"{group}: {key}"] = s["total_pct"]["max_abs_vs_reference"]
        out[name] = {"reference_total_pct": ref["total_pct"],
                     "largest_move_by_source_pp": sources,
                     "largest_move_overall_pp": round(max(sources.values()), 3) if sources else None}
    return out


def print_report(r: dict):
    print(f"\nReproducibility ({r['style']}, frozen prices, {r['seconds']}s"
          f"{', INCOMPLETE (time ran out)' if r['incomplete'] else ''})")
    for name, ref in r["reference"].items():
        print(f"\n{name}: reference total {ref['total_pct']}% (capped {ref['total_pct_capped']}%), "
              f"avg/trade {ref['avg_net_pct']}%, buy-all {ref['buy_all_total_pct']}%")
        for group, keys in r["experiments"].items():
            for key, per_model in keys.items():
                if name not in per_model:
                    continue
                s = per_model[name]["summary"]
                print(f"   {group:<9} {key:<22} total {s['total_pct']['min']:>8}..{s['total_pct']['max']:<8} "
                      f"capped {s['total_pct_capped']['min']:>8}..{s['total_pct_capped']['max']:<8} "
                      f"pick overlap >= {s['min_pick_jaccard_mean']:.2f}  rank corr >= {s['min_rank_corr']:.4f}"
                      f"{'  DETERMINISTIC' if s.get('deterministic') else ''}")
