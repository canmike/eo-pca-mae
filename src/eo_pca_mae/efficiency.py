"""Pilot 02 decision rules (docs/plans/02_efficiency.md, Sections 3, 5, 6): learning speed from dense curves.

Input: the probe metrics table (scripts/06_probe.py) with columns arm, seed, epoch, split, budget, sample_seed,
macro_f1 (percent), train_time_s. Thresholds come from configs/pilot02.yaml (`decision`). Unrounded values.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ARMS = ("A", "B", "C")


def curve(df: pd.DataFrame, arm: str, seed: int, split: str = "val", budget: str = "full") -> pd.DataFrame:
    """Epoch-sorted curve; few-shot budgets are averaged over the label draws."""
    r = df[(df["arm"] == arm) & (df["seed"] == seed) & (df["split"] == split) & (df["budget"].astype(str) == budget)]
    return (r.groupby("epoch", as_index=False).agg(macro_f1=("macro_f1", "mean"), train_time_s=("train_time_s", "first"))
            .sort_values("epoch"))


def aulc(c: pd.DataFrame, lo: int, hi: int) -> float | None:
    """Trapezoid mean of macro-F1 over [lo, hi]; None if the curve does not cover both ends."""
    c = c[(c["epoch"] >= lo) & (c["epoch"] <= hi)]
    if c.empty or c["epoch"].min() != lo or c["epoch"].max() != hi:
        return None
    return float(np.trapezoid(c["macro_f1"].to_numpy(), c["epoch"].to_numpy()) / (hi - lo))


def value(c: pd.DataFrame, epoch: int) -> float | None:
    r = c[c["epoch"] == epoch]
    return float(r["macro_f1"].iloc[0]) if len(r) else None


def first_reach(c: pd.DataFrame, target: float) -> tuple[int | None, float | None]:
    hit = c[c["macro_f1"] >= target]
    return (int(hit["epoch"].iloc[0]), float(hit["train_time_s"].iloc[0])) if len(hit) else (None, None)


def per_seed(df: pd.DataFrame, cfg: dict, seed: int, split: str = "val") -> dict[str, Any] | None:
    d, final = cfg["decision"], cfg["eval"]["primary_epoch"]
    lo, hi = d["aulc_epochs"]
    curves = {a: curve(df, a, seed, split) for a in ARMS}
    if any(c.empty or value(c, final) is None for c in curves.values()):
        return None
    u = value(curves["A"], 0)
    fa = value(curves["A"], final)
    au = {a: aulc(c, lo, hi) for a, c in curves.items()}
    out: dict[str, Any] = {"seed": seed, "untrained": u, "final": {a: value(c, final) for a, c in curves.items()},
                           "aulc": au, "delta_aulc_vs_A": {a: au[a] - au["A"] for a in ARMS if a != "A"},
                           "B_minus_C_aulc": au["B"] - au["C"]}
    targets = {"pilot01_target": fa - d["target_offset_pp"], "gain90_target": u + d["gain_fraction"] * (fa - u)}
    out["targets"] = {}
    for name, t in targets.items():
        res = {"target": t}
        for a, c in curves.items():
            e, tt = first_reach(c, t)
            res[a] = {"first_epoch": e, "time_s": tt}
        for a in ("B", "C"):
            ea, ta = res["A"]["first_epoch"], res["A"]["time_s"]
            ex, tx = res[a]["first_epoch"], res[a]["time_s"]
            res[a]["qualifies"] = bool(ex is not None and ex <= d["efficiency_by_fraction"] * final
                                       and (ea is None or ex < ea) and out["final"][a] >= t)
            res[a]["time_ratio_vs_A"] = (tx / ta) if (tx is not None and ta) else None
            res[a]["twofold_wallclock"] = bool(res[a]["qualifies"] and res[a]["time_ratio_vs_A"] is not None
                                               and res[a]["time_ratio_vs_A"] <= d["twofold_time_ratio"])
        out["targets"][name] = res
    # 100-shot (secondary)
    c100 = {a: curve(df, a, seed, split, "100") for a in ARMS}
    if all(not c.empty for c in c100.values()):
        a100 = {a: aulc(c, lo, hi) for a, c in c100.items()}
        out["shot100"] = {"aulc": a100, "final": {a: value(c, final) for a, c in c100.items()},
                          "delta_aulc_B_vs_A": None if None in a100.values() else a100["B"] - a100["A"],
                          "delta_final_B_vs_A": value(c100["B"], final) - value(c100["A"], final),
                          "B_minus_C_final": value(c100["B"], final) - value(c100["C"], final)}
    return out


def verdict(df: pd.DataFrame, cfg: dict, split: str = "val") -> dict[str, Any]:
    """First applicable row of the plan's Section 5 table."""
    d = cfg["decision"]
    seeds = cfg["train"]["seeds"]
    rows = {s: per_seed(df, cfg, s, split) for s in seeds}
    ev: dict[str, Any] = {"split": split, "per_seed": rows}

    def out(v: str, row: int, reason: str, **kw: Any) -> dict[str, Any]:
        return {"verdict": v, "row": row, "reason": reason, "evidence": ev, **kw}

    missing = [s for s, r in rows.items() if r is None or None in r["aulc"].values()]
    if missing:
        return out("INCONCLUSIVE", 1, f"runs or checkpoints missing for seeds {missing}")
    uninformative = [s for s, r in rows.items() if r["final"]["A"] <= r["untrained"]]
    if uninformative:
        return out("INCONCLUSIVE", 1, f"baseline uninformative (A final <= untrained) on seeds {uninformative}")
    db = {s: r["delta_aulc_vs_A"]["B"] for s, r in rows.items()}
    dc = {s: r["delta_aulc_vs_A"]["C"] for s, r in rows.items()}
    bc = {s: r["B_minus_C_aulc"] for s, r in rows.items()}
    mean_b, mean_c, mean_bc = (float(np.mean(list(x.values()))) for x in (db, dc, bc))
    ev.update(delta_aulc_B=db, delta_aulc_C=dc, B_minus_C=bc, mean_delta_aulc_B=mean_b,
              mean_delta_aulc_C=mean_c, mean_B_minus_C=mean_bc)
    if mean_b < d["nogo_below_pp"]:
        slower = mean_b <= d["slower_flag_pp"] and all(v < 0 for v in db.values())
        return out("NO-GO", 2, f"mean early-AULC gain of B over A {mean_b:+.3f} pp < {d['nogo_below_pp']} pp"
                   + ("; B learns slower" if slower else ""), b_learns_slower=slower)
    if mean_b < d["go_min_pp"] or any(v <= 0 for v in db.values()):
        return out("REPLICATE", 3, f"weak or unstable: mean {mean_b:+.3f} pp, per seed {db}")
    if mean_bc < d["b_vs_c_min_pp"]:
        return out("REDIRECT", 4, f"B faster than A (mean {mean_b:+.3f} pp) but not than C (B - C {mean_bc:+.3f} pp)")
    return out("GO", 5, f"B faster than A (mean {mean_b:+.3f} pp, all seeds > 0) and than C (B - C {mean_bc:+.3f} pp)")


def check_on_test(val_verdict: dict, test_df: pd.DataFrame, cfg: dict) -> dict[str, Any]:
    t = verdict(test_df, cfg, "test")
    v = val_verdict["verdict"]
    mean_test = t["evidence"].get("mean_delta_aulc_B")
    final, reasons = v, []
    if v in ("GO", "REDIRECT") and (mean_test is None or mean_test <= 0):
        final, reasons = "REPLICATE", ["mean early-AULC gain of B over A is <= 0 on test"]
    return {"validation_verdict": v, "test_rule_outcome_for_reference": t["verdict"],
            "test_mean_delta_aulc_B": mean_test, "test_evidence": t["evidence"], "final_verdict": final,
            "downgrade_reasons": reasons}
