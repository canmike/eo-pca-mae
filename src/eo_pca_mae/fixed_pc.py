"""Pilot 03 decision rules (docs/plans/03_fixed_pc_targets.md, Section 7), fixed before training.

Inputs are paired epoch-100 all-label validation macro-F1 differences d_s = F_{D2,s} - F_{A,s} in percentage
points, unrounded. Thresholds come from configs/pilot03.yaml (`decision`).

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import math
import statistics


def summarize(deltas: dict[int, float]) -> dict:
    v = [deltas[s] for s in sorted(deltas)]
    return {"by_seed": {int(s): float(deltas[s]) for s in sorted(deltas)}, "n": len(v),
            "mean": float(statistics.fmean(v)) if v else math.nan,
            "sd": float(statistics.stdev(v)) if len(v) > 1 else math.nan,
            "n_positive": sum(d > 0 for d in v)}


def primary_verdict(deltas: dict[int, float], valid: bool, rules: dict, n_required: int = 3) -> dict:
    """Section 7 table, applied in order to D2 vs A on validation."""
    s = summarize(deltas)
    go, rep_mean, rep_seed = rules["go_mean_pp"], rules["replicate_mean_pp"], rules["replicate_seed_pp"]
    n_big = sum(d >= rep_seed for d in s["by_seed"].values())
    if not valid or s["n"] < n_required:
        verdict, reason = "INCONCLUSIVE", "broken pairing, invalid baseline, leakage or fewer than three valid pairs"
    elif s["mean"] >= go and s["n_positive"] == s["n"]:
        verdict, reason = "GO", f"mean gain >= {go} pp and all paired gains positive"
    elif s["mean"] >= rep_mean or n_big >= 2:
        verdict, reason = "REPLICATE", f"mean gain >= {rep_mean} pp or >= 2 seeds gain >= {rep_seed} pp"
    else:
        verdict, reason = "NO-GO", "none of the GO/REPLICATE conditions holds"
    return {**s, "n_seeds_gain_ge_replicate_seed_pp": n_big, "verdict": verdict, "reason": reason}


def is_candidate(deltas: dict[int, float], rules: dict, n_required: int = 3) -> bool:
    """Exploratory mask: mean gain >= 1.0 pp over A and a win on all three seeds."""
    s = summarize(deltas)
    return s["n"] >= n_required and s["mean"] >= rules["candidate_mean_pp"] and s["n_positive"] == s["n"]


def test_check(val_verdict: str, test_deltas: dict[int, float], rules: dict) -> dict:
    """Geographic check: a validation GO becomes REPLICATE if the mean paired test gain is below the threshold or
    fewer than two test seeds favor D2. Never upgrades."""
    s = summarize(test_deltas)
    final, reason = val_verdict, "test cannot change a non-GO verdict"
    if val_verdict == "GO":
        if not (s["mean"] >= rules["test_min_mean_pp"] and s["n_positive"] >= rules["test_min_seeds_positive"]):
            final, reason = "REPLICATE", "validation GO not confirmed on test (downgrade)"
        else:
            reason = "validation GO confirmed on test"
    return {**s, "validation_verdict": val_verdict, "final_verdict": final, "reason": reason}
