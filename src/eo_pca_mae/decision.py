"""Plan Section 7 decision rules, applied to validation probe metrics (and the final test check).

Input: a metrics table with one row per (arm, pretraining seed, epoch, split, budget, sample seed) and columns
`macro_f1` (percent), `accuracy`, `train_time_s`. Only full-label rows (`budget == "full"`) enter the rules.
All comparisons use unrounded values. Thresholds come from configs/pilot.yaml (`decision`).

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def full_rows(df: pd.DataFrame, split: str) -> pd.DataFrame:
    return df[(df["split"] == split) & (df["budget"] == "full")]


def score(df: pd.DataFrame, arm: str, seed: int, epoch: int, split: str = "val") -> float | None:
    r = full_rows(df, split)
    r = r[(r["arm"] == arm) & (r["seed"] == seed) & (r["epoch"] == epoch)]
    return float(r["macro_f1"].iloc[0]) if len(r) else None


def curve(df: pd.DataFrame, arm: str, seed: int, split: str = "val") -> pd.DataFrame:
    r = full_rows(df, split)
    return r[(r["arm"] == arm) & (r["seed"] == seed)].sort_values("epoch")[["epoch", "macro_f1", "train_time_s"]]


def efficiency(df: pd.DataFrame, arm: str, seed: int, final_epoch: int, dcfg: dict,
               split: str = "val") -> dict[str, Any] | None:
    """Efficiency signal of `arm` against A on one paired seed (plan Section 7)."""
    ca, cx = curve(df, "A", seed, split), curve(df, arm, seed, split)
    fa = score(df, "A", seed, final_epoch, split)
    fx = score(df, arm, seed, final_epoch, split)
    if fa is None or fx is None:
        return None
    target = fa - dcfg["efficiency_target_offset_pp"]

    def first(c: pd.DataFrame) -> tuple[int | None, float | None]:
        hit = c[c["macro_f1"] >= target]
        return (int(hit["epoch"].iloc[0]), float(hit["train_time_s"].iloc[0])) if len(hit) else (None, None)

    ea, ta = first(ca)
    ex, tx = first(cx)
    qualifies = (ex is not None and ex <= dcfg["efficiency_by_fraction"] * final_epoch
                 and (ea is None or ex < ea) and fx >= target)
    ratio = (tx / ta) if (tx is not None and ta) else None
    return {"arm": arm, "seed": seed, "target": target, "first_epoch_A": ea, "first_epoch_X": ex,
            "time_to_target_A_s": ta, "time_to_target_X_s": tx, "time_ratio_X_over_A": ratio,
            "final_X": fx, "final_A": fa, "qualifies": bool(qualifies),
            "twofold_wallclock": bool(qualifies and ratio is not None and ratio <= dcfg["twofold_time_ratio"])}


def screen(df: pd.DataFrame, cfg: dict, seed: int = 42) -> dict[str, Any]:
    """After the paired A/B screen: baseline check, Delta, efficiency, and which runs the spend order triggers."""
    dcfg, final = cfg["decision"], cfg["eval"]["primary_epoch"]
    fa, fb = score(df, "A", seed, final), score(df, "B", seed, final)
    ua = score(df, "A", seed, 0)
    if fa is None or fb is None or ua is None:
        return {"status": "missing", "next_runs": [], "note": "A or B (or the untrained score) missing"}
    delta = fb - fa
    eff = efficiency(df, "B", seed, final, dcfg)
    out = {"seed": seed, "F_A": fa, "F_B": fb, "F_untrained": ua, "delta_pp": delta, "efficiency_B": eff}
    if fa <= ua:
        out.update(status="baseline_uninformative", next_runs=[],
                   note="A final <= untrained: inspect curves, preprocessing, mask order, probe convergence")
    elif delta >= dcfg["gain_threshold_pp"] or eff["qualifies"]:
        out.update(status="B_qualified_for_C",
                   next_runs=[("C", 42), ("A", 43), ("B", 43), ("A", 44), ("B", 44), ("C", 43), ("C", 44)],
                   note="Spend order step 3: C at 42, then paired A/B at 43 and 44, then C at 43 and 44")
    else:
        out.update(status="stop_after_screen", next_runs=[],
                   note="Delta < 0.5 pp and no efficiency signal: stop after the paired screen")
    return out


def verdict(df: pd.DataFrame, cfg: dict, split: str = "val") -> dict[str, Any]:
    """First applicable row of the plan's verdict table, with the evidence it used."""
    dcfg, final = cfg["decision"], cfg["eval"]["primary_epoch"]
    seeds = sorted(set(full_rows(df, split)["seed"]))
    paired = [s for s in seeds if score(df, "A", s, final, split) is not None
              and score(df, "B", s, final, split) is not None]
    c_seeds = [s for s in paired if score(df, "C", s, final, split) is not None]
    ev: dict[str, Any] = {"paired_seeds": paired, "control_seeds": c_seeds, "split": split, "final_epoch": final}
    if not paired:
        return {"verdict": "INCONCLUSIVE", "rule": 1, "reason": "A or B missing", "evidence": ev}

    deltas = {s: score(df, "B", s, final, split) - score(df, "A", s, final, split) for s in paired}
    untrained = {s: score(df, "A", s, 0, split) for s in paired}
    uninformative = [s for s in paired if untrained[s] is not None and score(df, "A", s, final, split) <= untrained[s]]
    eff_b = {s: efficiency(df, "B", s, final, dcfg, split) for s in paired}
    eff_c = {s: efficiency(df, "C", s, final, dcfg, split) for s in c_seeds}
    mean_delta = sum(deltas.values()) / len(deltas)
    speed_b = all(eff_b[s]["qualifies"] for s in paired)
    bc = {s: score(df, "B", s, final, split) - score(df, "C", s, final, split) for s in c_seeds}
    mean_bc = sum(bc.values()) / len(bc) if bc else None
    ev.update(delta_pp_by_seed=deltas, mean_delta_pp=mean_delta, untrained_A_by_seed=untrained,
              efficiency_B=eff_b, efficiency_C=eff_c, consistent_speed_signal_B=speed_b,
              B_minus_C_pp_by_seed=bc, mean_B_minus_C_pp=mean_bc)

    def out(v: str, rule: int, reason: str, **kw: Any) -> dict[str, Any]:
        return {"verdict": v, "rule": rule, "reason": reason, "provisional": len(paired) == 1,
                "evidence": ev, **kw}

    g = dcfg["gain_threshold_pp"]
    if uninformative:
        return out("INCONCLUSIVE", 1, f"baseline uninformative on seeds {uninformative} (A final <= untrained)")
    signs = {math.copysign(1, d) for d in deltas.values() if d != 0}
    if len(paired) >= 2 and len(signs) > 1 and not speed_b:
        return out("REPLICATE", 2, "A/B differences change sign across seeds and no consistent speed signal")
    if mean_delta < g and not speed_b:
        clear = mean_delta <= dcfg["clear_negative_pp"]
        return out("NO-GO", 3, f"mean gain {mean_delta:+.3f} pp < {g} pp and no consistent speed signal"
                   + (" (clear negative screen: loss >= 2 pp)" if clear else ""), clear_negative=clear)
    if not c_seeds:
        return out("REPLICATE", 4, "B shows promise but the random control C is missing")
    speed_c_any = any(eff_c[s]["qualifies"] for s in c_seeds)
    if speed_b and not speed_c_any:
        wall = all(eff_b[s]["twofold_wallclock"] for s in paired)
        return out("GO", 5, "distinct speed advantage: B qualifies on every A/B seed, C fails on every control seed",
                   claim="learning efficiency", twofold_wallclock=wall)
    only_speed = mean_delta < g
    if mean_bc is None or mean_bc <= dcfg["distinct_accuracy_margin_pp"] or (only_speed and speed_c_any):
        return out("REDIRECT", 6, "no distinct accuracy advantage of B over C"
                   if not (only_speed and speed_c_any) else "B's only gain is speed and C shares it",
                   claim="compact targets")
    if mean_delta >= dcfg["strong_gain_pp"] or (mean_delta >= g and len(paired) == 3
                                                 and all(d > 0 for d in deltas.values())):
        return out("GO", 7, "accuracy gain over A and distinct advantage over C", claim="accuracy")
    return out("REPLICATE", 8, "other positive result: more paired seeds or controls needed")


def check_on_test(val_verdict: dict, test_df: pd.DataFrame, cfg: dict) -> dict[str, Any]:
    """Final test check: downgrade a positive recommendation to REPLICATE if it does not hold on test."""
    final, v = cfg["eval"]["primary_epoch"], val_verdict["verdict"]
    paired = val_verdict["evidence"]["paired_seeds"]
    c_seeds = val_verdict["evidence"]["control_seeds"]
    d_test = {s: score(test_df, "B", s, final, "test") - score(test_df, "A", s, final, "test") for s in paired
              if score(test_df, "B", s, final, "test") is not None and score(test_df, "A", s, final, "test") is not None}
    bc_test = {s: score(test_df, "B", s, final, "test") - score(test_df, "C", s, final, "test") for s in c_seeds
               if score(test_df, "C", s, final, "test") is not None}
    res: dict[str, Any] = {"validation_verdict": v, "test_delta_pp_by_seed": d_test,
                           "test_mean_delta_pp": sum(d_test.values()) / len(d_test) if d_test else None,
                           "test_B_minus_C_pp_by_seed": bc_test,
                           "test_mean_B_minus_C_pp": sum(bc_test.values()) / len(bc_test) if bc_test else None}
    final_v, reasons = v, []
    if v in ("GO", "REDIRECT"):
        claim = val_verdict.get("claim")
        if claim == "accuracy":
            if res["test_mean_delta_pp"] is None or res["test_mean_delta_pp"] <= 0:
                reasons.append("accuracy advantage over A reverses on test")
            if res["test_mean_B_minus_C_pp"] is None or res["test_mean_B_minus_C_pp"] <= 0:
                reasons.append("accuracy advantage over C reverses on test")
        if claim == "learning efficiency":
            early = {}
            for s in paired:
                e = val_verdict["evidence"]["efficiency_B"][s]["first_epoch_X"]
                fb_early = score(test_df, "B", s, e, "test")
                fa_final = score(test_df, "A", s, final, "test")
                early[s] = {"epoch": e, "B_early_test": fb_early, "A_final_test": fa_final,
                            "within_0.5pp": fb_early is not None and fa_final is not None
                            and fb_early >= fa_final - cfg["decision"]["efficiency_target_offset_pp"]}
            res["early_B_check"] = early
            if not all(x["within_0.5pp"] for x in early.values()):
                reasons.append("early B checkpoint not within 0.5 pp of final A on test")
        if claim == "compact targets" and res["test_mean_delta_pp"] is not None and val_verdict["evidence"][
                "mean_delta_pp"] > 0 and res["test_mean_delta_pp"] <= 0:
            reasons.append("the gain over A that motivated compact targets reverses on test")
        if reasons:
            final_v = "REPLICATE"
    res.update(final_verdict=final_v, downgrade_reasons=reasons)
    return res
