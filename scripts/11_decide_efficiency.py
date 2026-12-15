"""Pilot 02 decisions (docs/plans/02_efficiency.md, Sections 4-7), login node, seconds.

    python -I scripts/11_decide_efficiency.py verdict      # freeze the validation verdict + test plan (once)
    python -I scripts/11_decide_efficiency.py test-check   # after test probes: downgrade-only check

`verdict` also writes the secondary results that need no test data: the pairing check, the reproducibility
comparison with pilot 01 (seed 42, epochs 0/10/25/50/100) and pilot 01's verdict table re-applied on three seeds.
The test plan covers all nine runs at every checkpoint up to epoch 50 plus epoch 100.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import pandas as pd

from eo_pca_mae import decision as d01
from eo_pca_mae.config import REPO_ROOT, load_config, provenance, read_json, results_path, write_json
from eo_pca_mae.efficiency import check_on_test, verdict

CONFIG = "configs/pilot02.yaml"


def runs(cfg: dict) -> dict[str, dict]:
    out = {}
    for p in sorted((cfg["paths"]["results"] / "runs").glob("*/run_meta.json")):
        m = read_json(p)
        if m.get("complete"):
            out[p.parent.name] = m
    return out


def pairing(cfg: dict, rs: dict[str, dict]) -> dict:
    by_seed, ok = {}, True
    for seed in cfg["train"]["seeds"]:
        r = {m["arm"]: (n, m) for n, m in rs.items() if m["seed"] == seed}
        fps = {a: tuple(pd.read_csv(cfg["paths"]["results"] / "runs" / n / "train_log.csv")["first_batch_fp"])
               for a, (n, _) in r.items()}
        res = {"arms": sorted(r),
               "body_identical": len({m["init_fingerprints"]["body"] for _, m in r.values()}) == 1,
               "B_C_heads_identical": ("B" in r and "C" in r
                                       and r["B"][1]["init_fingerprints"]["head"] == r["C"][1]["init_fingerprints"]["head"]),
               "first_batches_identical_all_epochs": len(set(fps.values())) == 1,
               "first_input_tensor_identical": len({m["first_batch"]["epoch1_batch0_input"] for _, m in r.values()}) == 1}
        ok &= all(v for k, v in res.items() if k != "arms") and sorted(r) == ["A", "B", "C"]
        by_seed[str(seed)] = res
    return {"all_paired": bool(ok), "by_seed": by_seed}


def reproducibility(cfg: dict, val: pd.DataFrame) -> dict:
    ref = pd.read_csv(REPO_ROOT / cfg["reference_results_dir"] / "metrics" / "probe_val.csv")
    rows, flag = [], cfg["decision"]["repro_flag_pp"]
    for arm in ("A", "B"):
        for e in (0, 10, 25, 50, 100):
            for budget in ("full", "10", "100"):
                def get(df):
                    r = df[(df["arm"] == arm) & (df["seed"] == 42) & (df["epoch"] == e)
                           & (df["budget"].astype(str) == budget)]
                    return float(r["macro_f1"].mean()) if len(r) else None
                a, b = get(ref), get(val)
                rows.append({"arm": arm, "epoch": e, "budget": budget, "pilot01": a, "pilot02": b,
                             "diff_pp": None if a is None or b is None else b - a})
    full = [r for r in rows if r["budget"] == "full" and r["diff_pp"] is not None]
    return {"rows": rows, "epoch0_identical": all(r["diff_pp"] == 0 for r in full if r["epoch"] == 0),
            "max_abs_full_diff_pp": max(abs(r["diff_pp"]) for r in full),
            "flagged": [r for r in full if abs(r["diff_pp"]) > flag], "flag_threshold_pp": flag,
            "note": "pilot 02 runs with deterministic algorithms; pilot 01 did not"}


def on_grid01(df: pd.DataFrame, cfg01: dict) -> pd.DataFrame:
    """Pilot 01's rules use its own checkpoint grid (0, 10, 25, 50, 100), unchanged."""
    return df[df["epoch"].isin(cfg01["train"]["checkpoint_epochs"])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["verdict", "test-check"])
    args = ap.parse_args()
    cfg = load_config(CONFIG)
    cfg01 = load_config(REPO_ROOT / "configs" / "pilot.yaml")
    rules_hash = hashlib.sha256(json.dumps(cfg["decision"], sort_keys=True).encode()).hexdigest()
    vpath = results_path(cfg, "decision", "validation_verdict.json")
    val = pd.read_csv(results_path(cfg, "metrics", "probe_val.csv"))

    if args.action == "verdict":
        if vpath.exists():
            raise SystemExit(f"{vpath} exists: the validation verdict is frozen")
        rs = runs(cfg)
        v = verdict(val, cfg, "val")
        v["pairing"] = pairing(cfg, rs)
        if not v["pairing"]["all_paired"]:
            v.update(verdict="INCONCLUSIVE", row=1, reason="pairing check failed")
        lo, hi = cfg["decision"]["aulc_epochs"]
        ep = sorted({e for e in cfg["train"]["checkpoint_epochs"] if lo <= e <= hi} | {cfg["eval"]["primary_epoch"]})
        v.update(locked=True, frozen_runs=sorted(rs), decision_rules_sha256=rules_hash,
                 test_plan={"epochs_by_run": {r: ep for r in rs}},
                 reproducibility_vs_pilot01=reproducibility(cfg, val),
                 pilot01_rules_on_three_seeds=d01.verdict(on_grid01(val, cfg01), cfg01, "val"),
                 provenance=provenance(cfg))
        write_json(vpath, v)
        show = {k: v[k] for k in ("verdict", "row", "reason")}
        show.update({k: v["evidence"].get(k) for k in ("delta_aulc_B", "delta_aulc_C", "B_minus_C",
                                                       "mean_delta_aulc_B", "mean_delta_aulc_C", "mean_B_minus_C")})
        print(json.dumps(show, indent=2, default=str))
        p1 = v["pilot01_rules_on_three_seeds"]
        print("pilot-01 rules on three seeds:", p1["verdict"], "-", p1["reason"])
        r = v["reproducibility_vs_pilot01"]
        print(f"reproducibility vs pilot 01: epoch 0 identical {r['epoch0_identical']}, "
              f"max |diff| {r['max_abs_full_diff_pp']:.3f} pp, flagged {len(r['flagged'])}")
        print("pairing:", v["pairing"]["all_paired"])
        return 0

    v = read_json(vpath)
    test = pd.read_csv(results_path(cfg, "metrics", "probe_test.csv"))
    res = check_on_test(v, test, cfg)
    p1 = v["pilot01_rules_on_three_seeds"]
    for k in ("efficiency_B", "efficiency_C", "delta_pp_by_seed", "B_minus_C_pp_by_seed", "untrained_A_by_seed"):
        p1["evidence"][k] = {int(s): x for s, x in p1["evidence"][k].items()}
    res["pilot01_rules_test_check"] = d01.check_on_test(p1, on_grid01(test, cfg01), cfg01)
    res["provenance"] = provenance(cfg)
    write_json(results_path(cfg, "decision", "test_check.json"), res)
    print(json.dumps({k: res[k] for k in ("validation_verdict", "test_mean_delta_aulc_B", "final_verdict",
                                          "downgrade_reasons")}, indent=2, default=str))
    print("pilot-01 rules, test check:", res["pilot01_rules_test_check"]["final_verdict"],
          res["pilot01_rules_test_check"]["downgrade_reasons"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
