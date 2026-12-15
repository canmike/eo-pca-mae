"""Step 7 (login node, seconds): apply the frozen Section 7 rules to validation metrics, then the test check.

    python -I scripts/07_decide.py screen        # after A/B at seed 42: which runs the spend order triggers
    python -I scripts/07_decide.py verdict       # freeze run list + validation verdict (required before test)
    python -I scripts/07_decide.py test-check    # after test probes: downgrade-only check

`verdict` writes results/01_pilot/decision/validation_verdict.json once (refuses to overwrite) with the frozen run
list and the test plan: final checkpoints of every completed run, epoch 0 (untrained), and, where B qualified on
the efficiency test, B's preselected first checkpoint reaching the target plus the same epoch for A and C.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import pandas as pd

from eo_pca_mae.config import load_config, provenance, read_json, results_path, write_json
from eo_pca_mae.decision import check_on_test, screen, verdict


def completed_runs(cfg: dict) -> dict[str, dict]:
    out = {}
    for p in sorted((cfg["paths"]["results"] / "runs").glob("*/run_meta.json")):
        m = read_json(p)
        if m.get("complete"):
            out[p.parent.name] = m
    return out


def pairing_check(cfg: dict, runs: dict[str, dict]) -> dict:
    """Within each seed: same shared-body init, same B/C head init, same first batch in every epoch."""
    out, ok = {}, True
    for seed in sorted({m["seed"] for m in runs.values()}):
        rs = {m["arm"]: (name, m) for name, m in runs.items() if m["seed"] == seed}
        bodies = {a: m["init_fingerprints"]["body"] for a, (_, m) in rs.items()}
        heads = {a: m["init_fingerprints"]["head"] for a, (_, m) in rs.items()}
        fps = {}
        for a, (name, _) in rs.items():
            log = pd.read_csv(cfg["paths"]["results"] / "runs" / name / "train_log.csv")
            fps[a] = tuple(log["first_batch_fp"])
        first_inputs = {a: m["first_batch"]["epoch1_batch0_input"] for a, (_, m) in rs.items()}
        res = {"body_identical": len(set(bodies.values())) == 1,
               "B_C_heads_identical": heads.get("B") == heads.get("C") if {"B", "C"} <= set(heads) else None,
               "first_batches_identical_all_epochs": len(set(fps.values())) == 1,
               "first_input_tensor_identical": len(set(first_inputs.values())) == 1,
               "arms": sorted(rs)}
        ok &= all(v for v in res.values() if isinstance(v, bool))
        out[str(seed)] = res
    return {"all_paired": bool(ok), "by_seed": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["screen", "verdict", "test-check"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = load_config()
    rules_hash = hashlib.sha256(json.dumps(cfg["decision"], sort_keys=True).encode()).hexdigest()
    val = pd.read_csv(results_path(cfg, "metrics", "probe_val.csv"))

    if args.action == "screen":
        s = screen(val, cfg, args.seed)
        s.update(pairing=pairing_check(cfg, completed_runs(cfg)), decision_rules_sha256=rules_hash,
                 provenance=provenance())
        if not s["pairing"]["all_paired"]:
            s.update(status="invalid_pairing", next_runs=[], note="pairing check failed: fix before deciding")
        write_json(results_path(cfg, "decision", f"screen_s{args.seed}.json"), s)
        print(json.dumps({k: v for k, v in s.items() if k != "provenance"}, indent=2, default=str))
        return 0

    vpath = results_path(cfg, "decision", "validation_verdict.json")
    if args.action == "verdict":
        if vpath.exists():
            raise SystemExit(f"{vpath} exists: the validation verdict is frozen")
        v = verdict(val, cfg, "val")
        runs = completed_runs(cfg)
        v["pairing"] = pairing_check(cfg, runs)
        if not v["pairing"]["all_paired"]:
            v.update(verdict="INCONCLUSIVE", rule=1, reason="pairing check failed (runs not validly paired)")
        final = cfg["eval"]["primary_epoch"]
        epochs_by_run = {r: {0, final} for r in runs}
        early = {}
        for s, e in v["evidence"]["efficiency_B"].items():
            if e and e["qualifies"]:
                early[s] = e["first_epoch_X"]
                for arm in ("A", "B", "C"):
                    if f"{arm}_s{s}" in epochs_by_run:
                        epochs_by_run[f"{arm}_s{s}"].add(e["first_epoch_X"])
        v.update(locked=True, frozen_runs=sorted(runs),
                 test_plan={"epochs_by_run": {r: sorted(e) for r, e in epochs_by_run.items()},
                            "preselected_early_B_epoch_by_seed": early},
                 decision_rules_sha256=rules_hash, provenance=provenance(cfg))
        write_json(vpath, v)
        print(json.dumps({k: v[k] for k in ("verdict", "rule", "reason", "provisional", "frozen_runs",
                                            "test_plan")}, indent=2, default=str))
        print(json.dumps(v["evidence"], indent=2, default=str))
        return 0

    v = read_json(vpath)
    # JSON turned integer seed keys into strings; restore them for the rule code.
    for k in ("efficiency_B", "efficiency_C", "delta_pp_by_seed", "B_minus_C_pp_by_seed", "untrained_A_by_seed"):
        v["evidence"][k] = {int(s): x for s, x in v["evidence"][k].items()}
    test = pd.read_csv(results_path(cfg, "metrics", "probe_test.csv"))
    res = check_on_test(v, test, cfg)
    res.update(provenance=provenance(cfg))
    write_json(results_path(cfg, "decision", "test_check.json"), res)
    print(json.dumps({k: x for k, x in res.items() if k != "provenance"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
