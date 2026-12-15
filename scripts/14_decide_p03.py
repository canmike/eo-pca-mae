"""Pilot 03 decisions (docs/plans/03_fixed_pc_targets.md, Sections 6-7), login node, seconds.

    python -I scripts/14_decide_p03.py verdict      # freeze the validation verdict, checkpoint list, test plan
    python -I scripts/14_decide_p03.py test-check   # after test probes: downgrade-only geographic check

`verdict` refuses to overwrite an existing verdict and records: validity (pairing, informative baseline, probe
convergence, no test embeddings yet), the paired D2 - A result and verdict, exploratory masks vs A and D5 - D3,
few-shot and accuracy differences, the fresh-A reproducibility check against pilot 02, the exact epoch-100
checkpoint list (sha256) and hashes of the resolved config and decision rules. The test plan is epoch 100 of
every completed run.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import pandas as pd

from eo_pca_mae.config import (REPO_ROOT, add_config_arg, jsonable, load_config, provenance, read_json,
                               results_path, sha256_file, write_json)
from eo_pca_mae.fixed_pc import is_candidate, primary_verdict, summarize, test_check
from eo_pca_mae.train import ckpt_path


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
        if not r:
            continue
        fps = {a: tuple(pd.read_csv(cfg["paths"]["results"] / "runs" / n / "train_log.csv")["first_batch_fp"])
               for a, (n, _) in r.items()}
        res = {"arms": sorted(r),
               "full_init_identical": len({m["init_fingerprints"].get("full") for _, m in r.values()}) == 1,
               "body_init_identical": len({m["init_fingerprints"]["body"] for _, m in r.values()}) == 1,
               "head_init_identical": len({m["init_fingerprints"]["head"] for _, m in r.values()}) == 1,
               "first_batches_identical_all_epochs": len(set(fps.values())) == 1,
               "first_input_tensor_identical": len({m["first_batch"]["epoch1_batch0_input"] for _, m in r.values()}) == 1,
               "trainable_params": sorted({m["trainable_params"] for _, m in r.values()}),
               "deterministic": all(m["determinism"]["deterministic_algorithms"] for _, m in r.values())}
        ok &= all(v for k, v in res.items() if k not in ("arms", "trainable_params")) and len(res["trainable_params"]) == 1
        by_seed[str(seed)] = res
    return {"all_paired": bool(ok), "by_seed": by_seed}


def scores(df: pd.DataFrame, epoch: int) -> dict:
    """{arm: {seed: {full, accuracy, 10, 100}}} at one epoch; few-shot averaged over the five draws per seed."""
    d = df[df["epoch"] == epoch]
    out: dict = {}
    for (arm, seed), g in d.groupby(["arm", "seed"]):
        full = g[g["budget"].astype(str) == "full"]
        out.setdefault(arm, {})[int(seed)] = {
            "full": float(full["macro_f1"].iloc[0]), "accuracy": float(full["accuracy"].iloc[0]),
            **{k: float(g[g["budget"].astype(str) == k]["macro_f1"].mean()) for k in ("10", "100")}}
    return out


def paired(sc: dict, arm: str, base: str, key: str = "full") -> dict[int, float]:
    if arm not in sc or base not in sc:
        return {}
    return {s: sc[arm][s][key] - sc[base][s][key] for s in sorted(set(sc[arm]) & set(sc[base]))}


def contrasts(sc: dict, cfg: dict) -> dict:
    base = cfg["decision"]["baseline_arm"]
    out = {}
    for arm in cfg["arms"]:
        if arm == base:
            continue
        out[f"{arm}-{base}"] = {k: summarize(paired(sc, arm, base, k)) for k in ("full", "accuracy", "10", "100")}
    out["D5-D3"] = {k: summarize(paired(sc, "D5", "D3", k)) for k in ("full", "accuracy", "10", "100")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["verdict", "test-check"])
    add_config_arg(ap)
    ap.set_defaults(config="configs/pilot03.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dc = cfg["decision"]
    E, base, prim = dc["epoch"], dc["baseline_arm"], dc["primary_arm"]
    rules_hash = hashlib.sha256(json.dumps(dc, sort_keys=True).encode()).hexdigest()
    cfg_hash = hashlib.sha256(json.dumps(jsonable({k: v for k, v in cfg.items() if k != "paths"}),
                                         sort_keys=True).encode()).hexdigest()
    vpath = results_path(cfg, "decision", "validation_verdict.json")

    if args.action == "verdict":
        if vpath.exists():
            raise SystemExit(f"{vpath} exists: the validation verdict is frozen")
        rs = runs(cfg)
        val = pd.read_csv(results_path(cfg, "metrics", "probe_val.csv"))
        meta = read_json(results_path(cfg, "metrics", "probe_val_meta.json"))
        sc, sc0 = scores(val, E), scores(val, 0)
        pair = pairing(cfg, rs)
        test_emb = [f"{n}/e{e:03d}" for n, m in rs.items() for e in m["checkpoint_epochs"]
                    if (cfg["paths"]["runs_dir"] / n / "emb" / f"e{e:03d}_test.npy").exists()]
        baseline_ok = {s: sc[base][s]["full"] > sc0[base][s]["full"] for s in sc.get(base, {})}
        d_primary = paired(sc, prim, base)
        valid = {"pairing": pair["all_paired"], "baseline_beats_untrained": all(baseline_ok.values()),
                 "probes_converged": len(meta["non_converged"]) == 0, "no_test_embeddings_yet": not test_emb,
                 "three_primary_pairs": len(d_primary) == 3}
        pv = primary_verdict(d_primary, all(valid.values()), dc)
        cand = {a: is_candidate(paired(sc, a, base), dc) for a in cfg["arms"] if a not in (base, prim)}
        # Reproducibility: fresh A vs pilot 02's A (deterministic runs, same seeds), all shared epochs.
        p02 = pd.read_csv(REPO_ROOT / cfg["pilot02_results_dir"] / "metrics" / "probe_val.csv")
        rep_rows = []
        for s in cfg["train"]["seeds"]:
            for e in cfg["train"]["checkpoint_epochs"]:
                for b in ("full", "10", "100"):
                    def get(df):
                        r = df[(df["arm"] == base) & (df["seed"] == s) & (df["epoch"] == e)
                               & (df["budget"].astype(str) == b)]
                        return float(r["macro_f1"].mean()) if len(r) else None
                    x, y = get(p02), get(val)
                    rep_rows.append({"seed": s, "epoch": e, "budget": b, "pilot02": x, "pilot03": y,
                                     "diff_pp": None if x is None or y is None else y - x})
        emb_same = {}
        for s in cfg["train"]["seeds"]:
            n = f"{base}_s{s}"
            p02m = REPO_ROOT / cfg["pilot02_results_dir"] / "runs" / n / "run_meta.json"
            if n in rs and p02m.exists():
                h2 = read_json(p02m)["embedding_sha256"]
                emb_same[n] = {k: h2.get(k) == v for k, v in rs[n]["embedding_sha256"].items()}
        full_rows = [r for r in rep_rows if r["budget"] == "full" and r["diff_pp"] is not None]
        repro = {"rows": rep_rows, "embeddings_bit_identical_to_pilot02": emb_same,
                 "max_abs_full_diff_pp": max((abs(r["diff_pp"]) for r in full_rows), default=None),
                 "flagged": [r for r in full_rows if r["epoch"] == E and abs(r["diff_pp"]) > dc["repro_flag_pp"]],
                 "memo_reference_e100": dc["pilot02_A_val_f1"]}
        ckpts = {n: {"path": str(ckpt_path(cfg["paths"]["runs_dir"] / n, E)),
                     "sha256": sha256_file(ckpt_path(cfg["paths"]["runs_dir"] / n, E))} for n in rs}
        v = {"verdict": pv["verdict"], "reason": pv["reason"], "primary": {"contrast": f"{prim}-{base}", **pv},
             "validity": valid, "baseline_beats_untrained_by_seed": baseline_ok, "test_embeddings_found": test_emb,
             "scores_epoch100": sc, "scores_epoch0": sc0, "contrasts": contrasts(sc, cfg),
             "exploratory_candidates": cand, "pairing": pair, "reproducibility_vs_pilot02": repro,
             "locked": True, "frozen_runs": sorted(rs), "checkpoints": ckpts, "config_sha256": cfg_hash,
             "decision_rules_sha256": rules_hash, "test_plan": {"epochs_by_run": {r: [E] for r in rs}},
             "unrun": [f"{a}_s{s}" for a in cfg["arms"] for s in cfg["train"]["seeds"] if f"{a}_s{s}" not in rs],
             "provenance": provenance(cfg)}
        write_json(vpath, v)
        print(json.dumps({k: v[k] for k in ("verdict", "reason", "validity", "exploratory_candidates", "unrun")},
                         indent=2, default=str))
        print(f"D2 - A (pp): {pv['by_seed']} mean {pv['mean']:+.3f} sd {pv['sd']:.3f}")
        for k, c in v["contrasts"].items():
            print(f"  {k:7s} full {c['full']['by_seed']} mean {c['full']['mean']:+.3f}")
        print(f"fresh A vs pilot 02: max |diff| {repro['max_abs_full_diff_pp']} pp; embeddings identical "
              f"{ {n: all(x.values()) for n, x in emb_same.items()} }")
        return 0

    v = read_json(vpath)
    test = pd.read_csv(results_path(cfg, "metrics", "probe_test.csv"))
    sc = scores(test, E)
    d = paired(sc, prim, base)
    res = {"primary": test_check(v["verdict"], d, dc), "scores_epoch100": sc, "contrasts": contrasts(sc, cfg),
           "validation_verdict_time": v["provenance"]["time_utc"], "provenance": provenance(cfg)}
    res["final_verdict"] = res["primary"]["final_verdict"]
    write_json(results_path(cfg, "decision", "test_check.json"), res)
    print(json.dumps({k: res["primary"][k] for k in ("by_seed", "mean", "validation_verdict", "final_verdict",
                                                     "reason")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
