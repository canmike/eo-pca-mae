"""GPU-hour ledger of the pilot from SLURM accounting (login node).

    python -I scripts/10_gpu_ledger.py [--quiet]

Every allocation of a job named p01-* (configs/pilot.yaml job_prefix) counts, whatever its state (failed,
cancelled, smoke and test jobs included), as elapsed allocation time x allocated GPUs. The pre-pilot environment
check (env-check) is listed and counted too, to be conservative. CPU-only jobs are listed with 0 GPU-hours. The
GPU model and UUID come from the job log (nvidia-smi line). Writes results/01_pilot/gpu_ledger.{csv,json}.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

import pandas as pd

from eo_pca_mae.config import REPO_ROOT, add_config_arg, load_config, results_path, write_json

START = "2026-12-15"


def ledger(cfg: dict) -> pd.DataFrame:
    fmt = "JobID,JobName%40,Partition%25,State%20,Start,End,ElapsedRaw,AllocTRES%80,NodeList%30"
    out = subprocess.run(["sacct", "--clusters=hpda2", "-X", "-n", "-P", "-S", START, f"--format={fmt}"],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        f = line.split("|")
        if len(f) < 9:
            continue
        jid, name, part, state, start, end, el, tres, nodes = f[:9]
        if not (name.startswith(cfg["job_prefix"]) or (name == "env-check" and cfg["job_prefix"] == "p01-")):
            continue
        m = re.search(r"gres/gpu=(\d+)", tres)
        ngpu = int(m.group(1)) if m else 0
        gpu = ""
        logs = list((REPO_ROOT / "logs").glob(f"*-{jid}*.out"))
        if logs and ngpu:
            for ln in logs[0].read_text(errors="replace").splitlines()[:6]:
                if "NVIDIA" in ln or "GPU-" in ln:
                    gpu = ln.strip()
                    break
        rows.append({"job_id": jid, "name": name, "partition": part, "state": state.split()[0], "start": start,
                     "end": end, "elapsed_s": int(el or 0), "gpus": ngpu,
                     "gpu_hours": int(el or 0) * ngpu / 3600, "node": nodes, "gpu_device": gpu,
                     "phase": "setup (pre-pilot)" if name == "env-check" else "pilot"})
    return pd.DataFrame(rows).sort_values("job_id") if rows else pd.DataFrame(
        columns=["job_id", "name", "partition", "state", "elapsed_s", "gpus", "gpu_hours"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    add_config_arg(ap)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = ledger(cfg)
    df.to_csv(results_path(cfg, "gpu_ledger.csv"), index=False)
    total = float(df["gpu_hours"].sum())
    budget = cfg["budget"]["gpu_hours"]
    write_json(results_path(cfg, "gpu_ledger.json"),
               {"gpu_hours_used": total, "gpu_hours_budget": budget, "gpu_hours_remaining": budget - total,
                "n_gpu_jobs": int((df["gpus"] > 0).sum()), "note": "allocation time x GPUs from sacct; "
                "includes failed, cancelled and test jobs and the pre-pilot env-check"})
    if not args.quiet:
        g = df[df["gpus"] > 0]
        print(g[["job_id", "name", "partition", "state", "elapsed_s", "gpu_hours", "node"]].to_string(index=False))
    print(f"GPU-hours used {total:.3f} of {budget} (remaining {budget - total:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
