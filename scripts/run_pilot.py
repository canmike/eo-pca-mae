"""One entry point for the staged pilot (docs/plans/01_pilot.md): submits each step to SLURM and waits.

    python scripts/run_pilot.py                 # everything, in order; completed stages are skipped
    python scripts/run_pilot.py --until screen  # stop after a stage
    python scripts/run_pilot.py --dry-run       # print what would run

Run on a login node after `source jobs/env.sh`, ideally inside tmux/screen (it waits on jobs). Stages:
    prep      CPU   01 data + manifests -> 02 spectral fit -> 03 diagnostic
    checks    GPU   04 required checks + throughput benchmark (test partition)
    screen    GPU   05 A and B at seed 42;  CPU 06 val probes;  07 screen
    followup  GPU   runs triggered by the spend order (C 42; A/B 43; A/B 44; C 43+44), budget permitting
    d         GPU   D at the paired seeds, only if all triggered runs are complete and it fits the budget
    verdict   CPU   06 val probes;  07 verdict (frozen run list + validation verdict, written once)
    test      GPU   08 test embeddings;  CPU 06 test probes;  07 test-check
    report          10 GPU ledger;  09 summary tables and figures
GPU jobs run one at a time. Before each GPU job the ledger (sacct) is compared with the budget, keeping a
reserve for the final test extraction; a run that does not fit is skipped and reported. GPU jobs (all well under
the test partition's 2 h limit) go to whichever of hpda2_compute_gpu / hpda2_testgpu `sbatch --test-only`
expects to start first (same A100-SXM4-80GB hardware); pass --gpu-partition to force one.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from eo_pca_mae.config import load_config, read_json  # noqa: E402

STAGES = ["prep", "checks", "screen", "followup", "d", "verdict", "test", "report"]
TEST_RESERVE_H = 0.1   # GPU-hours kept back for the final test extraction
SAFETY = 2.0           # multiply benchmark-based job estimates by this before comparing with the budget


class Pilot:
    def __init__(self, dry: bool, gpu_partition: str | None = None):
        self.dry = dry
        self.gpu_partition = gpu_partition
        self.cfg = load_config()
        self.R = self.cfg["paths"]["results"]

    # ----- helpers -----
    def sh(self, cmd: list[str]) -> str:
        print("+", " ".join(cmd), flush=True)
        if self.dry:
            return ""
        return subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True).stdout

    def local(self, *args: str) -> None:
        print("+ python -I", " ".join(args), flush=True)
        if not self.dry:
            subprocess.run([sys.executable, "-I", *args], cwd=REPO, check=True)

    def best_gpu_partition(self, time: str, script: str, *args: str) -> str:
        """Partition with the earliest `sbatch --test-only` start estimate (nothing is submitted)."""
        if self.gpu_partition:
            return self.gpu_partition
        best, best_start = "hpda2_compute_gpu", "9999"
        for part in ("hpda2_compute_gpu", "hpda2_testgpu"):
            r = subprocess.run(["sbatch", "--test-only", f"--time={time}", f"--partition={part}", "jobs/gpu.sbatch",
                                script, *args], cwd=REPO, capture_output=True, text=True)
            m = re.search(r"to start at (\S+)", r.stdout + r.stderr)
            print(f"   {part}: estimated start {m.group(1) if m else 'unknown'}", flush=True)
            if m and m.group(1) < best_start:
                best, best_start = part, m.group(1)
        return best

    def job(self, name: str, kind: str, script: str, *args: str, time: str | None = None,
            partition: str | None = None) -> None:
        if kind == "gpu" and partition is None and not self.dry:
            partition = self.best_gpu_partition(time or "00:45:00", script, *args)
        opts = [f"--job-name={self.cfg['job_prefix']}{name}", "--wait"]
        if time:
            opts.append(f"--time={time}")
        if partition:
            opts.append(f"--partition={partition}")
        print(f"== submitting {name} (waits for completion)", flush=True)
        out = self.sh(["jobs/submit.sh", *opts, f"jobs/{kind}.sbatch", script, *args])
        if out:
            print(f"== {name} finished: job {out.strip()}", flush=True)

    def remaining_gpu_hours(self) -> float:
        self.local("scripts/10_gpu_ledger.py", "--quiet")
        if self.dry:
            return self.cfg["budget"]["gpu_hours"]
        return read_json(self.R / "gpu_ledger.json")["gpu_hours_remaining"]

    def estimate_hours(self, n_runs: int) -> float:
        b = read_json(self.R / "checks" / "benchmark.json")["estimate"]
        per_run = max(b["per_arm_seconds_estimate"].values())
        return SAFETY * (n_runs * per_run + b["job_overhead_seconds_estimate"]) / 3600

    def done(self, arm: str, seed: int) -> bool:
        p = self.R / "runs" / f"{arm}_s{seed}" / "run_meta.json"
        return p.exists() and read_json(p).get("complete", False)

    def pretrain(self, seeds: list[int], arms: list[str]) -> bool:
        todo = [(s, a) for s in seeds for a in arms if not self.done(a, s)]
        if not todo:
            return True
        need, left = self.estimate_hours(len(todo)), self.remaining_gpu_hours()
        if need > left - TEST_RESERVE_H:
            print(f"!! skipping {todo}: estimated {need:.2f} GPU-h > remaining {left:.2f} - reserve", flush=True)
            return False
        minutes = max(20, int(60 * need) + 10)
        self.job(f"pretrain-s{'-'.join(map(str, seeds))}-{''.join(arms)}", "gpu", "scripts/05_pretrain.py",
                 "--seed", *map(str, seeds), "--arms", *arms, time=f"00:{minutes:02d}:00" if minutes < 60
                 else f"{minutes // 60:02d}:{minutes % 60:02d}:00")
        return True

    # ----- stages -----
    def prep(self) -> None:
        if not (self.R / "data" / "integrity.json").exists():
            self.job("prep", "cpu", "scripts/01_prepare_data.py", "--workers", "24")
        if not (self.R / "spectral" / "spectral_fit.json").exists():
            self.job("spectral", "cpu", "scripts/02_fit_spectral.py")
        if not (self.R / "diagnostic" / "diagnostic.csv").exists():
            self.job("diagnostic", "cpu", "scripts/03_diagnostic.py")

    def checks(self) -> None:
        if not (self.R / "checks" / "benchmark.json").exists():
            self.job("checks", "gpu", "scripts/04_checks.py", time="00:20:00", partition="hpda2_testgpu")
        if not self.dry and not read_json(self.R / "checks" / "checks.json")["all_passed"]:
            raise SystemExit("required checks failed: fix before any pretraining")

    def screen(self) -> None:
        self.pretrain([42], ["A", "B"])
        if not (self.R / "decision" / "screen_s42.json").exists():
            self.job("probe-val", "cpu", "scripts/06_probe.py", "--split", "val")
            self.local("scripts/07_decide.py", "screen")

    def followup(self) -> None:
        if self.dry and not (self.R / "decision" / "screen_s42.json").exists():
            print("(dry run: follow-up runs depend on the screen)")
            return
        s = read_json(self.R / "decision" / "screen_s42.json")
        print(f"screen status: {s['status']}", flush=True)
        if s["status"] != "B_qualified_for_C":
            return
        # Spend order step 3, complete pairs before C repeats.
        for seeds, arms in (([42], ["C"]), ([43], ["A", "B"]), ([44], ["A", "B"]), ([43, 44], ["C"])):
            self.pretrain(seeds, arms)

    def d(self) -> None:
        if self.dry and not (self.R / "decision" / "screen_s42.json").exists():
            return
        s = read_json(self.R / "decision" / "screen_s42.json")
        if s["status"] != "B_qualified_for_C":
            print("D not run: the spend order stopped after the paired screen", flush=True)
            return
        triggered = [tuple(x) for x in s["next_runs"]]
        if not all(self.done(a, sd) for a, sd in triggered):
            print("D not run: triggered primary runs/repeats incomplete", flush=True)
            return
        seeds = [sd for sd in self.cfg["train"]["seeds"] if self.done("A", sd) and self.done("B", sd)]
        self.pretrain(seeds, ["D"])

    def verdict(self) -> None:
        if (self.R / "decision" / "validation_verdict.json").exists():
            return
        self.job("probe-val", "cpu", "scripts/06_probe.py", "--split", "val")
        self.local("scripts/07_decide.py", "verdict")

    def test(self) -> None:
        if not (self.R / "decision" / "test_extraction.json").exists():
            self.job("extract-test", "gpu", "scripts/08_extract_test.py", time="00:15:00")
        if not (self.R / "decision" / "test_check.json").exists():
            self.job("probe-test", "cpu", "scripts/06_probe.py", "--split", "test")
            self.local("scripts/07_decide.py", "test-check")

    def report(self) -> None:
        self.local("scripts/10_gpu_ledger.py")
        self.local("scripts/09_report.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STAGES, default="prep")
    ap.add_argument("--until", choices=STAGES, default="report")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpu-partition", choices=["hpda2_compute_gpu", "hpda2_testgpu"], default=None)
    args = ap.parse_args()
    p = Pilot(args.dry_run, args.gpu_partition)
    for st in STAGES[STAGES.index(args.start):STAGES.index(args.until) + 1]:
        print(f"\n##### stage {st}", flush=True)
        getattr(p, st)()
    return 0


if __name__ == "__main__":
    sys.exit(main())
