"""One entry point for pilot 03 (docs/plans/03_fixed_pc_targets.md); submits each step to SLURM and waits.

    python scripts/run_pilot03.py              # run or resume everything; completed stages are skipped
    python scripts/run_pilot03.py --dry-run    # print the job graph, submit nothing
    python scripts/run_pilot03.py --until pretrain

Needs pilot 01's data caches and spectral fit (scripts/run_pilot.py --until prep). Stages:
    checks    CPU   13 acceptance tests of the fixed targets on real training data (no GPU allocated)
    pretrain  GPU   05 one job per priority group, all three seeds: [A D2], [D1 D3], [D4 D5]
                    (seed-major, arm order rotated by seed); each run resumes from its latest.pt
    verdict   CPU   06 val probes; 15 decoder diagnostic (val, mask seed 303); 14 verdict (frozen, written once)
    test      GPU   08 test embeddings (epoch 100, every completed run); CPU 06 test probes; 14 test-check
    report          10 GPU ledger; 16 summary tables, figures, run manifest
GPU jobs run one at a time on whichever GPU partition `sbatch --test-only` expects to start first, after a
budget check against the ledger (1.5 GPU-hours, a reserve kept for the test extraction). A group that does
not fit is skipped and reported as unrun.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_pilot", REPO / "scripts" / "run_pilot.py")
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)
from eo_pca_mae.config import load_config, read_json  # noqa: E402

CFG = "configs/pilot03.yaml"
STAGES = ["checks", "pretrain", "verdict", "test", "report"]
RUN_SECONDS_FALLBACK = 155.0   # pilot 02 A: ~135 s training + extraction/warm-up, per 100-epoch run
JOB_OVERHEAD_S = 180.0


class Pilot03(rp.Pilot):
    def __init__(self, dry: bool, gpu_partition: str | None):
        super().__init__(dry, gpu_partition)
        self.cfg = load_config(CFG)
        self.R = self.cfg["paths"]["results"]

    def local(self, *args: str) -> None:
        super().local(*args, *(["--config", CFG] if args[0].split("/")[-1][:2] in ("10",) else []))

    def remaining_gpu_hours(self) -> float:
        self.local("scripts/10_gpu_ledger.py", "--quiet")
        return self.cfg["budget"]["gpu_hours"] if self.dry else read_json(self.R / "gpu_ledger.json")["gpu_hours_remaining"]

    def estimate_hours(self, n_runs: int) -> float:
        """Measured per-run GPU seconds of completed pilot-03 runs if any, else pilot 02's; x SAFETY."""
        secs = [m["train_time_s"] + m["extract_seconds"] + m.get("untimed_warmup_s", 0.0)
                for m in (read_json(p) for p in (self.R / "runs").glob("*/run_meta.json")) if m.get("complete")]
        per_run = max(secs) if secs else RUN_SECONDS_FALLBACK
        return rp.SAFETY * (n_runs * per_run + JOB_OVERHEAD_S) / 3600

    def checks(self) -> None:
        if not (self.R / "checks" / "checks.json").exists():
            self.job("checks", "cpu", "scripts/13_checks_p03.py", "--config", CFG, time="00:30:00")
        if not self.dry and not read_json(self.R / "checks" / "checks.json")["all_passed"]:
            raise SystemExit("pilot-03 acceptance tests failed: resolve before allocating a GPU")

    def pretrain(self) -> None:
        seeds = self.cfg["train"]["seeds"]
        for group in self.cfg["train"]["job_groups"]:
            todo = [(s, a) for s in seeds for a in group if not self.done(a, s)]
            if not todo:
                continue
            need, left = self.estimate_hours(len(todo)), self.remaining_gpu_hours()
            if need > left - rp.TEST_RESERVE_H:
                print(f"!! group {group} unrun: estimated {need:.2f} GPU-h > remaining {left:.2f} - reserve",
                      flush=True)
                continue
            todo_seeds = sorted({s for s, _ in todo})
            self.job(f"pretrain-{''.join(group)}", "gpu", "scripts/05_pretrain.py", "--config", CFG,
                     "--seed", *map(str, todo_seeds), "--arms", *group, time="00:50:00")

    def verdict(self) -> None:
        if (self.R / "decision" / "validation_verdict.json").exists():
            return
        self.job("probe-val", "cpu", "scripts/06_probe.py", "--config", CFG, "--split", "val")
        if not (self.R / "diagnostic" / "decoder_diagnostic.json").exists():
            self.job("decoder-diag", "cpu", "scripts/15_decoder_diag.py", "--config", CFG, time="01:00:00")
        rp.Pilot.local(self, "scripts/14_decide_p03.py", "verdict")

    def test(self) -> None:
        if not (self.R / "decision" / "test_extraction.json").exists():
            self.job("extract-test", "gpu", "scripts/08_extract_test.py", "--config", CFG, time="00:15:00")
        if not (self.R / "decision" / "test_check.json").exists():
            self.job("probe-test", "cpu", "scripts/06_probe.py", "--config", CFG, "--split", "test")
            rp.Pilot.local(self, "scripts/14_decide_p03.py", "test-check")

    def report(self) -> None:
        self.local("scripts/10_gpu_ledger.py")
        rp.Pilot.local(self, "scripts/16_report_p03.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STAGES, default="checks")
    ap.add_argument("--until", choices=STAGES, default="report")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpu-partition", choices=["hpda2_compute_gpu", "hpda2_testgpu"], default=None)
    args = ap.parse_args()
    p = Pilot03(args.dry_run, args.gpu_partition)
    for st in STAGES[STAGES.index(args.start):STAGES.index(args.until) + 1]:
        print(f"\n##### stage {st}", flush=True)
        getattr(p, st)()
    return 0


if __name__ == "__main__":
    sys.exit(main())
