"""One entry point for pilot 02 (docs/plans/02_efficiency.md); submits each step to SLURM and waits.

    python scripts/run_pilot02.py              # everything; completed stages are skipped
    python scripts/run_pilot02.py --dry-run

Needs pilot 01's data caches and spectral fit (scripts/run_pilot.py --until prep). Stages:
    checks    GPU   04 checks with configs/pilot02.yaml (input hashes, determinism, throughput)
    pretrain  GPU   05 one job per seed, arms in rotated order (42: A B C, 43: B C A, 44: C A B)
    verdict   CPU   06 val probes;  11 verdict (frozen; secondary: pairing, pilot-01 reproducibility and update)
    test      GPU   08 test embeddings;  CPU 06 test probes;  11 test-check
    report          10 GPU ledger;  12 report
GPU jobs run one at a time, on whichever GPU partition `sbatch --test-only` expects to start first, after a
budget check against the ledger.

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

CFG = "configs/pilot02.yaml"
STAGES = ["checks", "pretrain", "verdict", "test", "report"]


class Pilot02(rp.Pilot):
    def __init__(self, dry: bool, gpu_partition: str | None):
        super().__init__(dry, gpu_partition)
        self.cfg = load_config(CFG)
        self.R = self.cfg["paths"]["results"]

    def local(self, *args: str) -> None:
        super().local(*args, *(["--config", CFG] if args[0].split("/")[-1][:2] in ("06", "10") else []))

    def remaining_gpu_hours(self) -> float:
        self.local("scripts/10_gpu_ledger.py", "--quiet")
        return self.cfg["budget"]["gpu_hours"] if self.dry else read_json(self.R / "gpu_ledger.json")["gpu_hours_remaining"]

    def checks(self) -> None:
        if not (self.R / "checks" / "checks.json").exists():
            self.job("checks", "gpu", "scripts/04_checks.py", "--config", CFG, time="00:20:00")
        if not self.dry and not read_json(self.R / "checks" / "checks.json")["all_passed"]:
            raise SystemExit("pilot-02 checks failed: resolve (plan Section 4) before pretraining")

    def pretrain(self) -> None:
        for seed in self.cfg["train"]["seeds"]:
            arms = self.cfg["train"]["arm_order_by_seed"][seed]
            if all(self.done(a, seed) for a in arms):
                continue
            need, left = self.estimate_hours(len(arms)), self.remaining_gpu_hours()
            if need > left - rp.TEST_RESERVE_H:
                print(f"!! seed {seed} does not fit: {need:.2f} > {left:.2f} - reserve; stopping", flush=True)
                return
            self.job(f"pretrain-s{seed}-{''.join(arms)}", "gpu", "scripts/05_pretrain.py", "--config", CFG,
                     "--seed", str(seed), "--arms", *arms, time="00:40:00")

    def verdict(self) -> None:
        if (self.R / "decision" / "validation_verdict.json").exists():
            return
        self.job("probe-val", "cpu", "scripts/06_probe.py", "--config", CFG, "--split", "val")
        rp.Pilot.local(self, "scripts/11_decide_efficiency.py", "verdict")

    def test(self) -> None:
        if not (self.R / "decision" / "test_extraction.json").exists():
            self.job("extract-test", "gpu", "scripts/08_extract_test.py", "--config", CFG, time="00:15:00")
        if not (self.R / "decision" / "test_check.json").exists():
            self.job("probe-test", "cpu", "scripts/06_probe.py", "--config", CFG, "--split", "test")
            rp.Pilot.local(self, "scripts/11_decide_efficiency.py", "test-check")

    def report(self) -> None:
        self.local("scripts/10_gpu_ledger.py")
        rp.Pilot.local(self, "scripts/12_report_efficiency.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STAGES, default="checks")
    ap.add_argument("--until", choices=STAGES, default="report")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpu-partition", choices=["hpda2_compute_gpu", "hpda2_testgpu"], default=None)
    args = ap.parse_args()
    p = Pilot02(args.dry_run, args.gpu_partition)
    for st in STAGES[STAGES.index(args.start):STAGES.index(args.until) + 1]:
        print(f"\n##### stage {st}", flush=True)
        getattr(p, st)()
    return 0


if __name__ == "__main__":
    sys.exit(main())
