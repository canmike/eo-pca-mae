"""Pilot configuration: read configs/*.yaml, resolve data paths, and record provenance with every output.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_CONFIG = REPO_ROOT / "configs" / "pilot.yaml"
DATA_CONFIG = REPO_ROOT / "configs" / "data.yaml"
PACKAGES = ["torch", "numpy", "scikit-learn", "torchgeo", "timm", "rasterio", "pandas", "pyyaml", "matplotlib"]


def _merge(base: dict, over: dict) -> dict:
    """Deep merge; a value of null deletes the key, a mapping with `_replace: true` replaces instead of merging."""
    out = dict(base)
    for k, v in over.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: vv for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _read(path: Path) -> dict[str, Any]:
    """YAML config; a top-level `base:` (repo-relative path) is loaded first and deep-merged under it."""
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        base = _read(REPO_ROOT / cfg["base"])
        cfg = _merge(base, {k: v for k, v in cfg.items() if k != "base"})
    return cfg


def add_config_arg(ap) -> None:
    ap.add_argument("--config", default=str(PILOT_CONFIG.relative_to(REPO_ROOT)),
                    help="pilot config (default configs/pilot.yaml = pilot 01; configs/pilot02.yaml = pilot 02)")


def load_config(path: str | Path = PILOT_CONFIG, data_root: str | Path | None = None) -> dict[str, Any]:
    """Pilot settings plus resolved paths (`cfg["paths"]`). `data_root` overrides configs/data.yaml."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    cfg = _read(path)
    cfg["config_file"] = str(path.relative_to(REPO_ROOT))
    raw = yaml.safe_load(DATA_CONFIG.read_text())
    root = Path(os.path.expandvars(str(data_root or raw["data_root"])))
    if "$" in str(root):
        raise ValueError(f"unexpanded variable in data_root: {root} (is SCRATCH_DLR set?)")
    results = REPO_ROOT / cfg["results_dir"]
    cfg["paths"] = {
        "data_root": root,
        "eurosat_root": root / "eurosat",
        "cache_dir": root / "cache",
        "runs_dir": root / "runs" / cfg["runs_subdir"] if cfg.get("runs_subdir") else root / "runs",
        "results": results,
    }
    return cfg


def results_path(cfg: dict, *parts: str) -> Path:
    p = cfg["paths"]["results"].joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _head_from_files() -> str:
    """Commit of HEAD read from .git directly (compute nodes have no git binary)."""
    git = REPO_ROOT / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if (git / ref).exists():
            return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return ""


def git_revision() -> dict[str, Any]:
    """HEAD commit and dirty state. Order: git binary (login nodes); EOPM_GIT_* exported by the submitting shell
    (jobs/submit.sh, scripts/run_pilot.py); else HEAD read from .git with the dirty state unknown."""
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    commit = run("rev-parse", "HEAD")
    if commit is not None:
        status = run("status", "--porcelain", "--untracked-files=no") or ""
        return {"commit": commit, "dirty": bool(status), "dirty_files": status.splitlines(), "source": "git"}
    if os.environ.get("EOPM_GIT_COMMIT"):
        files = [f for f in os.environ.get("EOPM_GIT_DIRTY_FILES", "").split(";") if f]
        return {"commit": os.environ["EOPM_GIT_COMMIT"], "dirty": bool(files), "dirty_files": files,
                "source": "submit environment", "head_at_runtime": _head_from_files()}
    return {"commit": _head_from_files(), "dirty": None, "dirty_files": [], "source": ".git files"}


def package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except Exception:  # noqa: BLE001 - optional package
            out[p] = "missing"
    return out


def device_info() -> dict[str, Any]:
    info: dict[str, Any] = {"host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                            "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
                            "cpus": len(os.sched_getaffinity(0))}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=p.name, gpu_memory_gib=round(p.total_memory / 2**30, 1),
                        cuda_runtime=torch.version.cuda, bf16=torch.cuda.is_bf16_supported())
    except ImportError:
        pass
    return info


def provenance(cfg: dict | None = None, **extra: Any) -> dict[str, Any]:
    """What produced an output: time, git revision, packages, device, and the resolved config."""
    out: dict[str, Any] = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": sys.argv,
                           "git": git_revision(), "packages": package_versions(), "device": device_info()}
    if cfg is not None:
        out["config"] = jsonable(cfg)
    out.update(extra)
    return out


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=2) + "\n")
    tmp.replace(path)
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode() + str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()
