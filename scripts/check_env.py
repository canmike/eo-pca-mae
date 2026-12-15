"""Check the environment: package versions, GPU, GDAL drivers and internet access.

Usage:
    python scripts/check_env.py           # on a login node (the GPU part is skipped)
    sbatch jobs/env_check.sbatch          # on a GPU node

Exits with an error if a GPU job (SLURM_JOB_ID set) sees no CUDA device. Internet checks only
report what is reachable; nothing is downloaded.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
import os
import platform
import socket
import sys
import time
from importlib.metadata import version

import requests

PACKAGES = ["torch", "torchvision", "timm", "terratorch", "torchgeo", "lightning", "scikit-learn", "numpy", "pandas", "pyarrow", "rasterio"]
URLS = {  # what later steps need to reach
    "PyPI (uv sync)": "https://pypi.org/simple/",
    "Hugging Face (datasets, weights)": "https://huggingface.co",
    "Zenodo": "https://zenodo.org",
}


def main() -> int:
    print(f"host {socket.gethostname()} | Python {platform.python_version()} | SLURM job {os.environ.get('SLURM_JOB_ID', '-')}"
          f" | CUDA_VISIBLE_DEVICES {os.environ.get('CUDA_VISIBLE_DEVICES', '-')}")
    print("packages:", ", ".join(f"{p} {version(p)}" for p in PACKAGES))

    import rasterio
    with rasterio.Env() as env:
        drivers = env.drivers()
    print(f"GDAL {rasterio.__gdal_version__} (JPEG2000 driver: {'JP2OpenJPEG' in drivers})")

    import torch
    print(f"torch CUDA runtime {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()} | "
          f"CUDA available {torch.cuda.is_available()} | devices {torch.cuda.device_count()}")
    ok = True
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {p.name}, {p.total_memory / 2**30:.0f} GiB, compute capability {p.major}.{p.minor}")
        a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        c = a @ a  # warm-up: CUDA and cuBLAS start-up are not timed
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(10):
            c = a @ a
        torch.cuda.synchronize()
        tflops = 10 * 2 * 8192**3 / (time.time() - t) / 1e12
        print(f"bf16 matmul 8192^2: {tflops:.0f} TFLOP/s, finite: {bool(torch.isfinite(c).all())}")
    elif os.environ.get("SLURM_JOB_ID"):
        print("ERROR: no CUDA device in a SLURM job")
        ok = False

    import timm
    m = timm.create_model("vit_base_patch16_224", pretrained=False, in_chans=12, num_classes=0)
    print(f"timm: ViT-B/16 with 12 input bands builds ({sum(p.numel() for p in m.parameters()) / 1e6:.0f} M params)")

    for name, url in URLS.items():
        try:
            r = requests.get(url, timeout=10, stream=True)
            res = f"reachable (HTTP {r.status_code})"
            r.close()
        except requests.RequestException as e:
            res = f"NOT reachable ({type(e).__name__})"
        print(f"internet: {name}: {res}")
    print("python executable:", sys.executable)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
