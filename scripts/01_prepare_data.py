"""Step 1 (CPU): resolve and verify EuroSAT-Spatial, cache the 10-band imagery, write manifests.

    python -I scripts/01_prepare_data.py [--workers 24] [--download]
    sbatch --job-name=p01-prep jobs/cpu.sbatch scripts/01_prepare_data.py --workers 24

Loads every split with torchgeo.datasets.EuroSATSpatial and the explicit band tuple from configs/pilot.yaml,
then independently re-reads every GeoTIFF with rasterio at the 1-based indices 2 3 4 5 6 7 8 13 11 12 and
requires exact equality (catches a wrong or doubled band selection). Checks archive/manifest hashes against the
loader's constants, manifest-to-file matching (.jpg entries vs .tif files, by stem), disjoint IDs, shape, dtype,
range and finiteness; computes channel statistics on training data only. Test data are checked for integrity
only. Writes:
    <data_root>/cache/<split>_{x.npy,y.npy,ids.txt}
    results/01_pilot/data/integrity.json, manifests/<split>.csv (ID, class, label, file SHA-256)
    results/01_pilot/data/fewshot.csv (nested 10/100-shot training subsets, sample seeds 101-105)

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from eo_pca_mae.config import load_config, provenance, results_path, sha256_array, sha256_file, write_json
from eo_pca_mae.data import cache_files, fewshot_indices


def direct_read(args: tuple[str, list[int]]) -> tuple[str, np.ndarray, int, str, str]:
    import rasterio
    path, idx = args
    data = Path(path).read_bytes()
    with rasterio.open(path) as r:
        count, dtype = r.count, r.dtypes[0]
        arr = r.read(indexes=idx)
    return hashlib.sha256(data).hexdigest(), arr, count, dtype, path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(24, len(os.sched_getaffinity(0))))
    ap.add_argument("--download", action="store_true", help="download missing files (login node / internet)")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_config(data_root=args.data_root)
    P = cfg["paths"]
    root, cache = P["eurosat_root"], P["cache_dir"]
    cache.mkdir(parents=True, exist_ok=True)
    bands, classes = cfg["data"]["bands"], cfg["data"]["classes"]
    one_based = cfg["data"]["raster_indices_one_based"]

    import torch
    from torchgeo.datasets import EuroSATSpatial

    torch.set_num_threads(1)
    report: dict = {"bands": bands, "classes": classes, "splits": {}}

    # 1. Archive and manifest hashes against the loader source (torchgeo also checks them when downloading).
    if args.download:
        for s in cfg["data"]["splits"]:
            EuroSATSpatial(root=str(root), split=s, bands=bands, download=True, checksum=True)
    hashes = {EuroSATSpatial.filename: (sha256_file(root / EuroSATSpatial.filename), EuroSATSpatial.sha256)}
    for s, fn in EuroSATSpatial.split_filenames.items():
        hashes[fn] = (sha256_file(root / fn), EuroSATSpatial.split_sha256s[s])
    report["file_hashes"] = {k: {"sha256": a, "expected": b, "match": a == b} for k, (a, b) in hashes.items()}
    if not all(v["match"] for v in report["file_hashes"].values()):
        print("ERROR: hash mismatch", report["file_hashes"])
        return 1
    print("archive and manifest hashes match the torchgeo loader constants")

    # 2. Band mapping: torchgeo's 0-based indices into all_band_names must equal the configured 1-based indices.
    tg_idx = [EuroSATSpatial.all_band_names.index(b) for b in bands]
    report["band_mapping"] = {"torchgeo_all_band_names": list(EuroSATSpatial.all_band_names),
                              "torchgeo_zero_based": tg_idx, "configured_one_based": one_based,
                              "match": [i + 1 for i in tg_idx] == one_based}
    if not report["band_mapping"]["match"]:
        print("ERROR: band mapping mismatch", report["band_mapping"])
        return 1

    all_ids: dict[str, set] = {}
    manifest_rows: dict[str, list] = {}
    for split in cfg["data"]["splits"]:
        t0 = time.time()
        ds = EuroSATSpatial(root=str(root), split=split, bands=bands, download=False, checksum=False)
        if list(ds.classes) != classes:
            print(f"ERROR: class order {ds.classes} != config {classes}")
            return 1
        entries = [ln.strip() for ln in (root / EuroSATSpatial.split_filenames[split]).read_text().splitlines()
                   if ln.strip()]
        stems_manifest = [Path(e).stem for e in entries]
        paths = [p for p, _ in ds.samples]
        stems_files = [Path(p).stem for p in paths]
        unmatched = sorted(set(stems_manifest) - set(stems_files))
        dup_manifest = len(stems_manifest) - len(set(stems_manifest))
        n = len(ds)
        # Loader pass (torchgeo band selection).
        loader = torch.utils.data.DataLoader(ds, batch_size=128, num_workers=args.workers, shuffle=False)
        x = np.empty((n, len(bands), 64, 64), dtype=np.uint16)
        y = np.empty(n, dtype=np.int64)
        i, finite, integer, lo, hi = 0, True, True, np.inf, -np.inf
        for batch in loader:
            img, lab = batch["image"].numpy(), batch["label"].numpy()
            if img.shape[1:] != (len(bands), 64, 64):
                print(f"ERROR: unexpected image shape {img.shape}")
                return 1
            finite &= bool(np.isfinite(img).all())
            integer &= bool((img == np.round(img)).all())
            lo, hi = min(lo, float(img.min())), max(hi, float(img.max()))
            x[i:i + len(img)] = img.astype(np.uint16)
            y[i:i + len(img)] = lab
            i += len(img)
        if not (finite and integer and lo >= 0 and hi <= 65535):
            print(f"ERROR: {split}: finite={finite} integer={integer} range=[{lo}, {hi}]")
            return 1
        # Independent pass: rasterio at the configured 1-based indices, exact equality with the loader.
        with Pool(args.workers) as pool:
            res = pool.map(direct_read, [(p, one_based) for p in paths], chunksize=64)
        mismatches = [k for k, r in enumerate(res) if not np.array_equal(r[1], x[k])]
        counts = {r[2] for r in res}
        dtypes = {r[3] for r in res}
        labels_from_dir = [classes.index(Path(p).parent.name) for p in paths]
        report["splits"][split] = {
            "manifest_entries": len(entries), "manifest_duplicates": dup_manifest, "matched_files": n,
            "unmatched_manifest_entries": unmatched, "excluded": len(unmatched),
            "class_support": {c: int((y == k).sum()) for k, c in enumerate(classes)},
            "labels_equal_parent_directory": bool(np.array_equal(y, labels_from_dir)),
            "raster_band_count": sorted(counts), "raster_dtype": sorted(dtypes),
            "loader_vs_rasterio_exact_mismatches": len(mismatches),
            "cache_shape": list(x.shape), "cache_dtype": str(x.dtype), "finite": finite, "integer_valued": integer,
            "min": lo, "max": hi, "ids_sha256": hashlib.sha256("\n".join(stems_files).encode()).hexdigest(),
            "cache_x_sha256": sha256_array(x), "cache_y_sha256": sha256_array(y), "seconds": time.time() - t0}
        if mismatches or unmatched or dup_manifest or len(stems_files) != len(set(stems_files)):
            print(f"ERROR: {split}: {len(mismatches)} band mismatches, {len(unmatched)} unmatched entries, "
                  f"{dup_manifest} duplicate manifest entries")
            write_json(results_path(cfg, "data", "integrity.json"), report)
            return 1
        f = cache_files(cache, split)
        np.save(f["x"], x)
        np.save(f["y"], y)
        f["ids"].write_text("\n".join(stems_files) + "\n")
        all_ids[split] = set(stems_files)
        manifest_rows[split] = [(k, stems_files[k], classes[y[k]], int(y[k]), res[k][0],
                                 str(Path(paths[k]).relative_to(root))) for k in range(n)]
        if split == "train":  # channel statistics on training data only
            xs = x.reshape(n, len(bands), -1).transpose(1, 0, 2).reshape(len(bands), -1).astype(np.float64)
            report["train_channel_stats"] = {b: {"mean": float(xs[j].mean()), "std": float(xs[j].std()),
                                                 "min": float(xs[j].min()), "max": float(xs[j].max()),
                                                 "p01": float(np.percentile(xs[j], 1)),
                                                 "p99": float(np.percentile(xs[j], 99))}
                                             for j, b in enumerate(bands)}
            corr = np.corrcoef(xs[::1, ::97])
            report["train_band_correlation_subsample"] = {"bands": bands, "corr": corr.round(4).tolist(),
                                                          "B08_vs_B8A": float(corr[6, 7])}
            del xs
        print(f"{split}: {n} images, {len(unmatched)} unmatched, loader == rasterio for all, "
              f"range [{lo:.0f}, {hi:.0f}], {time.time() - t0:.0f}s", flush=True)

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    report["disjoint_ids"] = {f"{a}-{b}": len(all_ids[a] & all_ids[b]) == 0 for a, b in pairs}
    if not all(report["disjoint_ids"].values()):
        print("ERROR: overlapping IDs", report["disjoint_ids"])
        return 1

    for split, rows in manifest_rows.items():
        with open(results_path(cfg, "data", "manifests", f"{split}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "id", "class", "label", "tif_sha256", "relative_path"])
            w.writerows(rows)

    # Few-shot manifests (training labels only): nested prefixes of one per-class permutation per seed.
    y_train = np.load(cache_files(cache, "train")["y"])
    ids_train = cache_files(cache, "train")["ids"].read_text().split()
    shots, seeds = cfg["eval"]["fewshot_shots"], cfg["eval"]["fewshot_seeds"]
    with open(results_path(cfg, "data", "fewshot.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_seed", "shots", "index", "id", "label"])
        for s in seeds:
            sub = fewshot_indices(y_train, len(classes), shots, s)
            assert set(sub[min(shots)]) <= set(sub[max(shots)])
            for k in shots:
                for j in sub[k]:
                    w.writerow([s, k, int(j), ids_train[j], int(y_train[j])])
    report["fewshot"] = {"shots": shots, "seeds": seeds,
                         "recipe": "numpy.random.default_rng(seed).permutation per class in label order; "
                                   "k-shot = first k of each class permutation (nested)"}
    report["provenance"] = provenance(cfg, seconds=time.time() - t_start)
    write_json(results_path(cfg, "data", "integrity.json"), report)
    print(f"done in {time.time() - t_start:.0f}s; integrity report written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
