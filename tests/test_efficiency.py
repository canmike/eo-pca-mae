"""Pilot 02 decision rules on hand-made dense curves (every row of the plan's Section 5 table).

Written by a Claude agent (Claude Code), 2026-12-15.
"""
import numpy as np
import pandas as pd

from eo_pca_mae.config import load_config
from eo_pca_mae.efficiency import aulc, check_on_test, curve, verdict

CFG = load_config("configs/pilot02.yaml")
EP = np.arange(0, 101, 5)


def shape(rate, final=81.0, u=76.0):
    return u + (final - u) * (1 - np.exp(-EP / rate))


def table(curves, split="val"):
    rows = []
    for (arm, seed), f in curves.items():
        for e, v in zip(EP, f):
            rows.append({"arm": arm, "seed": seed, "epoch": int(e), "split": split, "budget": "full",
                         "sample_seed": -1, "macro_f1": float(v), "train_time_s": float(e) * 1.1})
            for s in (101, 102):
                rows.append({"arm": arm, "seed": seed, "epoch": int(e), "split": split, "budget": "100",
                             "sample_seed": s, "macro_f1": float(v) - 8, "train_time_s": float(e) * 1.1})
    return pd.DataFrame(rows)


def make(a, b, c, seeds=(42, 43, 44)):
    cur = {}
    for s in seeds:
        cur[("A", s)], cur[("B", s)], cur[("C", s)] = a(s), b(s), c(s)
    return table(cur)


def test_aulc_trapezoid():
    c = curve(table({("A", 42): np.full(len(EP), 80.0)}), "A", 42)
    assert aulc(c, 0, 50) == 80.0
    lin = curve(table({("A", 42): EP / 10.0}), "A", 42)
    assert abs(aulc(lin, 0, 50) - 2.5) < 1e-12


def test_rows():
    slow, fast = (lambda s: shape(20)), (lambda s: shape(5))
    assert verdict(make(slow, slow, slow), CFG)["verdict"] == "NO-GO"
    v = verdict(make(fast, slow, slow), CFG)
    assert v["verdict"] == "NO-GO" and v["b_learns_slower"]
    assert verdict(make(slow, fast, fast), CFG)["verdict"] == "REDIRECT"
    v = verdict(make(slow, fast, slow), CFG)
    assert v["verdict"] == "GO"
    t = v["evidence"]["per_seed"][42]["targets"]["gain90_target"]
    assert t["B"]["first_epoch"] < t["A"]["first_epoch"]
    # mixed seeds -> REPLICATE
    mixed = verdict(make(slow, lambda s: shape(5) if s != 44 else shape(40), slow), CFG)
    assert mixed["verdict"] == "REPLICATE"
    # missing seed -> INCONCLUSIVE
    assert verdict(make(slow, fast, slow, seeds=(42, 43)), CFG)["verdict"] == "INCONCLUSIVE"
    # uninformative baseline
    flat = lambda s: shape(10, final=75.0)  # noqa: E731
    assert verdict(make(flat, fast, slow), CFG)["verdict"] == "INCONCLUSIVE"


def test_test_check_downgrades_only():
    slow, fast = (lambda s: shape(20)), (lambda s: shape(5))
    v = verdict(make(slow, fast, slow), CFG)
    rev = make(fast, slow, slow)
    rev["split"] = "test"
    assert check_on_test(v, rev, CFG)["final_verdict"] == "REPLICATE"
    same = make(slow, fast, slow)
    same["split"] = "test"
    assert check_on_test(v, same, CFG)["final_verdict"] == "GO"
    nogo = verdict(make(slow, slow, slow), CFG)
    assert check_on_test(nogo, same, CFG)["final_verdict"] == "NO-GO"
