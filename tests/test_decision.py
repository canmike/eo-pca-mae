"""Decision-rule tests on hand-made metric tables (exercise the code paths of plan Section 7).

Written by a Claude agent (Claude Code), 2026-12-15.
"""
import pandas as pd

from eo_pca_mae.config import load_config
from eo_pca_mae.decision import check_on_test, efficiency, screen, verdict

CFG = load_config()
EPOCHS = [0, 10, 25, 50, 100]
TIMES = {0: 0.0, 10: 10.0, 25: 25.0, 50: 50.0, 100: 100.0}


def table(curves: dict, split="val") -> pd.DataFrame:
    rows = []
    for (arm, seed), f1s in curves.items():
        for e, f in zip(EPOCHS, f1s):
            rows.append({"arm": arm, "seed": seed, "epoch": e, "split": split, "budget": "full",
                         "sample_seed": -1, "macro_f1": f, "accuracy": f, "train_time_s": TIMES[e]})
    return pd.DataFrame(rows)


def test_no_go_single_seed():
    df = table({("A", 42): [30, 50, 60, 65, 70], ("B", 42): [30, 49, 59, 64, 70.2]})
    s = screen(df, CFG)
    assert s["status"] == "stop_after_screen" and s["next_runs"] == []
    v = verdict(df, CFG)
    assert v["verdict"] == "NO-GO" and v["rule"] == 3 and v["provisional"]


def test_clear_negative_flag():
    v = verdict(table({("A", 42): [30, 50, 60, 65, 70], ("B", 42): [30, 45, 55, 60, 67]}), CFG)
    assert v["verdict"] == "NO-GO" and v["clear_negative"]


def test_baseline_uninformative():
    df = table({("A", 42): [40, 39, 38, 38, 39], ("B", 42): [40, 45, 50, 52, 55]})
    assert screen(df, CFG)["status"] == "baseline_uninformative"
    assert verdict(df, CFG)["verdict"] == "INCONCLUSIVE"


def test_promise_without_control_then_redirect_and_go():
    ab = {("A", 42): [30, 50, 60, 65, 70], ("B", 42): [30, 55, 64, 68, 71]}
    df = table(ab)
    s = screen(df, CFG)
    assert s["status"] == "B_qualified_for_C" and s["next_runs"][0] == ("C", 42)
    assert verdict(df, CFG)["verdict"] == "REPLICATE" and verdict(df, CFG)["rule"] == 4
    # C as good as B -> REDIRECT
    df2 = table({**ab, ("C", 42): [30, 55, 64, 68, 70.9]})
    assert verdict(df2, CFG)["verdict"] == "REDIRECT"
    # three seeds, B > A by >= 0.5 on all, B > C by > 0.5, no consistent speed signal -> GO (rule 7)
    cur = {}
    for s_ in (42, 43, 44):
        cur[("A", s_)] = [30, 50, 60, 65, 70]
        cur[("B", s_)] = [30, 50, 60, 66, 71]
        cur[("C", s_)] = [30, 50, 59, 64, 69]
    v = verdict(table(cur), CFG)
    assert v["verdict"] == "GO" and v["rule"] == 7 and v["claim"] == "accuracy"


def test_speed_go_and_efficiency_details():
    cur = {("A", 42): [30, 50, 60, 66, 70], ("B", 42): [30, 60, 69.6, 70, 70.1],
           ("C", 42): [30, 50, 60, 65, 70]}
    df = table(cur)
    e = efficiency(df, "B", 42, 100, CFG["decision"])
    assert e["qualifies"] and e["first_epoch_X"] == 25 and e["first_epoch_A"] == 100
    assert e["time_ratio_X_over_A"] == 0.25 and e["twofold_wallclock"]
    v = verdict(df, CFG)
    assert v["verdict"] == "GO" and v["claim"] == "learning efficiency"
    # Test check: early B within 0.5 pp of final A on test keeps GO; otherwise downgrade.
    t_ok = table({("A", 42): [30, 50, 60, 66, 70], ("B", 42): [30, 60, 69.7, 70, 70.1]}, "test")
    assert check_on_test(v, t_ok, CFG)["final_verdict"] == "GO"
    t_bad = table({("A", 42): [30, 50, 60, 66, 70], ("B", 42): [30, 60, 68.0, 70, 70.1]}, "test")
    assert check_on_test(v, t_bad, CFG)["final_verdict"] == "REPLICATE"


def test_sign_change_replicate():
    cur = {("A", 42): [30, 50, 60, 65, 70], ("B", 42): [30, 50, 60, 66, 71],
           ("A", 43): [30, 50, 60, 65, 70], ("B", 43): [30, 50, 60, 64, 69.5],
           ("C", 42): [30, 50, 60, 65, 70], ("C", 43): [30, 50, 60, 65, 70]}
    assert verdict(table(cur), CFG)["verdict"] == "REPLICATE"
