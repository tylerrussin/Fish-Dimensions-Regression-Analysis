from pathlib import Path

import numpy as np
import pandas as pd

from src.bootstrap_ci import conformal_quantile, winkler_score

ROOT = Path(__file__).resolve().parent.parent


def test_conformal_quantile_hand_check():
    scores = np.arange(1, 20, dtype=float)
    assert conformal_quantile(scores, alpha=0.05) == 19.0


def test_winkler_score_hand_check():
    y = np.array([10.0, 3.0, 18.0])
    lo = np.array([5.0, 5.0, 5.0])
    hi = np.array([15.0, 15.0, 15.0])
    got = winkler_score(y, lo, hi, alpha=0.05)
    assert np.allclose(got, [10.0, 90.0, 130.0])


def test_bootstrap_ci_csv_valid():
    df = pd.read_csv(ROOT / "runs" / "bootstrap_metrics_ci.csv")
    assert not df.empty
    assert np.all(np.isfinite(df[["point", "ci_low", "ci_high"]].to_numpy()))
    assert (df["ci_low"] <= df["point"] + 1e-9).all()
    assert (df["point"] <= df["ci_high"] + 1e-9).all()


def test_prediction_intervals_comparison_valid():
    df = pd.read_csv(ROOT / "runs" / "prediction_intervals_comparison.csv")
    assert len(df) == 5
    assert ((df["picp"] >= 0.0) & (df["picp"] <= 1.0)).all()
    assert (df["mean_width"] > 0.0).all()
    assert (df["mean_winkler"] >= df["mean_width"] - 1e-9).all()


def test_prediction_intervals_test_bounds_and_non_neg():
    df = pd.read_csv(ROOT / "runs" / "prediction_intervals_test.csv")
    assert not df.empty
    for method in [
        "ci_mean_bootstrap",
        "pi_normal_oof_raw",
        "pi_conformal_oof_clip0",
        "pi_bootstrap_clip0",
        "pi_conformal_hetero_clip0",
    ]:
        lo = df[f"{method}_lo"]
        hi = df[f"{method}_hi"]
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        assert (lo <= hi).all()
        if method.endswith("clip0"):
            assert (lo >= 0.0).all()
