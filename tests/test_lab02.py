import json

import joblib
import numpy as np
import pandas as pd

from src.common import ROOT, add_volume_feature, calc_metrics, load_config, load_data


def _load_artifacts():
    cfg = load_config()
    with open(ROOT / "models" / "best_model_meta.json", "r", encoding="utf-8-sig") as f:
        meta = json.load(f)
    with open(ROOT / "runs" / "split_indices.json", "r", encoding="utf-8-sig") as f:
        split_info = json.load(f)
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    return cfg, meta, split_info, model


def test_train_test_indices_disjoint():
    _, _, split_info, _ = _load_artifacts()
    train_set = set(split_info["train_indices"])
    test_set = set(split_info["test_indices"])
    assert len(train_set) > 0 and len(test_set) > 0
    assert train_set.isdisjoint(test_set)


def test_pipeline_handles_unknown_category():
    cfg, meta, _, model = _load_artifacts()
    row = pd.DataFrame([{
        "Species": "UnknownFishSpecies",
        "Length1": 25.0,
        "Length2": 27.0,
        "Length3": 30.0,
        "Height": 10.0,
        "Width": 4.5,
    }])
    if meta["uses_volume"]:
        row = add_volume_feature(row, cfg["volume_col"])
    pred = model.predict(row)
    assert pred.shape == (1,)
    assert np.isfinite(pred[0])


def test_predictions_count_and_finite():
    cfg, meta, split_info, model = _load_artifacts()
    df, _ = load_data(cfg)
    cols = cfg["categorical_cols"] + cfg["numeric_cols"]
    X_test = df.loc[split_info["test_indices"], cols].copy()
    if meta["uses_volume"]:
        X_test = add_volume_feature(X_test, cfg["volume_col"])
    preds = model.predict(X_test)
    assert len(preds) == len(X_test)
    assert np.all(np.isfinite(preds))


def test_metrics_match_manual_calculation():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 330.0])
    # Ручной расчет:
    # ошибки: -10, +10, -30 -> кв.: 100+100+900=1100 -> MSE = 1100/3
    # абс.: 10+10+30=50 -> MAE = 50/3
    # среднее = 200 -> SS_tot = 10000+0+10000 = 20000 -> R2 = 1 - 1100/20000 = 0.945
    m = calc_metrics(y_true, y_pred)
    assert np.isclose(m["mse"], 1100.0 / 3.0, atol=1e-9)
    assert np.isclose(m["mae"], 50.0 / 3.0, atol=1e-9)
    assert np.isclose(m["r2"], 0.945, atol=1e-9)


def test_saved_model_reproduces_metrics():
    cfg, meta, split_info, model = _load_artifacts()
    df, _ = load_data(cfg)
    cols = cfg["categorical_cols"] + cfg["numeric_cols"]
    X_test = df.loc[split_info["test_indices"], cols].copy()
    y_test = df.loc[split_info["test_indices"], cfg["target_col"]].astype(float)
    if meta["uses_volume"]:
        X_test = add_volume_feature(X_test, cfg["volume_col"])
    preds = model.predict(X_test)
    m = calc_metrics(y_test, preds)
    assert np.isclose(m["mse"], meta["test_mse"], atol=1e-6)
    assert np.isclose(m["mae"], meta["test_mae"], atol=1e-6)
    assert np.isclose(m["r2"], meta["test_r2"], atol=1e-6)
