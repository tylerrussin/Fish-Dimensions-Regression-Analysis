import hashlib
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import mlflow
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    cfg_path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def load_data(cfg):
    data_path = ROOT / cfg["data_path"]
    df = pd.read_csv(data_path)
    assert not df.empty, "Таблица данных пуста"
    return df, data_path


def file_sha256(path, length=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def get_env_info():
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "mlflow": mlflow.__version__,
    }


def add_volume_feature(X, vol_col="V_proxy"):
    # Вычисляется только из входных размеров (без целевой переменной Weight)
    X_out = X.copy()
    X_out[vol_col] = X_out["Length3"] * X_out["Height"] * X_out["Width"]
    return X_out


def make_split(df, cfg):
    feature_cols = cfg["categorical_cols"] + cfg["numeric_cols"]
    X = df[feature_cols].copy()
    y = df[cfg["target_col"]].astype(float).copy()
    return train_test_split(
        X,
        y,
        test_size=cfg["split"]["test_size"],
        random_state=cfg["split"]["random_state"],
        stratify=df["Species"],
    )


def build_preprocessor(cat_cols, num_cols):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("cat", categorical_pipe, cat_cols),
        ("num", numeric_pipe, num_cols),
    ])


def calc_metrics(y_true, y_pred):
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
