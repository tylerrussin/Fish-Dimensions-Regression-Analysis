from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALPHA = 0.05
B_METRICS = 2000
B_MODEL = 1000
SEED = 42


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("Empty scores array")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(s[k - 1])


def winkler_score(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float = ALPHA
) -> np.ndarray:
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return width + (2.0 / alpha) * (below + above)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_strings(v)


def load_config(root: Path) -> dict:
    cfg_path = root / "configs" / "config.yaml"
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig")) or {}
    return {}


def find_fish_csv(root: Path, cfg: dict) -> Path:
    for s in _iter_strings(cfg):
        if s.lower().endswith(".csv") and "fish" in s.lower():
            p = Path(s)
            if not p.is_absolute():
                p = root / p
            if p.exists():
                return p
    skip = {".venv", "runs", "reports", ".git"}
    candidates = [
        p
        for p in root.rglob("*.csv")
        if "fish" in p.name.lower() and not any(part in skip for part in p.parts)
    ]
    if not candidates:
        raise FileNotFoundError("Не найден Fish.csv")
    return sorted(candidates, key=lambda p: len(p.parts))[0]


def load_split_indices(split_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(split_path.read_text(encoding="utf-8-sig"))
    int_lists = [
        k for k, v in data.items()
        if isinstance(v, list) and len(v) > 0 and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    ]

    def pick(word: str):
        preferred = [k for k in int_lists if word in k.lower() and ("idx" in k.lower() or "ind" in k.lower())]
        if preferred:
            return preferred[0]
        fallback = [k for k in int_lists if word in k.lower()]
        return fallback[0] if fallback else None

    train_key = pick("train")
    test_key = pick("test")
    if train_key is None or test_key is None:
        raise KeyError(f"train/test int lists not found in { {k: type(v).__name__ for k, v in data.items()} }")

    train_idx = np.asarray(data[train_key], dtype=int)
    test_idx = np.asarray(data[test_key], dtype=int)
    assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist())), "train/test overlap!"
    return train_idx, test_idx

def detect_target_col(df: pd.DataFrame, cfg: dict) -> str:
    for s in _iter_strings(cfg):
        if s in df.columns and s.lower() == "weight":
            return s
    for cand in ["Weight", "weight", "target", "y"]:
        if cand in df.columns:
            return cand
    raise KeyError(f"Не найдена целевая колонка среди {list(df.columns)}")


def collect_expected_cols(model) -> set[str]:
    cols: set[str] = set()
    visited: set[int] = set()

    def walk(est):
        if est is None or id(est) in visited:
            return
        visited.add(id(est))
        if hasattr(est, "feature_names_in_"):
            cols.update(str(c) for c in est.feature_names_in_)
        if hasattr(est, "steps"):
            for _, step in est.steps:
                walk(step)
        if hasattr(est, "transformers_"):
            for _, trans, tcols in est.transformers_:
                if isinstance(tcols, (list, tuple, np.ndarray, pd.Index)):
                    cols.update(str(c) for c in tcols)
                elif isinstance(tcols, str):
                    cols.add(tcols)
                if trans not in ("drop", "passthrough"):
                    walk(trans)
        if hasattr(est, "transformers"):
            for _, trans, tcols in est.transformers:
                if isinstance(tcols, (list, tuple, np.ndarray, pd.Index)):
                    cols.update(str(c) for c in tcols)
                elif isinstance(tcols, str):
                    cols.add(tcols)
                if trans not in ("drop", "passthrough"):
                    walk(trans)
        if hasattr(est, "regressor_"):
            walk(est.regressor_)

    walk(model)
    return cols


def prepare_features(X_raw: pd.DataFrame, model) -> pd.DataFrame:
    X = X_raw.copy()
    expected = collect_expected_cols(model)
    lower_map = {c.lower(): c for c in X.columns}

    def add_v_proxy(col_name: str):
        l3 = lower_map.get("length3") or lower_map.get("length")
        h = lower_map.get("height")
        w = lower_map.get("width")
        if l3 and h and w:
            X[col_name] = X[l3] * X[h] * X[w]

    for col in expected:
        if col.lower() == "v_proxy" and col not in X.columns:
            add_v_proxy(col)

    try:
        _ = model.predict(X.iloc[:1])
    except Exception:
        if "V_proxy" not in X.columns:
            add_v_proxy("V_proxy")
    return X


def detect_pred_cols(df: pd.DataFrame) -> tuple[str, str]:
    t_cands = ["y_true", "actual", "true", "Weight", "weight", "target"]
    p_cands = ["y_pred", "pred", "prediction", "predicted"]
    t_col = next((c for c in t_cands if c in df.columns), None)
    p_col = next((c for c in p_cands if c in df.columns), None)
    if t_col is None or p_col is None:
        raise KeyError(f"Не распознаны колонки true/pred в {list(df.columns)}")
    return t_col, p_col


def find_t_crit(df_deg: int, alpha: float = ALPHA) -> float:
    try:
        from scipy.stats import t as student_t

        return float(student_t.ppf(1.0 - alpha / 2.0, df=df_deg))
    except Exception:
        return 1.959963984540054


def get_cv_splitter(y_train: np.ndarray, X_train: pd.DataFrame, seed: int = SEED):
    species_col = next((c for c in X_train.columns if c.lower() == "species"), None)
    if species_col is not None:
        counts = X_train[species_col].value_counts()
        min_count = int(counts.min())
        if min_count >= 5:
            return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed), X_train[species_col]
        if min_count >= 2:
            return StratifiedKFold(n_splits=min_count, shuffle=True, random_state=seed), X_train[species_col]
    return KFold(n_splits=5, shuffle=True, random_state=seed), None


def bootstrap_metrics_and_paired(
    runs_dir: Path, best_hint: str, b_iter: int = B_METRICS, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_files = sorted(runs_dir.glob("predictions_*.csv"))
    if not pred_files:
        raise FileNotFoundError("Не найдены runs/predictions_*.csv")

    models_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for f in pred_files:
        df_p = pd.read_csv(f, encoding="utf-8-sig")
        t_col, p_col = detect_pred_cols(df_p)
        name = f.stem.removeprefix("predictions_")
        models_data[name] = (
            df_p[t_col].to_numpy(dtype=float),
            df_p[p_col].to_numpy(dtype=float),
        )

    names = list(models_data.keys())
    ref_y = models_data[names[0]][0]
    n = len(ref_y)
    aligned = all(
        len(models_data[nm][0]) == n and np.allclose(models_data[nm][0], ref_y, atol=1e-4)
        for nm in names
    )
    if not aligned:
        warnings.warn("y_true отличается между файлами predictions_*.csv — проверьте порядок строк.")

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(b_iter, n))

    ci_rows = []
    boot_store: dict[str, dict[str, np.ndarray]] = {}
    for name in names:
        y_t, y_p = models_data[name]
        pt = calc_metrics(y_t, y_p)
        yb = y_t[idx_mat]
        pb = y_p[idx_mat]
        err = yb - pb
        mse_b = np.mean(err**2, axis=1)
        rmse_b = np.sqrt(mse_b)
        mae_b = np.mean(np.abs(err), axis=1)
        ss_res = np.sum(err**2, axis=1)
        y_mean = np.mean(yb, axis=1, keepdims=True)
        ss_tot = np.sum((yb - y_mean) ** 2, axis=1)
        valid = ss_tot > 0
        r2_b = np.where(valid, 1.0 - ss_res / np.where(valid, ss_tot, 1.0), np.nan)
        boot_store[name] = {"mse": mse_b, "rmse": rmse_b, "mae": mae_b, "r2": r2_b}

        for metric, arr in [("mse", mse_b), ("rmse", rmse_b), ("mae", mae_b), ("r2", r2_b)]:
            lo, hi = np.nanpercentile(arr, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
            ci_rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "point": pt[metric],
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "ci_width": float(hi - lo),
                }
            )

    ci_df = pd.DataFrame(ci_rows)

    best_name = next((nm for nm in names if best_hint.lower() in nm.lower()), None)
    if best_name is None:
        best_name = next((nm for nm in names if "e4" in nm.lower()), None)
    if best_name is None:
        best_name = min(names, key=lambda nm: float(np.mean((models_data[nm][0] - models_data[nm][1]) ** 2)))

    paired_rows = []
    for name in names:
        if name == best_name:
            continue
        diff_mse = boot_store[name]["mse"] - boot_store[best_name]["mse"]
        diff_mae = boot_store[name]["mae"] - boot_store[best_name]["mae"]
        mse_lo, mse_hi = np.percentile(diff_mse, [2.5, 97.5])
        mae_lo, mae_hi = np.percentile(diff_mae, [2.5, 97.5])
        paired_rows.append(
            {
                "comparator": name,
                "reference_best": best_name,
                "delta_mse_mean": float(np.mean(diff_mse)),
                "delta_mse_ci_low": float(mse_lo),
                "delta_mse_ci_high": float(mse_hi),
                "p_best_better_mse": float(np.mean(diff_mse > 0)),
                "sig_95_mse": bool(mse_lo > 0 or mse_hi < 0),
                "delta_mae_mean": float(np.mean(diff_mae)),
                "delta_mae_ci_low": float(mae_lo),
                "delta_mae_ci_high": float(mae_hi),
                "p_best_better_mae": float(np.mean(diff_mae > 0)),
                "sig_95_mae": bool(mae_lo > 0 or mae_hi < 0),
            }
        )

    paired_df = pd.DataFrame(paired_rows)
    return ci_df, paired_df


def compute_prediction_intervals(
    model,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    b_model: int = B_MODEL,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    y_pred = np.asarray(model.predict(X_test), dtype=float)

    cv, strat_y = get_cv_splitter(y_train, X_train, seed=seed)
    n_splits = cv.get_n_splits()
    oof_pred = np.zeros(len(y_train), dtype=float)
    split_iter = cv.split(X_train, strat_y) if strat_y is not None else cv.split(X_train)
    for tr_i, val_i in split_iter:
        m = clone(model)
        m.fit(X_train.iloc[tr_i], y_train[tr_i])
        oof_pred[val_i] = m.predict(X_train.iloc[val_i])

    r_oof = y_train - oof_pred
    r_oof_centered = r_oof - float(np.mean(r_oof))
    s_oof = float(np.std(r_oof, ddof=1))
    t_crit = find_t_crit(df_deg=len(r_oof) - 1, alpha=alpha)

    q_const = conformal_quantile(np.abs(r_oof), alpha=alpha)

    def scale_fn(pred: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(pred, 50.0))

    scores_hetero = np.abs(r_oof) / scale_fn(oof_pred)
    q_hetero = conformal_quantile(scores_hetero, alpha=alpha)

    rng = np.random.default_rng(seed)
    boot_preds = np.zeros((b_model, len(X_test)), dtype=float)
    n_tr = len(X_train)
    for b in range(b_model):
        b_idx = rng.integers(0, n_tr, size=n_tr)
        m_b = clone(model)
        m_b.fit(X_train.iloc[b_idx], y_train[b_idx])
        boot_preds[b] = m_b.predict(X_test)

    r_draw = rng.choice(r_oof_centered, size=boot_preds.shape, replace=True)
    boot_y_sim = boot_preds + r_draw

    intervals_raw: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {
        "ci_mean_bootstrap": (
            np.percentile(boot_preds, 100 * alpha / 2, axis=0),
            np.percentile(boot_preds, 100 * (1 - alpha / 2), axis=0),
            False,
        ),
        "pi_normal_oof_raw": (
            y_pred - t_crit * s_oof,
            y_pred + t_crit * s_oof,
            False,
        ),
        "pi_conformal_oof_clip0": (
            y_pred - q_const,
            y_pred + q_const,
            True,
        ),
        "pi_bootstrap_clip0": (
            np.percentile(boot_y_sim, 100 * alpha / 2, axis=0),
            np.percentile(boot_y_sim, 100 * (1 - alpha / 2), axis=0),
            True,
        ),
        "pi_conformal_hetero_clip0": (
            y_pred - q_hetero * scale_fn(y_pred),
            y_pred + q_hetero * scale_fn(y_pred),
            True,
        ),
    }

    labels = {
        "ci_mean_bootstrap": "CI среднего (бутстрэп параметров)",
        "pi_normal_oof_raw": "Параметрический t * s_oof (без обрезки)",
        "pi_conformal_oof_clip0": "Conformal OOF const (>= 0 г)",
        "pi_bootstrap_clip0": "Бутстрэп-PI (модель + остатки, >= 0 г)",
        "pi_conformal_hetero_clip0": "Conformal OOF sqrt(y_hat) (>= 0 г)",
    }

    test_table = pd.DataFrame(
        {
            "test_pos": np.arange(len(y_test)),
            "y_true": y_test,
            "y_pred": y_pred,
        }
    )
    if any(c.lower() == "species" for c in X_test.columns):
        sp_col = next(c for c in X_test.columns if c.lower() == "species")
        test_table["Species"] = X_test[sp_col].to_numpy()

    comp_rows = []
    for key, (lo_raw, hi_raw, clip0) in intervals_raw.items():
        n_neg_raw = int(np.sum(lo_raw < 0))
        lo = np.maximum(lo_raw, 0.0) if clip0 else lo_raw
        hi = np.maximum(hi_raw, lo)
        covered = (y_test >= lo) & (y_test <= hi)
        width = hi - lo
        ws = winkler_score(y_test, lo, hi, alpha=alpha)

        test_table[f"{key}_lo"] = lo
        test_table[f"{key}_hi"] = hi
        test_table[f"{key}_covered"] = covered.astype(int)

        comp_rows.append(
            {
                "method": key,
                "label": labels[key],
                "target_coverage": 1.0 - alpha,
                "picp": float(np.mean(covered)),
                "n_covered": int(np.sum(covered)),
                "n_test": int(len(y_test)),
                "mean_width": float(np.mean(width)),
                "median_width": float(np.median(width)),
                "mean_winkler": float(np.mean(ws)),
                "n_neg_lower_raw": n_neg_raw,
                "oof_cv_splits": int(n_splits),
                "s_oof": s_oof,
                "q_const": q_const,
                "q_hetero": q_hetero,
            }
        )

    return pd.DataFrame(comp_rows), test_table


def plot_bootstrap_ci(ci_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, metric, title in [
        (axes[0], "mse", "Test MSE и 95% бутстрэп-ДИ"),
        (axes[1], "mae", "Test MAE (г) и 95% бутстрэп-ДИ"),
    ]:
        sub = ci_df[ci_df["metric"] == metric].sort_values("point", ascending=False)
        y_pos = np.arange(len(sub))
        x = sub["point"].to_numpy()
        err_lo = x - sub["ci_low"].to_numpy()
        err_hi = sub["ci_high"].to_numpy() - x
        ax.errorbar(
            x,
            y_pos,
            xerr=[err_lo, err_hi],
            fmt="o",
            color="#1f77b4",
            ecolor="#4c78a8",
            elinewidth=2,
            capsize=4,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model"].tolist(), fontsize=9)
        ax.set_title(title)
        ax.set_xlabel(metric.upper())
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Бутстрэп-ДИ метрик (B={B_METRICS}, seed={SEED})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_intervals(comp_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    order = np.argsort(test_df["y_true"].to_numpy())
    df_s = test_df.iloc[order].reset_index(drop=True)
    idx = np.arange(len(df_s))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    ax = axes[0]
    ax.fill_between(
        idx,
        df_s["pi_conformal_oof_clip0_lo"],
        df_s["pi_conformal_oof_clip0_hi"],
        color="#aec7e8",
        alpha=0.55,
        label="Conformal const (>=0)",
    )
    ax.fill_between(
        idx,
        df_s["ci_mean_bootstrap_lo"],
        df_s["ci_mean_bootstrap_hi"],
        color="#1f77b4",
        alpha=0.45,
        label="CI среднего (бутстрэп)",
    )
    ax.plot(
        idx,
        df_s["pi_conformal_hetero_clip0_lo"],
        "--",
        color="#ff7f0e",
        lw=1.3,
        label="Conformal sqrt(y_hat)",
    )
    ax.plot(
        idx,
        df_s["pi_conformal_hetero_clip0_hi"],
        "--",
        color="#ff7f0e",
        lw=1.3,
    )
    ax.plot(idx, df_s["y_pred"], "-", color="#2ca02c", lw=1.4, label="Прогноз")
    ax.scatter(idx, df_s["y_true"], color="black", s=22, zorder=5, label="Факт")
    ax.set_title("95% интервалы (отсортировано по массе)")
    ax.set_xlabel("Номер рыбы в тесте")
    ax.set_ylabel("Масса, г")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    short = {
        "ci_mean_bootstrap": "CI\nсреднего",
        "pi_normal_oof_raw": "Normal\n(raw)",
        "pi_conformal_oof_clip0": "Conformal\nconst",
        "pi_bootstrap_clip0": "Bootstrap\nPI",
        "pi_conformal_hetero_clip0": "Conformal\nhetero",
    }
    x_labels = [short[m] for m in comp_df["method"]]
    x = np.arange(len(x_labels))

    ax = axes[1]
    ax.bar(x, comp_df["picp"] * 100.0, color="#4c78a8", alpha=0.9)
    ax.axhline(95.0, color="#d62728", linestyle="--", lw=1.5, label="Цель 95%")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Покрытие (PICP), %")
    ax.set_title("Фактическое покрытие")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    w = 0.36
    ax.bar(x - w / 2, comp_df["mean_width"], width=w, color="#59a14f", label="Средняя ширина")
    ax.bar(x + w / 2, comp_df["mean_winkler"], width=w, color="#e15759", label="Winkler score")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_ylabel("граммы")
    ax.set_title("Ширина и Winkler score (ниже = лучше)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def update_report(
    report_path: Path,
    ci_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    ref_model_name: str,
) -> None:
    if not report_path.exists():
        return
    marker = "## Дополнительная часть: бутстрэп-ДИ и сравнение интервалов прогноза"
    current = report_path.read_text(encoding="utf-8-sig")
    if marker in current:
        current = current.split(marker)[0].rstrip() + "\n"

    ci_wide = ci_df[ci_df["metric"].isin(["mse", "mae", "r2"])].copy()
    ci_show = pd.DataFrame(
        {
            "Модель": ci_wide["model"],
            "Метрика": ci_wide["metric"].str.upper(),
            "Точечная оценка": ci_wide["point"],
            "95% ДИ низ": ci_wide["ci_low"],
            "95% ДИ верх": ci_wide["ci_high"],
        }
    )

    p_show = pd.DataFrame(
        {
            "Модель vs лучшая": paired_df["comparator"] + " vs " + paired_df["reference_best"],
            "Delta MSE": paired_df["delta_mse_mean"],
            "95% ДИ Delta MSE": [
                f"[{lo:.1f}; {hi:.1f}]"
                for lo, hi in zip(paired_df["delta_mse_ci_low"], paired_df["delta_mse_ci_high"])
            ],
            "P(лучшая побеждает)": paired_df["p_best_better_mse"],
            "Значимо 95%": paired_df["sig_95_mse"].map({True: "да", False: "нет"}),
        }
    )

    i_show = pd.DataFrame(
        {
            "Метод": comp_df["label"],
            "PICP (%)": comp_df["picp"] * 100.0,
            "Покрыто": comp_df["n_covered"].astype(str) + "/" + comp_df["n_test"].astype(str),
            "Средняя ширина (г)": comp_df["mean_width"],
            "Медианная ширина (г)": comp_df["median_width"],
            "Winkler (г)": comp_df["mean_winkler"],
            "Сырых < 0 г": comp_df["n_neg_lower_raw"],
        }
    )

    bt = chr(96)
    fence = bt * 3
    n_splits_val = int(comp_df["oof_cv_splits"].iloc[0])
    n_test_val = int(comp_df["n_test"].iloc[0])

    section = f"""
{marker}

### Постановка
- **Бутстрэп-ДИ метрик:** повторная выборка с возвращением на тестовой выборке ({bt}B = {B_METRICS}{bt}, {bt}seed = {SEED}{bt}), парный бутстрэп разности метрик относительно {bt}{ref_model_name}{bt}.
- **Сравнение 95% интервалов прогноза:** остатки оценены без утечки данных на обучающей выборке через OOF ({bt}oof_cv_splits = {n_splits_val}{bt}), для {bt}Bootstrap PI{bt} выполнено {bt}B = {B_MODEL}{bt} переобучений {bt}clone(best_model){bt} с добавлением случайного центрированного OOF-остатка.
- **Важный контраст:** доверительный интервал *среднего прогноза* ({bt}CI среднего{bt}) учитывает только разброс параметров модели и сильно недопокрывает реальные точки; полноценный интервал *прогноза* учитывает ещё и остаточный шум.
- **Ограничение:** тестовая выборка Fish.csv небольшая ({bt}n_test = {n_test_val}{bt}), поэтому интервалы метрик достаточно широкие; OOF-конформная оценка выступает приближением к CV+ (на небольших данных это экономнее отдельной калибровочной подвыборки).

### 95% бутстрэп-ДИ метрик на тесте
{df_to_md(ci_show)}

### Парный бутстрэп относительно лучшей модели ({bt}{ref_model_name}{bt})
{df_to_md(p_show)}

*(Положительный {bt}Delta MSE{bt} означает, что сравниваемая модель ошибается сильнее, чем {bt}{ref_model_name}{bt}.)*

### Сравнение 95% интервалов прогноза
{df_to_md(i_show)}

### Графики
- {bt}reports/figures/bootstrap_metrics_ci.png{bt} — доверительные интервалы Test MSE и Test MAE.
- {bt}reports/figures/prediction_intervals_comparison.png{bt} — сравнение ширины полос, покрытия (PICP) и Winkler score.

### Команда запуска
{fence}powershell
.\\.venv\\Scripts\\python.exe -m src.bootstrap_ci
{fence}
"""
    report_path.write_text(current + "\n" + section.lstrip(), encoding="utf-8")


def log_to_mlflow(
    cfg: dict, ci_df: pd.DataFrame, comp_df: pd.DataFrame, artifacts: list[Path]
) -> None:
    try:
        import mlflow

        tracking_uri = "sqlite:///runs/mlflow.db"
        exp_name = "FishGrow-Lab02"
        for k, v in cfg.items():
            if isinstance(v, dict):
                if "tracking_uri" in v:
                    tracking_uri = str(v["tracking_uri"])
                if "experiment_name" in v:
                    exp_name = str(v["experiment_name"])
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(exp_name)
        with mlflow.start_run(run_name="extra-bootstrap-intervals"):
            mlflow.log_params(
                {
                    "extra_task": "bootstrap_ci_and_prediction_intervals",
                    "b_metrics": B_METRICS,
                    "b_model": B_MODEL,
                    "alpha": ALPHA,
                    "seed": SEED,
                }
            )
            for _, row in comp_df.iterrows():
                m = row["method"]
                mlflow.log_metrics(
                    {
                        f"{m}_picp": float(row["picp"]),
                        f"{m}_mean_width": float(row["mean_width"]),
                        f"{m}_winkler": float(row["mean_winkler"]),
                    }
                )
            for p in artifacts:
                if p.exists():
                    mlflow.log_artifact(str(p))
        print(f"[MLflow] Залогировано в {exp_name} ({tracking_uri})")
    except Exception as exc:
        print(f"[MLflow] Пропущено (не критично): {exc}")


def main() -> None:
    runs_dir = ROOT / "runs"
    models_dir = ROOT / "models"
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(ROOT)
    meta_path = models_dir / "best_model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.exists() else {}
    best_hint = str(meta.get("model_name") or meta.get("best_model") or "E4-ridge-volume")

    fish_csv = find_fish_csv(ROOT, cfg)
    df = pd.read_csv(fish_csv)
    target_col = detect_target_col(df, cfg)
    train_idx, test_idx = load_split_indices(runs_dir / "split_indices.json")
    model = joblib.load(models_dir / "best_model.joblib")

    X_raw = df.drop(columns=[target_col])
    y_all = df[target_col].to_numpy(dtype=float)
    X_prepared = prepare_features(X_raw, model)

    X_train, y_train = X_prepared.iloc[train_idx].copy(), y_all[train_idx]
    X_test, y_test = X_prepared.iloc[test_idx].copy(), y_all[test_idx]

    y_pred_check = np.asarray(model.predict(X_test), dtype=float)
    chk = calc_metrics(y_test, y_pred_check)
    print(f"Данные: {fish_csv.name} | target={target_col} | train={len(train_idx)} | test={len(test_idx)}")
    print(
        f"Проверка best_model.joblib на test: "
        f"MSE={chk['mse']:.3f}, MAE={chk['mae']:.3f}, R2={chk['r2']:.4f}"
    )

    ci_df, paired_df = bootstrap_metrics_and_paired(runs_dir, best_hint=best_hint)
    comp_df, test_df = compute_prediction_intervals(model, X_train, y_train, X_test, y_test)

    ci_csv = runs_dir / "bootstrap_metrics_ci.csv"
    paired_csv = runs_dir / "bootstrap_paired_diff.csv"
    comp_csv = runs_dir / "prediction_intervals_comparison.csv"
    test_csv = runs_dir / "prediction_intervals_test.csv"
    ci_fig = fig_dir / "bootstrap_metrics_ci.png"
    pi_fig = fig_dir / "prediction_intervals_comparison.png"

    ci_df.to_csv(ci_csv, index=False, encoding="utf-8")
    paired_df.to_csv(paired_csv, index=False, encoding="utf-8")
    comp_df.to_csv(comp_csv, index=False, encoding="utf-8")
    test_df.to_csv(test_csv, index=False, encoding="utf-8")

    plot_bootstrap_ci(ci_df, ci_fig)
    plot_intervals(comp_df, test_df, pi_fig)

    ref_name = paired_df["reference_best"].iloc[0] if not paired_df.empty else best_hint
    update_report(ROOT / "reports" / "lab02-report.md", ci_df, paired_df, comp_df, ref_name)
    log_to_mlflow(cfg, ci_df, comp_df, [ci_csv, paired_csv, comp_csv, ci_fig, pi_fig])

    print("\n=== 95% БУТСТРЭП-ДИ (MSE, MAE, R2) ===")
    print(ci_df[ci_df["metric"].isin(["mse", "mae", "r2"])].to_string(index=False))
    print("\n=== ПАРНЫЙ БУТСТРЭП (vs лучшая) ===")
    print(
        paired_df[
            ["comparator", "reference_best", "delta_mse_mean", "delta_mse_ci_low", "delta_mse_ci_high", "p_best_better_mse", "sig_95_mse"]
        ].to_string(index=False)
    )
    print("\n=== СРАВНЕНИЕ 95% ИНТЕРВАЛОВ ПРОГНОЗА ===")
    print(
        comp_df[
            ["method", "picp", "n_covered", "n_test", "mean_width", "median_width", "mean_winkler", "n_neg_lower_raw"]
        ].to_string(index=False)
    )
    print("\nГОТОВО: CSV, 2 графика и раздел в reports/lab02-report.md обновлены.")


if __name__ == "__main__":
    main()
