import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from src.common import ROOT, add_volume_feature, calc_metrics, load_config, load_data


def main():
    cfg = load_config()
    runs_dir = ROOT / "runs"
    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(models_dir / "best_model_meta.json", "r", encoding="utf-8-sig") as f:
        meta = json.load(f)
    with open(runs_dir / "split_indices.json", "r", encoding="utf-8-sig") as f:
        split_info = json.load(f)

    model = joblib.load(models_dir / "best_model.joblib")
    df, _ = load_data(cfg)

    train_idx = split_info["train_indices"]
    test_idx = split_info["test_indices"]
    feature_cols = cfg["categorical_cols"] + cfg["numeric_cols"]
    target_col = cfg["target_col"]
    vol_col = cfg["volume_col"]

    X_train = df.loc[train_idx, feature_cols].copy()
    X_test_raw = df.loc[test_idx, feature_cols].copy()
    y_test = df.loc[test_idx, target_col].astype(float).copy()

    X_test_model = add_volume_feature(X_test_raw, vol_col) if meta["uses_volume"] else X_test_raw
    y_pred = model.predict(X_test_model)
    m = calc_metrics(y_test, y_pred)

    # Таблица остатков по тесту
    res_df = X_test_raw.copy()
    res_df["index"] = test_idx
    res_df["y_true"] = y_test.values
    res_df["y_pred"] = y_pred
    res_df["residual"] = y_test.values - y_pred
    res_df["abs_error"] = np.abs(res_df["residual"])

    # 1. График остатков
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(res_df["y_pred"], res_df["residual"], alpha=0.85, edgecolor="k")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[0].set_title(f"Остатки vs прогноз ({meta['run_name']})")
    axes[0].set_xlabel("Прогноз массы, г")
    axes[0].set_ylabel("Остаток (истина - прогноз), г")
    axes[0].grid(alpha=0.3)

    axes[1].hist(res_df["residual"], bins=12, edgecolor="k", alpha=0.8)
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_title("Распределение остатков (тест)")
    axes[1].set_xlabel("Остаток, г")
    axes[1].set_ylabel("Количество рыб")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    residuals_path = fig_dir / "residuals.png"
    plt.savefig(residuals_path, dpi=150)
    plt.close()

    # 2. График прогноз vs истина
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    for sp, grp in res_df.groupby("Species"):
        ax.scatter(grp["y_true"], grp["y_pred"], label=sp, alpha=0.85, s=55)
    lo = min(res_df["y_true"].min(), res_df["y_pred"].min())
    hi = max(res_df["y_true"].max(), res_df["y_pred"].max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.3, label="Идеал (y_pred = y_true)")
    ax.set_title(f"Прогноз vs истинная масса ({meta['run_name']})")
    ax.set_xlabel("Истинная масса, г")
    ax.set_ylabel("Прогноз массы, г")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    pvt_path = fig_dir / "pred_vs_true.png"
    plt.savefig(pvt_path, dpi=150)
    plt.close()

    # 3. Топ-5 крупнейших абсолютных ошибок (сохраним 7, чтобы был запас)
    top_errors = res_df.sort_values("abs_error", ascending=False).head(7)
    top_errors_path = reports_dir / "top_errors.csv"
    top_errors.to_csv(top_errors_path, index=False, encoding="utf-8-sig")

    # 4. MAE по видам рыб
    mae_species = (
        res_df.groupby("Species")["abs_error"]
        .agg(count="count", mae_g="mean", max_error_g="max")
        .sort_values("mae_g", ascending=False)
        .reset_index()
    )
    mae_species_path = reports_dir / "mae_by_species.csv"
    mae_species.to_csv(mae_species_path, index=False, encoding="utf-8-sig")

    # График MAE по видам
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(mae_species["Species"], mae_species["mae_g"], edgecolor="k", alpha=0.85)
    ax.set_title(f"MAE по видам рыб ({meta['run_name']})")
    ax.set_xlabel("Вид рыбы")
    ax.set_ylabel("MAE, г")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    mae_sp_fig = fig_dir / "mae_by_species.png"
    plt.savefig(mae_sp_fig, dpi=150)
    plt.close()

    # 5. MAE по диапазонам массы
    try:
        res_df["size_bin"] = pd.qcut(res_df["y_true"], q=3, labels=["Мелкие", "Средние", "Крупные"])
    except ValueError:
        res_df["size_bin"] = pd.qcut(res_df["y_true"], q=3, duplicates="drop").astype(str)

    mae_size = (
        res_df.groupby("size_bin", observed=True)
        .agg(
            count=("abs_error", "count"),
            y_min_g=("y_true", "min"),
            y_max_g=("y_true", "max"),
            mae_g=("abs_error", "mean"),
        )
        .reset_index()
    )
    mae_size_path = reports_dir / "mae_by_size.csv"
    mae_size.to_csv(mae_size_path, index=False, encoding="utf-8-sig")

    # 6. Отрицательные / нулевые предсказания
    non_pos = res_df[res_df["y_pred"] <= 0]

    # 7. Корреляции числовых признаков на TRAIN (включая V_proxy для проверки мультиколлинеарности)
    corr_df = add_volume_feature(X_train, vol_col)[cfg["numeric_cols"] + [vol_col]].copy()
    corr_df[target_col] = df.loc[train_idx, target_col].values
    corr_mat = corr_df.corr()
    corr_path = reports_dir / "correlations.csv"
    corr_mat.to_csv(corr_path, encoding="utf-8-sig")

    # Прикрепляем графики и таблицы ошибок к лучшему запуску MLflow
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    with mlflow.start_run(run_id=meta["run_id"]):
        mlflow.log_artifact(str(residuals_path), artifact_path="plots")
        mlflow.log_artifact(str(pvt_path), artifact_path="plots")
        mlflow.log_artifact(str(mae_sp_fig), artifact_path="plots")
        mlflow.log_artifact(str(top_errors_path), artifact_path="error_analysis")
        mlflow.log_artifact(str(mae_species_path), artifact_path="error_analysis")
        mlflow.log_artifact(str(mae_size_path), artifact_path="error_analysis")
        mlflow.log_artifact(str(corr_path), artifact_path="error_analysis")

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)

    print(f"=== АНАЛИЗ ОШИБОК ДЛЯ {meta['run_name']} ===")
    print(f"Проверка метрик: test_mse={m['mse']:.3f}, test_mae={m['mae']:.3f}, test_r2={m['r2']:.4f}")
    print(f"Отрицательных или нулевых прогнозов (y_pred <= 0): {len(non_pos)}")
    if len(non_pos) > 0:
        print(non_pos[["index", "Species", "y_true", "y_pred", "residual"]].round(2).to_string(index=False))

    print("\n=== ТОП-7 КРУПНЕЙШИХ АБСОЛЮТНЫХ ОШИБОК ===")
    print(top_errors[["index", "Species", "Length1", "Length2", "Length3", "Height", "Width", "y_true", "y_pred", "residual", "abs_error"]].round(2).to_string(index=False))

    print("\n=== MAE ПО ВИДАМ РЫБ (ТЕСТ) ===")
    print(mae_species.round(2).to_string(index=False))

    print("\n=== MAE ПО ДИАПАЗОНАМ МАССЫ (ТЕСТ) ===")
    print(mae_size.round(2).to_string(index=False))

    print("\n=== КОРРЕЛЯЦИЯ ЧИСЛОВЫХ ПРИЗНАКОВ НА TRAIN (С V_proxy И Weight) ===")
    print(corr_mat.round(3).to_string())

    print("\nГрафики сохранены в reports/figures/: residuals.png, pred_vs_true.png, mae_by_species.png")


if __name__ == "__main__":
    main()
