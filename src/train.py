import json
import random
import time

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline

from src.common import (
    ROOT,
    add_volume_feature,
    build_preprocessor,
    calc_metrics,
    file_sha256,
    get_env_info,
    get_git_commit,
    load_config,
    load_data,
    make_split,
)

SCORING = {
    "mse": "neg_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def run_cv_metrics(estimator, X_train, y_train, kf):
    res = cross_validate(estimator, X_train, y_train, cv=kf, scoring=SCORING, n_jobs=1)
    return {
        "cv_mse_mean": float(-np.mean(res["test_mse"])),
        "cv_mse_std": float(np.std(res["test_mse"])),
        "cv_mae_mean": float(-np.mean(res["test_mae"])),
        "cv_mae_std": float(np.std(res["test_mae"])),
        "cv_r2_mean": float(np.mean(res["test_r2"])),
        "cv_r2_std": float(np.std(res["test_r2"])),
    }


def extract_grid_cv_metrics(cv_results, best_idx):
    return {
        "cv_mse_mean": float(-cv_results["mean_test_mse"][best_idx]),
        "cv_mse_std": float(cv_results["std_test_mse"][best_idx]),
        "cv_mae_mean": float(-cv_results["mean_test_mae"][best_idx]),
        "cv_mae_std": float(cv_results["std_test_mae"][best_idx]),
        "cv_r2_mean": float(cv_results["mean_test_r2"][best_idx]),
        "cv_r2_std": float(cv_results["std_test_r2"][best_idx]),
    }


def get_linear_coefs(pipe, run_name):
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_
    return pd.DataFrame({"feature": names, run_name: coefs})


def log_and_record(
    run_name,
    model_class,
    fitted_pipe,
    X_test_used,
    y_test,
    cv_metrics,
    best_params,
    uses_volume,
    num_cols,
    common_params,
    common_tags,
    runs_dir,
    elapsed_sec,
    budget_info="",
):
    preds = fitted_pipe.predict(X_test_used)
    test_m = calc_metrics(y_test, preds)

    # Сохраняем таблицу прогнозов и остатков для тестовой выборки
    pred_df = pd.DataFrame({
        "index": y_test.index,
        "y_true": y_test.values,
        "y_pred": preds,
        "residual": y_test.values - preds,
        "abs_error": np.abs(y_test.values - preds),
    })
    pred_path = runs_dir / f"predictions_{run_name}.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    metrics_all = {
        **cv_metrics,
        "test_mse": test_m["mse"],
        "test_mae": test_m["mae"],
        "test_r2": test_m["r2"],
        "elapsed_sec": round(elapsed_sec, 4),
    }

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(common_tags)
        mlflow.log_params({
            **common_params,
            "model_class": model_class,
            "uses_volume": uses_volume,
            "numeric_features": ",".join(num_cols),
            "budget": budget_info,
            **{f"hp_{k}": str(v) for k, v in best_params.items()},
        })
        mlflow.log_metrics(metrics_all)
        mlflow.log_artifact(str(pred_path), artifact_path="predictions")
        # В MLflow 3.x имя параметра - name (ранее artifact_path)
        mlflow.sklearn.log_model(fitted_pipe, name="model", serialization_format="cloudpickle")
        run_id = run.info.run_id

    return {
        "run_name": run_name,
        "run_id": run_id,
        "model_class": model_class,
        "best_params": best_params,
        "uses_volume": uses_volume,
        "num_cols": num_cols,
        **metrics_all,
    }, fitted_pipe


def main():
    cfg = load_config()
    seed = cfg["split"]["random_state"]
    random.seed(seed)
    np.random.seed(seed)

    runs_dir = ROOT / "runs"
    models_dir = ROOT / "models"
    runs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df, data_path = load_data(cfg)
    data_sha = file_sha256(data_path)
    git_commit = get_git_commit()
    env_info = get_env_info()

    cat_cols = cfg["categorical_cols"]
    base_num = cfg["numeric_cols"]
    vol_col = cfg["volume_col"]
    vol_num = base_num + [vol_col]

    # Замораживаем разбиение ДО любого подбора признаков и гиперпараметров
    X_train, X_test, y_train, y_test = make_split(df, cfg)
    split_info = {
        "random_state": seed,
        "test_size": cfg["split"]["test_size"],
        "cv_splits": cfg["split"]["cv_splits"],
        "train_indices": [int(i) for i in X_train.index],
        "test_indices": [int(i) for i in X_test.index],
    }
    with open(runs_dir / "split_indices.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)

    X_train_vol = add_volume_feature(X_train, vol_col)
    X_test_vol = add_volume_feature(X_test, vol_col)

    kf = KFold(n_splits=cfg["split"]["cv_splits"], shuffle=True, random_state=seed)

    # Настройка локального MLflow (SQLite-база + папка артефактов внутри runs/)
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    exp_name = cfg["mlflow"]["experiment_name"]
    artifact_loc = (runs_dir / "mlartifacts").resolve().as_uri()
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifact_loc)
    mlflow.set_experiment(exp_name)

    common_params = {
        "test_size": cfg["split"]["test_size"],
        "cv_splits": cfg["split"]["cv_splits"],
        "random_state": seed,
        "data_path": cfg["data_path"],
        "data_sha256": data_sha,
        "categorical_features": ",".join(cat_cols),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    common_tags = {
        "git_commit": git_commit,
        "python_version": env_info["python"],
        "os": env_info["os"],
        "sklearn_version": env_info["sklearn"],
        "pandas_version": env_info["pandas"],
        "mlflow_version": env_info["mlflow"],
    }

    results = []
    fitted_models = {}
    coef_frames = []

    # E0: Наивные базовые решения (среднее и медиана)
    for strat in ("mean", "median"):
        name = f"E0-dummy-{strat}"
        t0 = time.perf_counter()
        pipe = Pipeline([
            ("preprocess", build_preprocessor(cat_cols, base_num)),
            ("model", DummyRegressor(strategy=strat)),
        ])
        cv_m = run_cv_metrics(pipe, X_train, y_train, kf)
        pipe.fit(X_train, y_train)
        dt = time.perf_counter() - t0
        rec, mdl = log_and_record(
            name, "DummyRegressor", pipe, X_test, y_test, cv_m,
            {"strategy": strat}, False, base_num,
            common_params, common_tags, runs_dir, dt, "single_fit",
        )
        results.append(rec)
        fitted_models[name] = mdl

    # E1a: Линейная регрессия (базовые признаки в ColumnTransformer)
    name = "E1-linear"
    t0 = time.perf_counter()
    pipe_lin = Pipeline([
        ("preprocess", build_preprocessor(cat_cols, base_num)),
        ("model", LinearRegression()),
    ])
    cv_m = run_cv_metrics(pipe_lin, X_train, y_train, kf)
    pipe_lin.fit(X_train, y_train)
    dt = time.perf_counter() - t0
    rec, mdl = log_and_record(
        name, "LinearRegression", pipe_lin, X_test, y_test, cv_m,
        {}, False, base_num,
        common_params, common_tags, runs_dir, dt, "single_fit",
    )
    results.append(rec)
    fitted_models[name] = mdl
    coef_frames.append(get_linear_coefs(pipe_lin, name))

    # E1b: Линейная регрессия с log(1 + y) и обратным преобразованием в граммы
    name = "E1-linear-log1p"
    t0 = time.perf_counter()
    pipe_log = TransformedTargetRegressor(
        regressor=Pipeline([
            ("preprocess", build_preprocessor(cat_cols, base_num)),
            ("model", LinearRegression()),
        ]),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    cv_m = run_cv_metrics(pipe_log, X_train, y_train, kf)
    pipe_log.fit(X_train, y_train)
    dt = time.perf_counter() - t0
    rec, mdl = log_and_record(
        name, "TransformedTargetRegressor(LinearRegression,log1p)",
        pipe_log, X_test, y_test, cv_m,
        {"target_transform": "log1p/expm1"}, False, base_num,
        common_params, common_tags, runs_dir, dt, "single_fit",
    )
    results.append(rec)
    fitted_models[name] = mdl

    # E2: Гребневая регрессия (Ridge) с подбором alpha по CV
    name = "E2-ridge"
    t0 = time.perf_counter()
    alphas = cfg["grids"]["ridge_alphas"]
    ridge_grid = GridSearchCV(
        Pipeline([
            ("preprocess", build_preprocessor(cat_cols, base_num)),
            ("model", Ridge()),
        ]),
        param_grid={"model__alpha": alphas},
        cv=kf,
        scoring=SCORING,
        refit="mse",
        n_jobs=1,
    )
    ridge_grid.fit(X_train, y_train)
    dt = time.perf_counter() - t0
    cv_m = extract_grid_cv_metrics(ridge_grid.cv_results_, ridge_grid.best_index_)
    rec, mdl = log_and_record(
        name, "Ridge", ridge_grid.best_estimator_, X_test, y_test, cv_m,
        ridge_grid.best_params_, False, base_num,
        common_params, common_tags, runs_dir, dt,
        f"grid={len(alphas)},cv={cfg['split']['cv_splits']}",
    )
    results.append(rec)
    fitted_models[name] = mdl
    coef_frames.append(get_linear_coefs(ridge_grid.best_estimator_, name))

    # E3: Нелинейная модель (RandomForestRegressor) с небольшой сеткой
    name = "E3-random-forest"
    t0 = time.perf_counter()
    n_est = cfg["grids"]["rf_n_estimators"]
    depths = cfg["grids"]["rf_max_depth"]
    rf_grid = GridSearchCV(
        Pipeline([
            ("preprocess", build_preprocessor(cat_cols, base_num)),
            ("model", RandomForestRegressor(random_state=seed, n_jobs=1)),
        ]),
        param_grid={"model__n_estimators": n_est, "model__max_depth": depths},
        cv=kf,
        scoring=SCORING,
        refit="mse",
        n_jobs=1,
    )
    rf_grid.fit(X_train, y_train)
    dt = time.perf_counter() - t0
    cv_m = extract_grid_cv_metrics(rf_grid.cv_results_, rf_grid.best_index_)
    rec, mdl = log_and_record(
        name, "RandomForestRegressor", rf_grid.best_estimator_, X_test, y_test, cv_m,
        rf_grid.best_params_, False, base_num,
        common_params, common_tags, runs_dir, dt,
        f"grid={len(n_est)*len(depths)},cv={cfg['split']['cv_splits']}",
    )
    results.append(rec)
    fitted_models[name] = mdl

    # E4: Эксперимент с признаком объема V_proxy = Length3 * Height * Width (та же модель Ridge и то же разбиение)
    name = "E4-ridge-volume"
    t0 = time.perf_counter()
    ridge_vol_grid = GridSearchCV(
        Pipeline([
            ("preprocess", build_preprocessor(cat_cols, vol_num)),
            ("model", Ridge()),
        ]),
        param_grid={"model__alpha": alphas},
        cv=kf,
        scoring=SCORING,
        refit="mse",
        n_jobs=1,
    )
    ridge_vol_grid.fit(X_train_vol, y_train)
    dt = time.perf_counter() - t0
    cv_m = extract_grid_cv_metrics(ridge_vol_grid.cv_results_, ridge_vol_grid.best_index_)
    rec, mdl = log_and_record(
        name, "Ridge+V_proxy", ridge_vol_grid.best_estimator_, X_test_vol, y_test, cv_m,
        ridge_vol_grid.best_params_, True, vol_num,
        common_params, common_tags, runs_dir, dt,
        f"grid={len(alphas)},cv={cfg['split']['cv_splits']}",
    )
    results.append(rec)
    fitted_models[name] = mdl
    coef_frames.append(get_linear_coefs(ridge_vol_grid.best_estimator_, name))

    # Таблица сравнения коэффициентов (для проверки мультиколлинеарности)
    coef_df = coef_frames[0]
    for cf in coef_frames[1:]:
        coef_df = coef_df.merge(cf, on="feature", how="outer")
    coef_df.to_csv(runs_dir / "coefficients.csv", index=False, encoding="utf-8-sig")

    # Сводная таблица всех экспериментов
    summary_df = pd.DataFrame(results).sort_values("cv_mse_mean").reset_index(drop=True)
    summary_df.to_csv(runs_dir / "experiments_summary.csv", index=False, encoding="utf-8-sig")

    # Выбираем лучшую модель СТРОГО по CV MSE на обучении (без подглядывания в тест!)
    best_row = summary_df.iloc[0].to_dict()
    best_name = best_row["run_name"]
    joblib.dump(fitted_models[best_name], models_dir / "best_model.joblib")

    meta = {
        **best_row,
        "cat_cols": cat_cols,
        "git_commit": git_commit,
        "data_sha256": data_sha,
        "env": env_info,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "data_rows": int(len(df)),
        "zero_weight_rows": int((df[cfg["target_col"]] <= 0).sum()),
    }
    with open(models_dir / "best_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=== ДАННЫЕ И ОКРУЖЕНИЕ ===")
    print(f"Git commit: {git_commit} | SHA256(Fish.csv): {data_sha}")
    print(f"Строк: {len(df)} (train={len(X_train)}, test={len(X_test)}) | Weight<=0: {meta['zero_weight_rows']}")
    print(f"Окружение: Python {env_info['python']}, sklearn {env_info['sklearn']}, pandas {env_info['pandas']}, mlflow {env_info['mlflow']}")

    print("\n=== ТАБЛИЦА ЭКСПЕРИМЕНТОВ E0-E4 (сортировка по CV MSE) ===")
    cols_show = ["run_name", "cv_mse_mean", "cv_mse_std", "cv_mae_mean", "cv_r2_mean", "test_mse", "test_mae", "test_r2", "best_params"]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print(summary_df[cols_show].round(3).to_string(index=False))

    print(f"\nЛУЧШАЯ МОДЕЛЬ ПО CV MSE: {best_name} (cv_mse={best_row['cv_mse_mean']:.2f}, test_mse={best_row['test_mse']:.2f}, test_mae={best_row['test_mae']:.2f}, test_r2={best_row['test_r2']:.4f})")

    print("\n=== МАСШТАБИРОВАННЫЕ КОЭФФИЦИЕНТЫ (E1 vs E2 vs E4) ===")
    print(coef_df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
