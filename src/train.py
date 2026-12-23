
import json
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Настройки проекта

ROOT = Path(__file__).resolve().parent.parent

TARGET = "Weight"

CATEGORICAL_FEATURES = ["Species"]

ALL_NUMERIC_FEATURES = [
    "Length1",
    "Length2",
    "Length3",
    "Height",
    "Width",
    "Volume",
]

RANDOM_STATE = 42

CV = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

SCORING = {
    "mse": "neg_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


# Загрузка данных и разбиения

def load_data():
    """Загружает данные и ранее зафиксированное разбиение."""

    with open(
        ROOT / "configs" / "lab02.json",
        encoding="utf-8-sig"
    ) as file:
        config = json.load(file)

    data_path = ROOT / config["dataset_path"]
    df = pd.read_csv(data_path)

    with open(data_path, "rb") as file:
        data_hash = hashlib.sha256(file.read()).hexdigest()

    with open(
        ROOT / "configs" / "split_indices.json",
        encoding="utf-8"
    ) as file:
        split = json.load(file)

    if data_hash != split["dataset_sha256"]:
        raise ValueError(
            "Хеш датасета изменился! Проверьте исходный файл Fish.csv."
        )

    df["Volume"] = (
        df["Length3"] *
        df["Height"] *
        df["Width"]
    )

    train_indices = split["train_indices"]
    test_indices = split["test_indices"]

    assert not set(train_indices).intersection(test_indices)

    X = df[ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]

    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    return X_train, X_test, y_train, y_test, data_hash


# Построение конвейера предобработки и модели

def build_pipeline(numeric_features, categorical_features, estimator):
    """Создаёт конвейер предобработки и обучения модели."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", estimator),
    ])


# Получение Git-коммита

def get_git_commit():
    """Получает идентификатор текущего Git-коммита."""

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            universal_newlines=True
        ).strip()

    except Exception:
        return "unknown"


# Расчёт метрик регрессии

def calculate_metrics(y_true, predictions):
    """Вычисляет основные метрики регрессии."""

    return {
        "mse": mean_squared_error(y_true, predictions),
        "mae": mean_absolute_error(y_true, predictions),
        "r2": r2_score(y_true, predictions),
    }


# Сохранение артефактов в MLflow

def log_artifacts(model, X_test, y_test, predictions, run_name):
    """Сохраняет модель, таблицу прогнозов и диагностические графики."""

    with TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)

        predictions_df = X_test.copy()
        predictions_df["Actual_Weight"] = y_test
        predictions_df["Predicted_Weight"] = predictions
        predictions_df["Residual"] = y_test - predictions

        predictions_df["Absolute_Error"] = abs(
            predictions_df["Residual"]
        )

        csv_path = temp_dir / "predictions.csv"
        predictions_df.to_csv(csv_path, index=True)

        mlflow.log_artifact(str(csv_path))

        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, predictions)

        plt.xlabel("Фактический вес")
        plt.ylabel("Предсказанный вес")
        plt.title("Фактические и предсказанные значения")

        min_value = min(y_test.min(), predictions.min())
        max_value = max(y_test.max(), predictions.max())

        plt.plot(
            [min_value, max_value],
            [min_value, max_value],
            linestyle="--"
        )

        plt.tight_layout()

        actual_path = temp_dir / "actual_vs_predicted.png"
        plt.savefig(actual_path)
        plt.close()

        mlflow.log_artifact(str(actual_path))

        residuals = y_test - predictions

        plt.figure(figsize=(8, 6))
        plt.scatter(predictions, residuals)
        plt.axhline(y=0, linestyle="--")

        plt.xlabel("Предсказанный вес")
        plt.ylabel("Остатки")
        plt.title("График остатков")

        plt.tight_layout()

        residual_path = temp_dir / "residuals.png"
        plt.savefig(residual_path)
        plt.close()

        mlflow.log_artifact(str(residual_path))

    mlflow.sklearn.log_model(
        model,
        artifact_path="model"
    )


# Запуск и оценка эксперимента

def run_experiment(
    name,
    pipeline,
    X_train,
    X_test,
    y_train,
    y_test,
    data_hash,
    search=None,
    feature_description=""
):
    """Обучает модель, оценивает её и записывает эксперимент в MLflow."""

    with mlflow.start_run(run_name=name):

        mlflow.log_params({
            "random_state": RANDOM_STATE,
            "cv_folds": 5,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "features": feature_description,
        })

        mlflow.set_tags({
            "dataset_sha256": data_hash,
            "git_commit": get_git_commit(),
            "experiment": name,
        })

        if search is not None:
            search.fit(X_train, y_train)
            model = search.best_estimator_

            print("\nЛучшие параметры:", search.best_params_)

            mlflow.log_params({
                "best_" + key: value
                for key, value in search.best_params_.items()
            })

            best_index = search.best_index_
            cv_results = search.cv_results_

            cv_mse = -cv_results["mean_test_mse"][best_index]
            cv_mse_std = cv_results["std_test_mse"][best_index]
            cv_mae = -cv_results["mean_test_mae"][best_index]
            cv_r2 = cv_results["mean_test_r2"][best_index]

        else:
            model = pipeline

            cv_results = cross_validate(
                model,
                X_train,
                y_train,
                cv=CV,
                scoring=SCORING,
                n_jobs=1
            )

            cv_mse = -cv_results["test_mse"].mean()
            cv_mse_std = cv_results["test_mse"].std()
            cv_mae = -cv_results["test_mae"].mean()
            cv_r2 = cv_results["test_r2"].mean()

        mlflow.log_metrics({
            "cv_mse": cv_mse,
            "cv_mse_std": cv_mse_std,
            "cv_mae": cv_mae,
            "cv_r2": cv_r2,
        })

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        test_metrics = calculate_metrics(y_test, predictions)

        mlflow.log_metrics({
            "test_mse": test_metrics["mse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],
        })

        log_artifacts(
            model,
            X_test,
            y_test,
            predictions,
            name
        )

        print("\nCV MSE:", round(cv_mse, 3))
        print("CV MAE:", round(cv_mae, 3))
        print("CV R²:", round(cv_r2, 3))

        print("\nTest MSE:", round(test_metrics["mse"], 3))
        print("Test MAE:", round(test_metrics["mae"], 3))
        print("Test R²:", round(test_metrics["r2"], 3))

        return {
            "name": name,
            "cv_mse": cv_mse,
            "cv_mse_std": cv_mse_std,
            "cv_mae": cv_mae,
            "cv_r2": cv_r2,
            "test_mse": test_metrics["mse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],
            "model": model,
        }


if __name__ == "__main__":

    # Настройка MLflow

    mlflow.set_tracking_uri(
        (ROOT / "mlruns").resolve().as_uri()
    )

    experiment_name = "FishGrow_Lab02"

    experiment = mlflow.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:
        mlflow.create_experiment(experiment_name)

    mlflow.set_experiment(experiment_name)

    X_train, X_test, y_train, y_test, data_hash = load_data()

    results = []

    # E0: базовые модели

    print("\n  E0: BASELINE  ")

    with mlflow.start_run(run_name="E0_baseline"):

        mean_prediction = [y_train.mean()] * len(y_test)
        median_prediction = [y_train.median()] * len(y_test)

        mean_metrics = calculate_metrics(
            y_test,
            mean_prediction
        )

        median_metrics = calculate_metrics(
            y_test,
            median_prediction
        )

        print("\nСреднее:")

        for metric, value in mean_metrics.items():
            print(metric.upper(), round(value, 3))

        print("\nМедиана:")

        for metric, value in median_metrics.items():
            print(metric.upper(), round(value, 3))

        mlflow.log_params({
            "baseline_mean": y_train.mean(),
            "baseline_median": y_train.median(),
        })

        mlflow.log_metrics({
            "mean_test_mse": mean_metrics["mse"],
            "mean_test_mae": mean_metrics["mae"],
            "mean_test_r2": mean_metrics["r2"],
            "median_test_mse": median_metrics["mse"],
            "median_test_mae": median_metrics["mae"],
            "median_test_r2": median_metrics["r2"],
        })

        mlflow.set_tags({
            "dataset_sha256": data_hash,
            "git_commit": get_git_commit(),
            "experiment": "E0_baseline",
        })

    # E1: линейная регрессия

    print("\n  E1: LINEAR REGRESSION  ")

    linear_pipeline = build_pipeline(
        ALL_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        LinearRegression()
    )

    result = run_experiment(
        "E1_linear_regression",
        linear_pipeline,
        X_train,
        X_test,
        y_train,
        y_test,
        data_hash,
        feature_description=(
            "Volume, Length1, Length2, Length3, "
            "Height, Width, Species"
        )
    )

    results.append(result)

    # E2: Ridge-регрессия

    print("\n  E2: RIDGE  ")

    ridge_pipeline = build_pipeline(
        ALL_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        Ridge()
    )

    ridge_search = GridSearchCV(
        ridge_pipeline,
        {
            "regressor__alpha": [
                0.01,
                0.1,
                1,
                10,
                100,
                1000
            ]
        },
        cv=CV,
        scoring=SCORING,
        refit="mse",
        n_jobs=1
    )

    result = run_experiment(
        "E2_ridge",
        ridge_pipeline,
        X_train,
        X_test,
        y_train,
        y_test,
        data_hash,
        search=ridge_search,
        feature_description=(
            "Volume, Length1, Length2, Length3, "
            "Height, Width, Species"
        )
    )

    results.append(result)

    # E3: случайный лес

    print("\n  E3: RANDOM FOREST  ")

    forest_pipeline = build_pipeline(
        ALL_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    )

    forest_search = GridSearchCV(
        forest_pipeline,
        {
            "regressor__n_estimators": [100, 200],
            "regressor__max_depth": [None, 5, 10],
            "regressor__min_samples_leaf": [1, 2],
        },
        cv=CV,
        scoring=SCORING,
        refit="mse",
        n_jobs=1
    )

    result = run_experiment(
        "E3_random_forest",
        forest_pipeline,
        X_train,
        X_test,
        y_train,
        y_test,
        data_hash,
        search=forest_search,
        feature_description=(
            "Volume, Length1, Length2, Length3, "
            "Height, Width, Species"
        )
    )

    results.append(result)

    # E4: эксперимент с сокращённым набором признаков

    print("\n  E4: FEATURE EXPERIMENT  ")

    reduced_numeric_features = [
        "Height",
        "Width",
        "Volume",
    ]

    reduced_X_train = X_train[
        reduced_numeric_features + CATEGORICAL_FEATURES
    ]

    reduced_X_test = X_test[
        reduced_numeric_features + CATEGORICAL_FEATURES
    ]

    reduced_pipeline = build_pipeline(
        reduced_numeric_features,
        CATEGORICAL_FEATURES,
        LinearRegression()
    )

    result = run_experiment(
        "E4_reduced_features",
        reduced_pipeline,
        reduced_X_train,
        reduced_X_test,
        y_train,
        y_test,
        data_hash,
        feature_description="Height, Width, Volume, Species"
    )

    results.append(result)

    # Сравнение экспериментов

    print("\n  MODEL COMPARISON  ")

    results_df = pd.DataFrame([
        {
            key: value
            for key, value in result.items()
            if key != "model"
        }
        for result in results
    ])

    results_df = results_df.sort_values("cv_mse")

    print(results_df.to_string(index=False))

    best_result = min(
        results,
        key=lambda item: item["cv_mse"]
    )

    best_model = best_result["model"]

    # Сохранение лучшей модели

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    model_path = models_dir / "best_model.joblib"

    joblib.dump(best_model, model_path)

    # Сохранение результатов экспериментов

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    results_path = reports_dir / "lab02_results.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\nЛучшая модель по CV MSE:", best_result["name"])
    print("CV MSE:", round(best_result["cv_mse"], 3))
    print("Модель сохранена:", model_path)
    print("Результаты сохранены:", results_path)

    # Проверка прогнозов

    best_predictions = best_model.predict(X_test)

    assert len(best_predictions) == len(X_test)

    assert pd.Series(best_predictions).map(
        lambda value: (
            pd.notna(value)
            and abs(value) != float("inf")
        )
    ).all()

    print("\nКоличество прогнозов:", len(best_predictions))
    print("Все прогнозы конечны: True")

    print("\nВсе эксперименты завершены.")
