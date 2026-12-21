
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parent.parent


def load_test_data():
    """Загружает тестовую выборку."""

    df = pd.read_csv(ROOT / "assets" / "data" / "Fish.csv")

    df["Volume"] = df["Length3"] * df["Height"] * df["Width"]

    with open(
        ROOT / "configs" / "split_indices.json",
        encoding="utf-8"
    ) as file:
        import json
        split = json.load(file)

    test_indices = split["test_indices"]

    X_test = df.loc[test_indices].drop(columns=["Weight"])
    y_test = df.loc[test_indices, "Weight"]

    return X_test, y_test


def main():
    """Проводит анализ ошибок лучшей модели."""

    model_path = ROOT / "models" / "best_model.joblib"
    model = joblib.load(model_path)

    X_test, y_test = load_test_data()

    predictions = model.predict(X_test)

    results = X_test.copy()
    results["Actual_Weight"] = y_test
    results["Predicted_Weight"] = predictions
    results["Residual"] = y_test - predictions
    results["Absolute_Error"] = abs(results["Residual"])

    print("\nМетрики модели:")

    print("MAE:", round(mean_absolute_error(y_test, predictions), 3))
    print("MSE:", round(mean_squared_error(y_test, predictions), 3))
    print("R2:", round(r2_score(y_test, predictions), 3))

    print("\nПять самых больших ошибок:")

    largest_errors = results.nlargest(5, "Absolute_Error")

    print(
        largest_errors[
            [
                "Species",
                "Actual_Weight",
                "Predicted_Weight",
                "Absolute_Error",
            ]
        ].to_string()
    )

    print("\nMAE по видам рыб:")

    species_mae = results.groupby("Species").apply(
        lambda group: mean_absolute_error(
            group["Actual_Weight"],
            group["Predicted_Weight"]
        )
    )

    print(species_mae.round(3).to_string())

    print("\nMAE по диапазонам веса:")

    results["Weight_Range"] = pd.cut(
        results["Actual_Weight"],
        bins=[-1, 100, 300, 600, float("inf")],
        labels=["до 100 г", "100–300 г", "300–600 г", "более 600 г"]
    )

    weight_mae = results.groupby(
        "Weight_Range",
        observed=False
    ).apply(
        lambda group: mean_absolute_error(
            group["Actual_Weight"],
            group["Predicted_Weight"]
        ) if len(group) > 0 else float("nan")
    )

    print(weight_mae.round(3).to_string())

    print("\nПроверка прогнозов:")

    negative_predictions = (predictions < 0).sum()

    print("Отрицательных прогнозов:", negative_predictions)

    print("Некорректных прогнозов:", (~pd.Series(predictions).map(
        lambda value: pd.notna(value) and abs(value) != float("inf")
    )).sum())

    reports_dir = ROOT / "reports"
    figures_dir = reports_dir / "figures"

    figures_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        reports_dir / "lab02_error_analysis.csv",
        index=True
    )

    largest_errors.to_csv(
        reports_dir / "lab02_largest_errors.csv",
        index=True
    )

    # График фактических и предсказанных значений

    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, predictions)

    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Фактический вес")
    plt.ylabel("Предсказанный вес")
    plt.title("Фактические и предсказанные значения")

    plt.tight_layout()

    plt.savefig(figures_dir / "lab02_actual_vs_predicted.png")
    plt.close()

    # График остатков

    plt.figure(figsize=(8, 6))

    plt.scatter(predictions, results["Residual"])
    plt.axhline(y=0, linestyle="--")

    plt.xlabel("Предсказанный вес")
    plt.ylabel("Остатки")
    plt.title("Анализ остатков")

    plt.tight_layout()

    plt.savefig(figures_dir / "lab02_residuals.png")
    plt.close()

    print("\nРезультаты сохранены:")
    print(reports_dir / "lab02_error_analysis.csv")
    print(reports_dir / "lab02_largest_errors.csv")
    print(figures_dir / "lab02_actual_vs_predicted.png")
    print(figures_dir / "lab02_residuals.png")


if __name__ == "__main__":
    main()
