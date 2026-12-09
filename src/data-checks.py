
import pandas as pd
from pathlib import Path


def main():
    # Определяем путь к файлу с данными
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "assets" / "data" / "Fish.csv"

    # Загружаем данные
    df = pd.read_csv(data_path)

    print("=== ПРОВЕРКА ДАННЫХ FISHGROW ===")

    # Размер набора данных
    print("\n1. Размер набора данных:")
    print(f"Строк: {df.shape[0]}")
    print(f"Столбцов: {df.shape[1]}")

    # Типы данных
    print("\n2. Типы данных:")
    print(df.dtypes)

    # Пропущенные значения
    print("\n3. Пропущенные значения:")
    print(df.isnull().sum())

    # Полные дубликаты
    print("\n4. Количество полных дубликатов:")
    print(df.duplicated().sum())

    # Статистика числовых признаков
    print("\n5. Описательная статистика:")
    print(df.describe())

    # Неположительные значения
    print("\n6. Неположительные значения:")
    numeric_df = df.select_dtypes(include="number")
    print((numeric_df <= 0).sum())

    # Проверка последовательности длин
    print("\n7. Проверка длин:")
    invalid_lengths = (
        (df["Length1"] > df["Length2"]) |
        (df["Length2"] > df["Length3"])
    )
    print(f"Нарушений: {invalid_lengths.sum()}")

    # Подозрительные записи с нулевой массой
    print("\n8. Записи с нулевой массой:")
    print(df[df["Weight"] <= 0])


if __name__ == "__main__":
    main()
