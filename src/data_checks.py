"""Проверки Fish Market и воспроизводимое групповое разбиение."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "assets/data/Fish.csv"
GEOMETRY = ["Length1", "Length2", "Length3", "Height", "Width"]
NUMERIC = ["Weight", *GEOMETRY]
COLUMNS = ["Species", *NUMERIC]
# См. README исходного проекта и подписи ползунков в pages/predictions.py.
UNITS = {**dict.fromkeys(GEOMETRY, "см"), "Weight": "г", "Species": "—"}
# Контроль масштаба для FishGrow, а не универсальные биологические границы.
SOFT_MAX = {"Weight": 5000, "Length1": 100, "Length2": 100,
            "Length3": 120, "Height": 40, "Width": 25}


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df):
    if df.empty or not df.index.is_unique or not df.columns.is_unique or list(df.columns) != COLUMNS:
        raise ValueError(f"Ожидались непустые данные и схема {COLUMNS}")
    for col in NUMERIC:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col}: ожидается числовой тип")
    if not (pd.api.types.is_string_dtype(df["Species"]) or
            isinstance(df["Species"].dtype, pd.CategoricalDtype)):
        raise ValueError("Species: ожидается строковая категория")


def quality_table(df):
    validate_schema(df)
    result = pd.DataFrame({"dtype": df.dtypes.astype(str),
                           "missing": df.isna().sum(),
                           "unique": df.nunique(dropna=False)})
    result["infinite"] = 0
    result["nonpositive"] = 0
    result["range_warning"] = 0
    result.loc[NUMERIC, "infinite"] = np.isinf(df[NUMERIC]).sum()
    result.loc[NUMERIC, "nonpositive"] = (df[NUMERIC] <= 0).sum()
    result.loc[NUMERIC, "range_warning"] = (df[NUMERIC] > pd.Series(SOFT_MAX)).sum()
    return result


def anomaly_flags(df):
    """Флаги по исходным индексам (0 = первая строка после заголовка)."""
    validate_schema(df)
    g = df[GEOMETRY]
    numeric = df[NUMERIC]
    return pd.DataFrame({
        "missing": df.isna().any(axis=1),
        "infinite": np.isinf(numeric).any(axis=1),
        "nonpositive_mass": df.Weight <= 0,
        "nonpositive_geometry": (g <= 0).any(axis=1),
        "length_order": (g.Length1 > g.Length2) | (g.Length2 > g.Length3),
        "geometry_shape_warning": (g.Height > g.Length3) | (g.Width > g.Length3),
        "range_warning": (numeric > pd.Series(SOFT_MAX)).any(axis=1),
        "blank_species": df.Species.astype("string").str.strip().eq("").fillna(False),
        "duplicate_row": df.duplicated(keep=False),
        "duplicate_inputs": df.duplicated(["Species", *GEOMETRY], keep=False)
    }, index=df.index)


def check_measurement_scale(df):
    """Сигнал смены единиц или выхода за рабочую область: не исправляет автоматически."""
    flags = anomaly_flags(df)
    if flags["range_warning"].any():
        raise ValueError("Значения вне рабочего диапазона: проверьте единицы измерения")


def category_counts(df):
    counts = df.Species.value_counts(dropna=False)
    return pd.DataFrame({"n": counts, "share_pct": 100 * counts / len(df),
                         "rare_lt_10": counts < 10})


def near_pairs(df, tol=0.01):
    """Один вид, относительное отличие КАЖДОГО размера <= 1%.
    Масса не используется. Пропущенные и неположительные размеры не сопоставляются.
    Это консервативная эвристика, а не доказательство повторного измерения.
    """
    pairs = []
    for _, sub in df.groupby("Species", dropna=False):
        for i, j in combinations(sub.index, 2):
            a, b = sub.loc[i, GEOMETRY].to_numpy(float), sub.loc[j, GEOMETRY].to_numpy(float)
            if (np.isfinite(a).all() and np.isfinite(b).all() and
                (a > 0).all() and (b > 0).all() and
                np.all(np.abs(a-b) / np.maximum(a, b) <= tol)):
                pairs.append((int(i), int(j)))
    return pairs


def dependency_groups(df, tol=0.01):
    parent = {int(i): int(i) for i in df.index}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = near_pairs(df, tol)
    # Точные совпадения признаков включаем даже при отсутствии допустимой геометрии.
    for _, sub in df.groupby(["Species", *GEOMETRY], dropna=False):
        if len(sub) > 1:
            pairs.extend((int(sub.index[0]), int(j)) for j in sub.index[1:])
    for i, j in pairs:
        parent[root(j)] = root(i)
    return pd.Series({int(i): root(int(i)) for i in df.index}, name="group")


def split_indices(df, random_state=42):
    """5 стратифицированных групповых фолдов: 3 train, 1 val, 1 test.
    Для построения разбиения передаём только Species и геометрию, не Weight.
    """
    inputs = df[["Species", *GEOMETRY]]
    groups = dependency_groups(inputs)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    folds = [inputs.index.to_numpy()[idx] for _, idx in
             splitter.split(inputs, inputs.Species, groups=groups)]
    split = {"train": np.sort(np.concatenate(folds[2:])),
             "validation": np.sort(folds[1]), "test": np.sort(folds[0])}
    assert sorted(np.concatenate(list(split.values()))) == sorted(df.index)
    group_sets = {k: set(groups.loc[v]) for k, v in split.items()}
    for a, b in combinations(split, 2):
        assert not (set(split[a]) & set(split[b]))
        assert not (group_sets[a] & group_sets[b])
    return split, groups


def robust_outliers(df, columns=NUMERIC):
    """Возвращает пороги и флаги IQR/MAD по каждому числовому полю."""
    rows, flags = [], []
    for col in columns:
        x = df[col].replace([np.inf, -np.inf], np.nan)
        q1, q3 = x.quantile([.25, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        median = x.median()
        mad = (x - median).abs().median()
        z = 0.6745 * (x - median) / mad if mad > 0 else pd.Series(np.nan, index=x.index)
        fi, fm = (x < lo) | (x > hi), z.abs() > 3.5
        rows.append({"feature": col, "Q1": q1, "Q3": q3, "IQR": iqr,
                     "lower": lo, "upper": hi, "MAD": mad,
                     "n_IQR": int(fi.sum()), "n_MAD": int(fm.sum())})
        for i in x.index[fi | fm]:
            flags.append({"row": int(i), "csv_line": int(i) + 2, "feature": col,
                          "value": x.loc[i], "IQR": bool(fi.loc[i]), "MAD": bool(fm.loc[i]),
                          "z_MAD": z.loc[i]})
    return pd.DataFrame(rows), pd.DataFrame(flags, columns=[
        "row", "csv_line", "feature", "value", "IQR", "MAD", "z_MAD"])


def main():
    df = load_data()
    split, groups = split_indices(df)
    train = df.loc[split["train"]]
    print("Размер исходной таблицы:", df.shape)
    print("Размеры выборок:", {k: len(v) for k, v in split.items()})
    print("Аудит train (test не анализируется):")
    print(quality_table(train))
    print("Флаги по строкам:\n", anomaly_flags(train).loc[lambda t: t.any(axis=1)])
    print("Виды:\n", category_counts(train))
    print("Почти одинаковые входы без Weight:", near_pairs(df[["Species", *GEOMETRY]]))
    print("Уникальные поля train:", train.columns[train.nunique(dropna=False) == len(train)].tolist())
    print("Явных ID в схеме нет; индекс строки используется только для аудита.")
    check_measurement_scale(train)


if __name__ == "__main__":
    main()
