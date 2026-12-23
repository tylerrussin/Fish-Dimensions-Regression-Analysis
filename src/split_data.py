import json
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "configs" / "lab02.json", encoding="utf-8-sig") as file:
    config = json.load(file)

data_path = ROOT / config["dataset_path"]
df = pd.read_csv(data_path)

train_indices, test_indices = train_test_split(
    df.index.tolist(),
    test_size=config["test_size"],
    random_state=config["random_state"],
    stratify=df[config["stratify_column"]]
)

with open(data_path, "rb") as file:
    data_hash = hashlib.sha256(file.read()).hexdigest()

split = {
    "random_state": config["random_state"],
    "test_size": config["test_size"],
    "train_indices": train_indices,
    "test_indices": test_indices,
    "dataset_sha256": data_hash
}

output_path = ROOT / "configs" / "split_indices.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(split, file, indent=4)

print("Разбиение сохранено:", output_path)
print("Обучающая выборка:", len(train_indices))
print("Тестовая выборка:", len(test_indices))
print("Пересечение индексов:", len(set(train_indices) & set(test_indices)))
print("SHA-256:", data_hash)
