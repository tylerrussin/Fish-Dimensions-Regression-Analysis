import json
import re
from pathlib import Path


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
LAB_DIR = Path(__file__).resolve().parent


def prepare_record(record, line_number):
    text = record["text"]
    matches = list(TOKEN_PATTERN.finditer(text))
    tokens = [match.group() for match in matches]
    labels = ["O"] * len(tokens)
    token_by_start = {match.start(): i for i, match in enumerate(matches)}
    token_by_end = {match.end(): i for i, match in enumerate(matches)}

    previous_end = 0
    for entity in sorted(record["entities"], key=lambda item: item["start"]):
        start = entity["start"]
        end = entity["end"]
        label = entity["label"]

        if not 0 <= start < end <= len(text):
            raise ValueError(f"Строка {line_number}: недопустимый диапазон")
        if start < previous_end:
            raise ValueError(f"Строка {line_number}: сущности пересекаются")
        if text[start:end] != entity["text"]:
            raise ValueError(f"Строка {line_number}: фрагмент не совпал")
        if start not in token_by_start or end not in token_by_end:
            raise ValueError(f"Строка {line_number}: граница внутри токена")

        first = token_by_start[start]
        last = token_by_end[end]
        labels[first] = f"B-{label}"
        for i in range(first + 1, last + 1):
            labels[i] = f"I-{label}"

        previous_end = end

    return {
        **record,
        "tokens": tokens,
        "bio_labels": labels,
        "token_offsets": [[match.start(), match.end()] for match in matches],
    }


def main():
    with (LAB_DIR / "corpus.jsonl").open(encoding="utf-8") as source:
        records = [
            prepare_record(json.loads(line), line_number)
            for line_number, line in enumerate(source, start=1)
        ]

    with (LAB_DIR / "corpus_bio.jsonl").open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Проверено и размечено записей: {len(records)}")
    for token, label in zip(records[0]["tokens"], records[0]["bio_labels"]):
        print(f"{token:16} {label}")


if __name__ == "__main__":
    main()
