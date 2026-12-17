"""Mask annotated character spans in synthetic JSONL records."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path


Span = tuple[str, int, int]
ENTITY_TYPES = {
    "ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА",
    "ИДЕНТИФИКАТОР", "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ",
}


def mask_text(text: str, entities: Iterable[Span]) -> str:
    """Replace half-open spans (label, start, end) in original text.

    Overlapping spans become a single interval. Preserve their label when
    all labels agree and use [СКРЫТО] otherwise. Adjacent spans stay separate.
    """
    intervals = []
    for label, start, end in entities:
        if label not in ENTITY_TYPES:
            raise ValueError(f"Неизвестный класс сущности: {label}")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError(f"Недопустимый диапазон сущности: [{start}, {end})")
        intervals.append((start, end, label))

    merged = []
    for start, end, label in sorted(intervals):
        if merged and start < merged[-1][1]:
            previous_start, previous_end, previous_label = merged[-1]
            marker_label = label if label == previous_label else None
            merged[-1] = (previous_start, max(previous_end, end), marker_label)
        else:
            merged.append((start, end, label))

    for start, end, label in reversed(merged):
        marker = f"[{label or 'СКРЫТО'}]"
        text = text[:start] + marker + text[end:]
    return text


def mask_jsonl(source_path: Path, output_path: Path, split: str | None = None) -> int:
    masked_records = []
    with source_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                record = json.loads(line)
                if split is not None and record.get("split") != split:
                    continue
                spans = (
                    (entity["label"], entity["start"], entity["end"])
                    for entity in record["entities"]
                )
                masked = mask_text(record["text"], spans)
                masked_records.append({"line": line_number, "masked_text": masked})
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Ошибка в строке {line_number}: {error}") from error

    with output_path.open("x", encoding="utf-8") as output:
        for record in masked_records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(masked_records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSONL с полями text и entities")
    parser.add_argument("output", type=Path, help="Путь для нового JSONL с масками")
    parser.add_argument("--split", choices=("train", "validation", "test"))
    args = parser.parse_args()

    try:
        count = mask_jsonl(args.source, args.output, args.split)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Замаскировано записей: {count}")


if __name__ == "__main__":
    main()
