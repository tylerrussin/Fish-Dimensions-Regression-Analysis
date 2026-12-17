import json
import re
from pathlib import Path


PATTERNS = {
    "ПОЧТА": re.compile(
        r"(?<![\w.@+-])(?P<value>[A-Z0-9_%+-]+(?:\.[A-Z0-9_%+-]+)*"
        r"@[A-Z0-9-]+(?:\.[A-Z0-9-]+)*\.[A-Z]{2,})(?![\w@-]|\.[A-Z0-9-])",
        re.IGNORECASE | re.ASCII,
    ),
    "ТЕЛЕФОН": re.compile(
        r"(?<![\w+])(?P<value>\+7[ \t]*(?:\([0-9]{3}\)|[0-9]{3})"
        r"[ \t-]*[0-9]{3}[ \t-]*[0-9]{2}[ \t-]*[0-9]{2})(?!\w|-[0-9])"
    ),
    "ИДЕНТИФИКАТОР": re.compile(
        r"\b(?:полис(?:а|у)?|карточка)[ \t]*(?:[:№—–-][ \t]*)?"
        r"(?P<value>[0-9]{4}[ \t]+[0-9]{6})(?!\w)",
        re.IGNORECASE,
    ),
}


def find_entities(text):
    """Return (label, start, end) tuples with half-open character spans."""
    return {
        (label, *match.span("value"))
        for label, pattern in PATTERNS.items()
        for match in pattern.finditer(text)
    }


def score_records(records):
    counts = {label: [0, 0, 0] for label in PATTERNS}
    negatives = flagged = 0
    for record in records:
        expected = {
            (entity["label"], entity["start"], entity["end"])
            for entity in record["entities"]
            if entity["label"] in PATTERNS
        }
        predicted = find_entities(record["text"])
        for spans, column in (
            (expected & predicted, 0),  # TP
            (predicted - expected, 1),  # FP
            (expected - predicted, 2),  # FN
        ):
            for label, _, _ in spans:
                counts[label][column] += 1

        if not record["entities"]:
            negatives += 1
            flagged += bool(predicted)

    return counts, flagged, negatives


def metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return precision, recall, f1


def print_report(title, records):
    counts, flagged, negatives = score_records(records)
    print(f"\n{title} ({len(records)} записей)")
    print(f"{'Класс':<16} {'TP':>4} {'FP':>4} {'FN':>4} {'P':>7} {'R':>7} {'F1':>7}")
    rows = list(counts.items())
    rows.append(("micro", tuple(map(sum, zip(*counts.values())))))
    for label, (tp, fp, fn) in rows:
        precision, recall, f1 = metrics(tp, fp, fn)
        print(f"{label:<16} {tp:>4} {fp:>4} {fn:>4} {precision:>7.3f} "
              f"{recall:>7.3f} {f1:>7.3f}")

    print(f"Отрицательные записи со срабатыванием: {flagged}/{negatives}")


def main(corpus_path):
    with corpus_path.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    test_records = [record for record in records if record["split"] == "test"]
    print_report("Весь корпус", records)
    print_report("Тестовая выборка", test_records)


if __name__ == "__main__":
    main(Path(__file__).resolve().with_name("corpus.jsonl"))
