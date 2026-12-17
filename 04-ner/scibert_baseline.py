import argparse
import json
from pathlib import Path


LAB_DIR = Path(__file__).resolve().parent
MODEL_ID = "allenai/scibert_scivocab_uncased"
REVISION = "24f92d3"
SEED = 42
ENCODER_BATCH_SIZE = 8
MAX_LENGTH = 128
EPOCHS = 30
LEARNING_RATE = 0.003

ENTITY_TYPES = (
    "ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА",
    "ИДЕНТИФИКАТОР", "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ",
)
BIO_TAGS = ("O",) + tuple(
    f"{prefix}-{label}" for label in ENTITY_TYPES for prefix in ("B", "I")
)
TAG_IDS = {tag: index for index, tag in enumerate(BIO_TAGS)}


def decode(tag_ids, offsets):
    """Convert first-subtoken BIO predictions to original character spans."""
    spans = set()
    label = None
    for tag_id, (start, end) in zip(tag_ids, offsets, strict=True):
        prefix, _, next_label = BIO_TAGS[tag_id].partition("-")
        if prefix == "I" and next_label == label:
            span_end = end
            continue
        if label is not None:
            spans.add((label, span_start, span_end))
        label = next_label or None
        span_start, span_end = start, end
    if label is not None:
        spans.add((label, span_start, span_end))
    return spans


def gold_spans(record):
    return {(e["label"], e["start"], e["end"]) for e in record["entities"]}


def count_spans(expected, predicted, labels):
    counts = {label: [0, 0, 0] for label in labels}
    for gold, pred in zip(expected, predicted, strict=True):
        for spans, column in ((gold & pred, 0), (pred - gold, 1), (gold - pred, 2)):
            for label, _, _ in spans:
                if label in counts:
                    counts[label][column] += 1
    return counts


def totals(counts):
    return tuple(map(sum, zip(*counts.values(), strict=True)))


def print_table(title, counts, score):
    print(f"\n{title}")
    print(f"{'Класс':<16} {'TP':>4} {'FP':>4} {'FN':>4} {'P':>7} {'R':>7} {'F1':>7}")
    for label, (tp, fp, fn) in [*counts.items(), ("micro", totals(counts))]:
        p, r, f1 = score(tp, fp, fn)
        print(f"{label:<16} {tp:>4} {fp:>4} {fn:>4} {p:>7.3f} {r:>7.3f} {f1:>7.3f}")


def extract_features(records, tokenizer, encoder, torch):
    """Keep one contextual vector per input token, at its first subtoken."""
    features = []
    with torch.no_grad():
        for start in range(0, len(records), ENCODER_BATCH_SIZE):
            batch = records[start:start + ENCODER_BATCH_SIZE]
            encodings = tokenizer(
                [record["tokens"] for record in batch],
                is_split_into_words=True,
                padding=True,
                return_tensors="pt",
            )
            if encodings["input_ids"].shape[1] > MAX_LENGTH:
                raise ValueError(f"Пакет превышает выбранную длину {MAX_LENGTH}")
            hidden = encoder(**encodings).last_hidden_state
            for index, record in enumerate(batch):
                word_ids = encodings.word_ids(batch_index=index)
                first = [
                    position for position, word in enumerate(word_ids)
                    if word is not None and (position == 0 or word_ids[position - 1] != word)
                ]
                if [word_ids[position] for position in first] != list(range(len(record["tokens"]))):
                    raise ValueError("Токенизатор пропустил или переставил исходный токен")
                features.append(hidden[index, first].clone())
    return features


def predict(head, features, records, torch):
    with torch.no_grad():
        return [
            decode(head(vectors).argmax(dim=-1).tolist(), record["token_offsets"])
            for vectors, record in zip(features, records, strict=True)
        ]


def train_head(features, tags, validation, validation_features, torch, score):
    x_train = torch.cat(features)
    y_train = torch.tensor([TAG_IDS[tag] for tag in tags], dtype=torch.long)
    head = torch.nn.Linear(x_train.shape[-1], len(BIO_TAGS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    gold = [gold_spans(record) for record in validation]
    best_f1, best_epoch, best_params = -1.0, 0, None

    for epoch in range(1, EPOCHS + 1):
        for indices in torch.randperm(len(y_train)).split(128):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(head(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()

        predictions = predict(head, validation_features, validation, torch)
        _, _, f1 = score(*totals(count_spans(gold, predictions, ENTITY_TYPES)))
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_params = {name: value.detach().clone() for name, value in head.state_dict().items()}

    head.load_state_dict(best_params)
    print(f"Validation micro-F1: {best_f1:.3f}, эпоха {best_epoch}/{EPOCHS}", flush=True)
    return head


def main():
    parser = argparse.ArgumentParser(description="Оценка SciBERT и правил на одной test-выборке.")
    parser.add_argument("--model-dir", type=Path, help="Папка с локальными весами SciBERT")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    from regex_baseline import PATTERNS, find_entities, metrics

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    with (LAB_DIR / "corpus_bio.jsonl").open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    train, validation, test = (
        [record for record in records if record["split"] == split]
        for split in ("train", "validation", "test")
    )
    print(
        f"SciBERT: {MODEL_ID}@{REVISION}; CPU; torch {torch.__version__}; "
        f"transformers {transformers.__version__}; seed={SEED}",
        flush=True,
    )
    model_path = args.model_dir or MODEL_ID
    model_options = {"local_files_only": True} if args.model_dir else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, **model_options)
    encoder = AutoModel.from_pretrained(model_path, **model_options).eval().requires_grad_(False)

    print(f"Извлекаю признаки: train={len(train)}, validation={len(validation)}", flush=True)
    train_features = extract_features(train, tokenizer, encoder, torch)
    validation_features = extract_features(validation, tokenizer, encoder, torch)
    tags = [tag for record in train for tag in record["bio_labels"]]
    head = train_head(train_features, tags, validation, validation_features, torch, metrics)

    print(f"Итоговая оценка: test={len(test)}", flush=True)
    scibert = predict(head, extract_features(test, tokenizer, encoder, torch), test, torch)
    regex = [find_entities(record["text"]) for record in test]
    expected = [gold_spans(record) for record in test]

    print_table("SciBERT, все 8 классов", count_spans(expected, scibert, ENTITY_TYPES), metrics)
    print_table("SciBERT, 3 класса правил", count_spans(expected, scibert, PATTERNS), metrics)
    print_table("Регулярные выражения, те же 3 класса", count_spans(expected, regex, PATTERNS), metrics)


if __name__ == "__main__":
    main()
