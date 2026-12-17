import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

from regex_baseline import PATTERNS, find_entities, metrics
from scibert_baseline import (
    BIO_TAGS, ENTITY_TYPES, LAB_DIR, MODEL_ID as SCIBERT_ID, REVISION as SCIBERT_REVISION,
    TAG_IDS, count_spans, decode, extract_features, gold_spans, predict,
    print_table, totals, train_head,
)


MODEL_ID = "cointegrated/rubert-tiny2"
REVISION = "2ce1adccbe025d151d8ea9e0b7b7dae79237db28"
SEED = 42
BATCH_SIZE = 12
MAX_LENGTH = 128
EPOCHS = 16
LEARNING_RATE = 8e-5
WEIGHT_DECAY = 0.01
IGNORE_INDEX = -100


def tokenize_batch(records, tokenizer):
    inputs = tokenizer(
        [record["tokens"] for record in records],
        is_split_into_words=True,
        padding=True,
        return_tensors="pt",
    )
    if inputs["input_ids"].shape[1] > MAX_LENGTH:
        raise ValueError(f"Пакет превышает выбранную длину {MAX_LENGTH}")
    positions = []
    for index, record in enumerate(records):
        word_ids = inputs.word_ids(batch_index=index)
        first = [
            position for position, word in enumerate(word_ids)
            if word is not None and (position == 0 or word_ids[position - 1] != word)
        ]
        if [word_ids[position] for position in first] != list(range(len(record["tokens"]))):
            raise ValueError("Токенизатор пропустил или переставил исходный токен")
        positions.append(first)
    return inputs, positions


def evaluate(model, tokenizer, records):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(records), BATCH_SIZE):
            batch = records[start:start + BATCH_SIZE]
            inputs, positions = tokenize_batch(batch, tokenizer)
            tag_ids = model(**inputs).logits.argmax(dim=-1)
            predictions.extend(
                decode(row[first].tolist(), record["token_offsets"])
                for row, first, record in zip(tag_ids, positions, batch, strict=True)
            )
    return predictions


def fine_tune(model, tokenizer, train, validation):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    gold = [gold_spans(record) for record in validation]
    best_epoch, best_f1, best_state = 0, -1.0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for indices in torch.randperm(len(train)).split(BATCH_SIZE):
            batch = [train[index] for index in indices.tolist()]
            inputs, positions = tokenize_batch(batch, tokenizer)
            # Ignore [CLS], [SEP], padding, and all subtokens after the first.
            labels = torch.full_like(inputs["input_ids"], IGNORE_INDEX)
            for row, (first, record) in enumerate(zip(positions, batch, strict=True)):
                labels[row, first] = torch.tensor([TAG_IDS[tag] for tag in record["bio_labels"]])

            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        predictions = evaluate(model, tokenizer, validation)
        score = metrics(*totals(count_spans(gold, predictions, ENTITY_TYPES)))[2]
        if score > best_f1:
            best_epoch, best_f1 = epoch, score
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 4 == 0:
            print(f"RuBERT, эпоха {epoch}/{EPOCHS}: validation micro-F1 = {score:.3f}", flush=True)

    model.load_state_dict(best_state)
    print(f"Выбрана эпоха {best_epoch}/{EPOCHS}, validation micro-F1 = {best_f1:.3f}", flush=True)


def run_scibert(model_path, train, validation, test):
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    encoder = AutoModel.from_pretrained(model_path, local_files_only=True).eval().requires_grad_(False)
    train_features = extract_features(train, tokenizer, encoder, torch)
    validation_features = extract_features(validation, tokenizer, encoder, torch)
    tags = [tag for record in train for tag in record["bio_labels"]]
    head = train_head(train_features, tags, validation, validation_features, torch, metrics)
    return predict(head, extract_features(test, tokenizer, encoder, torch), test, torch)


def print_comparison(title, expected, predictions, classes):
    print(f"\n{title}")
    print(f"{'Метод':<20} {'TP':>4} {'FP':>4} {'FN':>4} {'micro-P':>8} {'micro-R':>8} {'micro-F1':>9} {'macro-F1':>9}")
    for method, guessed in predictions.items():
        counts = count_spans(expected, guessed, classes)
        tp, fp, fn = totals(counts)
        p, r, micro = metrics(tp, fp, fn)
        macro = sum(metrics(*count)[2] for count in counts.values()) / len(counts)
        print(f"{method:<20} {tp:>4} {fp:>4} {fn:>4} {p:>8.3f} {r:>8.3f} {micro:>9.3f} {macro:>9.3f}")


def main():
    parser = argparse.ArgumentParser(description="Дообучение RuBERT и оценка на test.")
    parser.add_argument("--model-dir", type=Path, help="Папка с исходными весами RuBERT")
    parser.add_argument("--scibert-model-dir", type=Path, help="Добавить SciBERT из локальных весов")
    parser.add_argument("--output-dir", type=Path, help="Куда сохранить модель лучшей эпохи")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    with (LAB_DIR / "corpus_bio.jsonl").open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    train, validation, test = (
        [record for record in records if record["split"] == split]
        for split in ("train", "validation", "test")
    )
    print(
        f"RuBERT {MODEL_ID}@{REVISION}; CPU, torch={torch.__version__}, "
        f"transformers={transformers.__version__}, seed={SEED}, "
        f"batch={BATCH_SIZE}, lr={LEARNING_RATE:g}, epochs={EPOCHS}, "
        f"weight_decay={WEIGHT_DECAY}, max_length={MAX_LENGTH}; "
        f"train={len(train)}, validation={len(validation)}, test={len(test)}",
        flush=True,
    )
    model_path = args.model_dir or MODEL_ID
    model_options = {"local_files_only": True} if args.model_dir else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, **model_options)
    model = AutoModelForTokenClassification.from_pretrained(
        model_path,
        num_labels=len(BIO_TAGS),
        label2id=TAG_IDS,
        id2label=dict(enumerate(BIO_TAGS)),
        **model_options,
    )

    fine_tune(model, tokenizer, train, validation)
    if args.output_dir:
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"Контрольная точка сохранена: {args.output_dir}", flush=True)

    expected = [gold_spans(record) for record in test]
    rubert = evaluate(model, tokenizer, test)
    print_table("RuBERT на test, все 8 классов", count_spans(expected, rubert, ENTITY_TYPES), metrics)
    neural = {"RuBERT": rubert}
    if args.scibert_model_dir:
        print(f"Повторная оценка {SCIBERT_ID}@{SCIBERT_REVISION}", flush=True)
        neural["SciBERT"] = run_scibert(args.scibert_model_dir, train, validation, test)

    print_comparison("Все 8 классов", expected, neural, ENTITY_TYPES)
    regex = [find_entities(record["text"]) for record in test]
    print_comparison("Почта, телефон и полис", expected, {**neural, "Регулярные выражения": regex}, PATTERNS)
    print_table("RuBERT на test, 3 класса правил", count_spans(expected, rubert, PATTERNS), metrics)


if __name__ == "__main__":
    main()
