import json


def make_record(parts):
    text = ""
    entities = []

    for fragment, label in parts:
        start = len(text)
        text += fragment

        if label is not None:
            entities.append({
                "start": start,
                "end": len(text),
                "label": label,
                "text": fragment,
            })

    return {"text": text, "entities": entities}

from collections import Counter
from random import Random
from string import Formatter

SEED = 42
rng = Random(SEED)

# У каждой группы свой шаблон записи с сущностями
# и свой шаблон записи без персональных сведений.
templates = [
    (
        "Приём {ДАТА}. Пациент {ИМЯ}, {ВОЗРАСТ}. Телефон {ТЕЛЕФОН}. "
        "Почта {ПОЧТА}. Полис {ИДЕНТИФИКАТОР}. {МЕСТО}, {ОРГАНИЗАЦИЯ}.",
        "Боль сохраняется {n} суток. Назначено наблюдение.",
    ),
    (
        "{ОРГАНИЗАЦИЯ}, {МЕСТО}\n"
        "Пациент: {ИМЯ}\nВозраст: {ВОЗРАСТ}\nДата: {ДАТА}\n"
        "Полис: {ИДЕНТИФИКАТОР}\nСвязь: {ТЕЛЕФОН}, {ПОЧТА}",
        "За сутки отмечено {n} эпизодов кашля.",
    ),
    (
        "Карточка {ИДЕНТИФИКАТОР} оформлена {ДАТА} в {ОРГАНИЗАЦИЯ}. "
        "Место: {МЕСТО}. Имя: {ИМЯ}. Возраст: {ВОЗРАСТ}. "
        "Для связи: {ПОЧТА} или {ТЕЛЕФОН}.",
        "В карте отмечено {n} жалоб общего характера.",
    ),
    (
        "Контакты для записи: {ТЕЛЕФОН}; {ПОЧТА}. "
        "На {ДАТА} зарегистрирован приём. ФИО: {ИМЯ}, возраст: {ВОЗРАСТ}, "
        "полис: {ИДЕНТИФИКАТОР}. Адрес учреждения: {МЕСТО}, {ОРГАНИЗАЦИЯ}.",
        "После нагрузки пациент отдыхал {n} минут.",
    ),
    (
        "Сведения о пациенте — {ИМЯ} ({ВОЗРАСТ}). "
        "Учреждение — {ОРГАНИЗАЦИЯ}, город — {МЕСТО}. "
        "Дата осмотра — {ДАТА}. Полис — {ИДЕНТИФИКАТОР}. "
        "Обратная связь — {ПОЧТА}, {ТЕЛЕФОН}.",
        "Сделано {n} измерения с равными интервалами.",
    ),
    (
        "Дата обращения {ДАТА}; место {МЕСТО}; учреждение {ОРГАНИЗАЦИЯ}; "
        "возраст {ВОЗРАСТ}; имя {ИМЯ}; телефон {ТЕЛЕФОН}; "
        "электронная почта {ПОЧТА}; номер полиса {ИДЕНТИФИКАТОР}.",
        "Упражнение повторено {n} раза.",
    ),
    (
        "Для {ИМЯ} подготовлена выписка от {ДАТА}. "
        "Полис {ИДЕНТИФИКАТОР}, возраст {ВОЗРАСТ}. "
        "Место выдачи: {ОРГАНИЗАЦИЯ} ({МЕСТО}). "
        "Телефон и почта: {ТЕЛЕФОН}, {ПОЧТА}.",
        "Пульс оценивали каждые {n} минуты.",
    ),
    (
        "Куда отправить памятку: {ПОЧТА}. Контактный номер: {ТЕЛЕФОН}. "
        "ФИО: {ИМЯ}. Осмотр: {ДАТА}. Возраст: {ВОЗРАСТ}. "
        "Номер полиса: {ИДЕНТИФИКАТОР}. Кабинет: {ОРГАНИЗАЦИЯ}, {МЕСТО}.",
        "Состояние оценено на {n} балла по учебной шкале.",
    ),
    (
        "Город {МЕСТО}. В {ОРГАНИЗАЦИЯ} внесена отметка от {ДАТА} "
        "по полису {ИДЕНТИФИКАТОР}. Имя указано как {ИМЯ}. "
        "Возраст {ВОЗРАСТ}. Связаться можно по {ТЕЛЕФОН} или {ПОЧТА}.",
        "Указано {n} мл раствора в учебной записи.",
    ),
    (
        "Полис: {ИДЕНТИФИКАТОР}\nПациент и возраст: {ИМЯ}, {ВОЗРАСТ}\n"
        "Приём {ДАТА}: {МЕСТО}, {ОРГАНИЗАЦИЯ}\n"
        "Эл. почта: {ПОЧТА}\nТел.: {ТЕЛЕФОН}",
        "Симптомы появились через {n} часа после нагрузки.",
    ),
]

names = ["Вымыслов И. И.", "Примерова Анна-Мария", "Учебников Пётр"]
places = ["г. Примерск", "пос. Учебный", "г. Вымышленск"]
organizations = ["ГБУЗ «Учебная больница»", "Клиника «Пример»"]

# Распределяем целые группы шаблонов между выборками.
group_ids = list(range(len(templates)))
rng.shuffle(group_ids)
split_by_group = dict(
    zip(group_ids, ["train"] * 6 + ["validation"] * 2 + ["test"] * 2)
)

records = []

for group_id, (positive, negative) in enumerate(templates):
    for variant in range(12):
        number = group_id * 12 + variant
        name = rng.choice(names)

        # У шаблона «Для ...» имя стоит в родительном падеже.
        if positive.startswith("Для {ИМЯ}"):
            name = "Вымыслова И. И."

        values = {
            "ИМЯ": name,
            "ДАТА": rng.choice(["12.03.2026", "2026-04-18", "3 мая 2026"]),
            "ТЕЛЕФОН": f"+7 (000) 000-{number // 100:02d}-{number % 100:02d}",
            "ПОЧТА": f"patient{number:03d}@example.org",
            "ИДЕНТИФИКАТОР": f"0000 {number:06d}",
            "МЕСТО": rng.choice(places),
            "ОРГАНИЗАЦИЯ": rng.choice(organizations),
            "ВОЗРАСТ": rng.choice(["18 лет", "21 год", "84 года", "87 лет"]),
        }

        parts = []
        for literal, label, _, _ in Formatter().parse(positive):
            parts.append((literal, None))
            if label is not None:
                parts.append((values[label], label))

        record = make_record(parts)
        record.update(group_id=group_id, split=split_by_group[group_id])
        records.append(record)

    for n in (2, 3, 4):
        record = make_record([(negative.format(n=n), None)])
        record.update(group_id=group_id, split=split_by_group[group_id])
        records.append(record)

counts = Counter(
    entity["label"]
    for record in records
    for entity in record["entities"]
)

with open("corpus.jsonl", "w", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Всего записей:", len(records))
print("Без сущностей:", sum(not record["entities"] for record in records))
print("По выборкам:", dict(Counter(record["split"] for record in records)))
print("По классам:", dict(counts))