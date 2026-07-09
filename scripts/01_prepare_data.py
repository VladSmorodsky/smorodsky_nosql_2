import json
import os
import pandas as pd
from collections import Counter
from tqdm import tqdm

INPUT_FILE = "scripts/arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"

# Стратифікована вибірка, щоб у даних були і свіжі, і старі статті:
#  - блок свіжих cs.LG (для фільтра "reinforcement learning, cs.LG, останні 5 років")
#  - рівномірний зріз по всіх роках (для фільтра "статті до 2015, будь-яка категорія")
RECENT_CSLG_MIN_YEAR = 2021    # "останні 5 років" від 2026
RECENT_CSLG_PER_YEAR = 500     # cs.LG з кожного свіжого року (для прикладу A)
# не більше стількох статей з кожного року (будь-яка категорія)
PER_YEAR_CAP = 300
MAX_RECORDS = 12_000  # запобіжник на розмір вибірки

os.makedirs("data", exist_ok=True)


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last}{first}".strip())
        return ", ".join(parts)
    # Запасний варіант: сирий рядок авторів
    return paper.get("authors", "").replace("\\n", " ")


records = []
seen_ids = set()
per_year = Counter()       # скільки вже взяли з кожного року (для PER_YEAR_CAP)
recent_cslg_year = Counter()  # свіжих cs.LG по роках (для RECENT_CSLG_PER_YEAR)


def make_record(paper: dict, category: str, year: int) -> dict:
    return {
        "id":       paper["id"],
        "title":    paper["title"].replace("\\n", " ").strip(),
        "abstract": paper["abstract"].replace("\\n", " ").strip(),
        "authors":  format_authors(paper),
        "year":     year,
        "category": category,
    }


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Читаємо датасет"):
        if len(records) >= MAX_RECORDS:
            break
        line = line.strip()
        if not line:
            continue
        try:
            paper = json.loads(line)
        except json.JSONDecodeError:
            continue

        abstract = paper.get("abstract", "").strip()
        title = paper.get("title", "").strip()
        # Пропускаємо записи без анотації або заголовка
        if not abstract or not title:
            continue

        paper_id = paper["id"]
        if paper_id in seen_ids:
            continue

        # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
        # Беремо першу як основну
        categories_raw = paper.get("categories", "unknown")
        primary_category = categories_raw.split()[0]
        year = extract_year(paper)

        # Правило 1: свіжі cs.LG, розподілені по роках 2021+ — для прикладу A
        take = False
        if (primary_category == "cs.LG"
                and year >= RECENT_CSLG_MIN_YEAR
                and recent_cslg_year[year] < RECENT_CSLG_PER_YEAR):
            take = True
            recent_cslg_year[year] += 1
        # Правило 2: рівномірний зріз по роках — для прикладу B і різноманіття
        elif per_year[year] < PER_YEAR_CAP:
            take = True

        if not take:
            continue

        per_year[year] += 1
        seen_ids.add(paper_id)
        records.append(make_record(paper, primary_category, year))

df = pd.DataFrame(records)
print(f"\nЗавантажено статей: {len(df)}")
print(f"Свіжих cs.LG (>= {RECENT_CSLG_MIN_YEAR}): {sum(recent_cslg_year.values())}")
print(f"\nРозподіл за роками:")
print(df["year"].value_counts().sort_index())
print(f"\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print(f"\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
