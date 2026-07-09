import os
from datetime import date
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
EMBEDDINGS_FILE = "embeddings/embeddings.npy"
PARQUET_FILE = "data/arxiv_subset.parquet"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

model = SentenceTransformer(MODEL_NAME)


def encode_query(text: str) -> list:
    """Encode text query into embedding"""
    return model.encode(text, normalize_embeddings=True).tolist()


# Semantic Search
query = "teaching machines to recognize objects in pictures"
query_vec = encode_query(query)

results = index.query(
    vector=query_vec,
    top_k=TOP_K,
    include_metadata=True,
)

for match in results.matches:
    meta = match.metadata
    abstract = str(meta.get("abstract", ""))[:200]
    print(f"[{match.score:.4f}] {meta['title']} "
          f"({meta['category']}, {int(meta['year'])})")
    print(f"    {abstract}...\n")


def show(title, results):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    if not results.matches:
        print("  (нічого не знайдено)")
        return
    for match in results.matches:
        meta = match.metadata
        abstract = str(meta.get("abstract", ""))[:200]
        print(f"[{match.score:.4f}] {meta['title']} "
              f"({meta['category']}, {int(meta['year'])})")
        print(f"    {abstract}...\n")


query = "reinforcement learning"
query_vec = encode_query(query)

# Example A
min_year = date.today().year - 5
res_a = index.query(
    vector=query_vec,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "$and": [
            {"category": {"$eq": "cs.LG"}},
            {"year": {"$gte": min_year}},
        ]
    },
)
show(f"A: reinforcement learning | cs.LG | year >= {min_year}", res_a)

# Example B
res_b = index.query(
    vector=query_vec,
    top_k=TOP_K,
    include_metadata=True,
    filter={"year": {"$lt": 2015}},
)
show("B: reinforcement learning | year < 2015", res_b)


def summarize(results):
    years = sorted(int(m.metadata["year"]) for m in results.matches)
    cats = sorted({m.metadata["category"] for m in results.matches})
    scores = [m.score for m in results.matches]
    return years, cats, scores


# --- Відмінності видачі A та B (пояснення) --------------------------------
# Запит-вектор в обох прикладах ОДНАКОВИЙ ("reinforcement learning") —
# різниться лише метаданими-фільтр. Тому фільтр вирішує серед яких
# документів шукати - він лише звужує множину кандидатів.

# Висновок: семантичний пошук ранжує за змістом ембеддингів, а фільтр за метаданими.
ya, ca, sa = summarize(res_a)
yb, cb, sb = summarize(res_b)
print(f"\n{'=' * 70}\nПОРІВНЯННЯ\n{'=' * 70}")
print(f"A: роки={ya}  категорії={ca}")
print(f"   score {min(sa):.3f}-{max(sa):.3f}" if sa else "   —")
print(f"B: роки={yb}  категорії={cb}")
print(f"   score {min(sb):.3f}-{max(sb):.3f}" if sb else "   —")


# Порівняння метрик схожості на локальних ембеддингах
# Для одного запиту рахуємо топ-5 за cosine / dot / L2 і порівнюємо видачі.
emb = np.load(EMBEDDINGS_FILE).astype(np.float32)
df = pd.read_parquet(PARQUET_FILE)
assert len(emb) == len(df), "Кількість ембеддингів і записів не збігається"

doc_norms = np.linalg.norm(emb, axis=1)
print(f"\nЛокальних ембеддингів: {emb.shape[0]} x {emb.shape[1]} | "
      f"норма документів ≈ {doc_norms.mean():.3f} "
      f"({'нормалізовані' if np.allclose(doc_norms, 1.0) else 'НЕ нормалізовані'})")

q = model.encode(query, normalize_embeddings=False).astype(
    np.float32)  # (768,)
q_norm = np.linalg.norm(q)

dot = emb @ q                             # скалярний добуток
cosine = dot / (doc_norms * q_norm)       # косинусна схожість
l2 = np.linalg.norm(emb - q, axis=1)      # евклідова відстань


def top_indices(scores, largest):
    """Індекси топ-K: largest=True => найбільші (cos/dot), False => найменші (L2)."""
    order = np.argsort(scores)
    return order[::-1][:TOP_K] if largest else order[:TOP_K]


def show_local(title, idx, scores):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    for rank, i in enumerate(idx, 1):
        row = df.iloc[i]
        print(f"{rank}. [{scores[i]:.4f}] {row['title']} "
              f"({row['category']}, {int(row['year'])})")


idx_cos = top_indices(cosine, largest=True)
idx_dot = top_indices(dot, largest=True)
idx_l2 = top_indices(l2, largest=False)

show_local(f"COSINE similarity — топ-5 (запит: '{query}')", idx_cos, cosine)
show_local(f"DOT product — топ-5 (запит: '{query}')", idx_dot, dot)
show_local(f"L2 distance — топ-5 (запит: '{query}')", idx_l2, l2)

print(f"\n{'=' * 70}\nПОРІВНЯННЯ МЕТРИК\n{'=' * 70}")
print(f"cosine vs dot: спільних {len(set(idx_cos) & set(idx_dot))}/{TOP_K}, "
      f"порядок ідентичний: {list(idx_cos) == list(idx_dot)}")
print(f"cosine vs L2 : спільних {len(set(idx_cos) & set(idx_l2))}/{TOP_K}, "
      f"порядок ідентичний: {list(idx_cos) == list(idx_l2)}")

# Оскільки документи НОРМАЛІЗОВАНІ (||d|| = 1), усі три метрики дають ОДНАКОВЕ
# ранжування, лише в різних шкалах.
# Тобто на одиничній сфері "ближче за косинусом" = "більший добуток" =
# "менша евклідова відстань", тому топ-5 збігається.
# Метрики розійшлися б лише на ненормалізованих ембеддингах: dot завищував би
# довгі вектори, а cosine лишається
# інваріантним до довжини; L2 у такому разі теж розійшовся б із cosine.
