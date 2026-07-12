import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

PARQUET_FILE = "data/arxiv_subset.parquet"
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
TOP_N_ARTICLES = 30

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"

FIXED_WORDS = 60
FIXED_OVERLAP = 15
SEMANTIC_MAX_WORDS = 60

UPSERT_BATCH = 100
EMBED_BATCH = 64

TEST_QUERIES = [
    "reinforcement learning",
    "neural network image recognition",
    "quantum error correction",
]

df = pd.read_parquet(PARQUET_FILE)
df["abstract_len"] = df["abstract"].str.split().str.len()
longest = df.sort_values("abstract_len", ascending=False).head(TOP_N_ARTICLES)
print(f"Обрано {len(longest)} статей. Довжина анотацій (слів): "
      f"{longest['abstract_len'].min()}–{longest['abstract_len'].max()}")


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Ковзне вікно фіксованого розміру у словах із перекриттям."""
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    """Простий поділ на речення за пунктуацією . ! ?"""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def semantic_chunks(text: str, max_words: int) -> list[str]:
    """Об'єднуємо цілі речення, доки не досягнемо max_words — межі не рвемо."""
    chunks, current, count = [], [], 0
    for sent in split_sentences(text):
        n = len(sent.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sent)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(strategy: str) -> list[dict]:
    """Зібрати чанки всіх статей за обраною стратегією у список записів."""
    records = []
    for _, row in longest.iterrows():
        if strategy == "fixed":
            pieces = fixed_chunks(row["abstract"], FIXED_WORDS, FIXED_OVERLAP)
        else:
            pieces = semantic_chunks(row["abstract"], SEMANTIC_MAX_WORDS)
        safe_id = re.sub(r"[^A-Za-z0-9]", "_", str(row["id"]))
        for k, piece in enumerate(pieces):
            records.append({
                "id": f"{safe_id}_{strategy}_{k}",
                "text": piece,
                "metadata": {
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "chunk_text": piece,
                    "chunk_num": k,
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                },
            })
    return records


fixed_records = build_chunks("fixed")
semantic_records = build_chunks("semantic")
print(f"Fixed-size чанків:  {len(fixed_records)}")
print(f"Semantic чанків:    {len(semantic_records)}")


pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)


def ensure_index(name: str):
    """Створити індекс, якщо його ще немає, і дочекатися готовності."""
    existing = [idx["name"] for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Створюємо індекс '{name}'...")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
    else:
        print(f"Індекс '{name}' вже існує.")
    return pc.Index(name)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Порахувати нормалізовані ембеддинги для списку текстів."""
    return model.encode(
        texts,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)


def load_chunks(index, records: list[dict], label: str):
    """Порахувати ембеддинги й залити чанки в Pinecone батчами."""
    for start in tqdm(range(0, len(records), UPSERT_BATCH),
                      desc=f"Load {label}"):
        batch = records[start:start + UPSERT_BATCH]
        vectors = embed_texts([r["text"] for r in batch])
        payload = [
            {"id": r["id"], "values": vec.tolist(), "metadata": r["metadata"]}
            for r, vec in zip(batch, vectors)
        ]
        index.upsert(vectors=payload)
    stats = index.describe_index_stats()
    print(f"'{label}': завантажено {stats['total_vector_count']} чанків")


idx_fixed = ensure_index(INDEX_FIXED)
idx_semantic = ensure_index(INDEX_SEMANTIC)
load_chunks(idx_fixed, fixed_records, INDEX_FIXED)
load_chunks(idx_semantic, semantic_records, INDEX_SEMANTIC)


def search_chunks(index, query: str, top_k: int = 5):
    q = model.encode(query, normalize_embeddings=True).tolist()
    return index.query(vector=q, top_k=top_k, include_metadata=True)


def show(query: str, label: str, results):
    print(f"\n--- [{label}] запит: '{query}' ---")
    for rank, m in enumerate(results.matches, 1):
        meta = m.metadata
        snippet = str(meta["chunk_text"])[:160]
        print(f"{rank}. [{m.score:.4f}] {meta['title']} "
              f"(чанк #{int(meta['chunk_num'])})")
        print(f"     {snippet}...")


for query in TEST_QUERIES:
    print(f"\n{'=' * 70}\nЗАПИТ: {query}\n{'=' * 70}")
    show(query, "FIXED", search_chunks(idx_fixed, query))
    show(query, "SEMANTIC", search_chunks(idx_semantic, query))
