import os
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

PARQUET_FILE = "data/arxiv_subset.parquet"
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
CANDIDATES = 50
RRF_K = 60

TEST_QUERIES = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]

df = pd.read_parquet(PARQUET_FILE)
corpus_text = (df["title"] + " " + df["abstract"] +
               " " + df["authors"]).tolist()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


print("Будуємо BM25-індекс...")
bm25 = BM25Okapi([tokenize(t) for t in corpus_text])

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)


def bm25_search(query: str, k: int = CANDIDATES) -> list[int]:
    scores = bm25.get_scores(tokenize(query))
    top = np.argsort(scores)[::-1][:k]
    return [int(i) for i in top if scores[i] > 0]


def vector_search(query: str, k: int = CANDIDATES) -> list[int]:
    q = model.encode(query, normalize_embeddings=True).tolist()
    res = index.query(vector=q, top_k=k, include_metadata=False)
    return [int(m.id.split("_")[-1]) for m in res.matches]


def rrf_fuse(ranked_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def hybrid_search(query: str, k: int = TOP_K):
    bm = bm25_search(query)
    vec = vector_search(query)
    bm_rank = {doc: r for r, doc in enumerate(bm, 1)}
    vec_rank = {doc: r for r, doc in enumerate(vec, 1)}
    fused = rrf_fuse([bm, vec])
    return [(doc, s, bm_rank.get(doc), vec_rank.get(doc)) for doc, s in fused[:k]]


def label(i: int) -> str:
    row = df.iloc[i]
    return f"{row['title']} ({row['category']}, {int(row['year'])})"


def show_simple(title: str, rows: list[int]):
    print(f"\n--- {title} ---")
    for rank, i in enumerate(rows[:TOP_K], 1):
        print(f"{rank}. {label(i)}")


def show_hybrid(title: str, fused):
    print(f"\n--- {title} ---")
    for rank, (i, score, br, vr) in enumerate(fused, 1):
        src = f"BM25 #{br}" if br else "—"
        src += f", vec #{vr}" if vr else ", vec —"
        print(f"{rank}. [RRF={score:.4f}] {label(i)}")
        print(f"     джерела: {src}")


for query in TEST_QUERIES:
    print(f"\n{'=' * 72}\nЗАПИТ: {query}\n{'=' * 72}")
    show_simple("BM25 (топ-5)", bm25_search(query))
    show_simple("Векторний / Pinecone (топ-5)", vector_search(query))
    show_hybrid("Гібридний RRF (топ-5)", hybrid_search(query))
