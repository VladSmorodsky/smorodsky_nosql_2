import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

existing = [idx["name"] for idx in pc.list_indexes()]
if INDEX_NAME not in existing:
    print(f"Створюємо індекс '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)
else:
    print(f"Index '{INDEX_NAME}' alread exists.")

index = pc.Index(INDEX_NAME)

df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
assert len(df) == len(
    embeddings), "Records count and embeddings count mismatched"
print(f"Records: {len(df)} | embeddings: {embeddings.shape}")


def build_vector(i: int, row: pd.Series, vector: np.ndarray) -> dict:
    """Return object to upsert: id, vector's value and metadata."""
    return {
        "id": f"paper_{i}",
        "values": vector.tolist(),
        "metadata": {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"]),
            "abstract": str(row["abstract"])[:500],
            "authors": str(row["authors"])[:200],
            "year": int(row["year"]),
            "category": str(row["category"]),
        },
    }


for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Load to Pinecone"):
    end = min(start + BATCH_SIZE, len(df))
    batch = [
        build_vector(i, df.iloc[i], embeddings[i])
        for i in range(start, end)
    ]
    index.upsert(vectors=batch)

stats = index.describe_index_stats()
print(
    f"\nLoaded completed. Vector count: {stats['total_vector_count']}")
