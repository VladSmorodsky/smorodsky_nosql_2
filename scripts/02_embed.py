import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

df = pd.read_parquet(INPUT_FILE)
print(f"Завантажено записів: {len(df)}")

texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

print(f"Model is loading: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
)
embeddings = np.asarray(embeddings, dtype=np.float32)

print(f"\nTexts processed: {embeddings.shape[0]}")
print(f"Embeddings shape: {embeddings.shape[1]}")
print(
    f"First embeding norm: {np.linalg.norm(embeddings[0]):.6f} (expected ~1.0)")

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"\nЗбережено ембеддинги в {OUTPUT_FILE}")
