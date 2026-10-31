import os
import time
import torch
import faiss
import numpy as np
import pandas as pd

from clip_utils import embed_images

RAW_DIR = "data/raw/fashion-product-images-small"
IMAGES_DIR = os.path.join(RAW_DIR, "images")
SAMPLE_SIZE = 5000
K = 5

df = pd.read_csv("data/processed/styles_clean.csv")
sample = df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
image_paths = [os.path.join(IMAGES_DIR, p) for p in sample["image_path"]]

embeddings = embed_images(image_paths)
torch.save(embeddings, "data/embeddings/faiss_sample_embeddings.pt")
sample.to_csv("data/embeddings/faiss_sample_meta.csv", index=False)

embeddings_np = embeddings.numpy().astype("float32")

# --- build FAISS index ---
dim = embeddings_np.shape[1]
index = faiss.IndexFlatIP(dim)  # inner product == cosine sim, since vectors are normalized
index.add(embeddings_np)
print(f"FAISS index built: {index.ntotal} vectors, dim {dim}")

N_QUERY_TEST = 100
query_vecs = embeddings_np[:N_QUERY_TEST]

# --- latency: brute-force matrix multiply ---
start = time.perf_counter()
sim_matrix = embeddings_np @ query_vecs.T  # (5000, 100)
brute_topk = np.argsort(-sim_matrix, axis=0)[:K + 1]  # +1 to allow dropping self-match
brute_time = time.perf_counter() - start

# --- latency: FAISS search ---
start = time.perf_counter()
faiss_scores, faiss_indices = index.search(query_vecs, K + 1)
faiss_time = time.perf_counter() - start

print(f"\nbrute-force search ({N_QUERY_TEST} queries vs {SAMPLE_SIZE} index): {brute_time*1000:.2f} ms total, {brute_time/N_QUERY_TEST*1000:.3f} ms/query")
print(f"FAISS search       ({N_QUERY_TEST} queries vs {SAMPLE_SIZE} index): {faiss_time*1000:.2f} ms total, {faiss_time/N_QUERY_TEST*1000:.3f} ms/query")
print(f"speedup: {brute_time/faiss_time:.2f}x")

# --- Precision@K using FAISS results, same metric as script 03 ---
precisions = []
for i in range(N_QUERY_TEST):
    neighbor_idxs = [idx for idx in faiss_indices[i] if idx != i][:K]
    query_label = sample.iloc[i]["articleType"]
    relevant = sum(1 for idx in neighbor_idxs if sample.iloc[idx]["articleType"] == query_label)
    precisions.append(relevant / K)

print(f"\nPrecision@{K} on {SAMPLE_SIZE}-image index, {N_QUERY_TEST} queries: {sum(precisions)/len(precisions):.3f}")
