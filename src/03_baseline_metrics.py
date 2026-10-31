import torch
import pandas as pd

embeddings = torch.load("data/embeddings/sample_embeddings.pt")
meta = pd.read_csv("data/embeddings/sample_meta.csv")

sim_matrix = embeddings @ embeddings.T
K = 5
N_QUERIES = 100  # first N rows, so this matches script 04's query selection exactly

query_indices = torch.arange(N_QUERIES)

precisions = []
for q in query_indices.tolist():
    sims = sim_matrix[q].clone()
    sims[q] = -1
    topk = torch.topk(sims, k=K).indices.tolist()

    query_label = meta.iloc[q]["articleType"]
    relevant = sum(1 for idx in topk if meta.iloc[idx]["articleType"] == query_label)
    precisions.append(relevant / K)

avg_precision = sum(precisions) / len(precisions)
print(f"Precision@{K} over {N_QUERIES} queries: {avg_precision:.3f}")
