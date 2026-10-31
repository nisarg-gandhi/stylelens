# Baseline results — pretrained CLIP (openai/clip-vit-base-patch32)

Dataset: Kaggle Fashion Product Images (small), 5000-image random sample (seed=42)
Ground truth: exact `articleType` match

| Metric | Value |
|---|---|
| Precision@5 | 0.764 |
| Brute-force query latency | 0.470 ms/query |
| FAISS (IndexFlatIP) query latency | 0.168 ms/query |
| FAISS speedup | 2.80x |

Notes:
- Speedup measured at 5000-vector scale using exact search (IndexFlatIP), not an
  approximate index — expect larger speedup at full dataset scale (44K) and with
  approximate indexing (IVF/HNSW).
- Query set and index verified identical across brute-force (script 03) and FAISS
  (script 04) runs, to isolate index-size effects from real changes.
