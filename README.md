# StyleLens

Visual search for fashion products: upload a product image, get the most visually similar items from a catalog.

A query image is embedded with pretrained CLIP (`openai/clip-vit-base-patch32`), and the closest product embeddings are found by cosine similarity, either brute-force or with a FAISS index.

![Query images (left) and their top-5 matches](results/retrieval_examples.png)

## Results

Pretrained CLIP, no fine-tuning, on a 5,000-image random sample of the catalog (seed 42). A match counts as relevant if it has the same `articleType` as the query (e.g. Tshirts, Watches, Sunglasses).

| Metric | Value |
|---|---|
| Precision@5 (100 queries) | **0.764** |
| Brute-force query latency | 0.470 ms |
| FAISS `IndexFlatIP` query latency | 0.168 ms |
| FAISS speedup | **2.8x** |

`IndexFlatIP` is still exact search, so the speedup comes from FAISS's optimized implementation, not from approximation. At 5K vectors the gap is small; it should grow on the full 44K catalog and with approximate indexes (IVF/HNSW).

## Dataset

[Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) from Kaggle (Myntra catalog): 44,441 images plus `styles.csv` with product metadata. After dropping rows with missing images, 44,424 remain.

Download and extract it to `data/raw/fashion-product-images-small/`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`transformers` is pinned below v5: in v5 `get_image_features()` returns a model output object instead of a tensor, which breaks the normalization step.

## Running

All scripts run from the project root.

| Script | What it does |
|---|---|
| `src/01_explore_data.py` | Cleans `styles.csv`, drops rows with missing images |
| `src/02_clip_baseline.py` | Embeds a 5,000-image sample and prints nearest neighbours for a few queries |
| `src/03_baseline_metrics.py` | Precision@5 with brute-force similarity search |
| `src/04_faiss_index.py` | Builds a FAISS index, benchmarks latency against brute force, computes Precision@5 |
| `src/05_visualize.py` | Saves the query/match grid above to `results/retrieval_examples.png` |
| `src/06_demo.py` | Gradio app: upload an image, see the top 5 matches |

`src/clip_utils.py` holds the shared CLIP loading and embedding code. Embeddings are L2-normalized, so a dot product equals cosine similarity.

## Next

- Train a small projection head on frozen CLIP embeddings and compare a randomly chosen training subset against a curated one at the same size, measured on held-out queries.
- Text queries ("red shirt") using CLIP's text encoder.
- Embed the full 44K catalog and try approximate FAISS indexes.
