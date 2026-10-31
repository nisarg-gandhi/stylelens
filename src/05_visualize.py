import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

RAW_DIR = "data/raw/fashion-product-images-small"
IMAGES_DIR = os.path.join(RAW_DIR, "images")
K = 5

embeddings = torch.load("data/embeddings/faiss_sample_embeddings.pt")
meta = pd.read_csv("data/embeddings/faiss_sample_meta.csv")

sim_matrix = embeddings @ embeddings.T

# pick a few queries to showcase — change these indices to try different products
QUERY_INDICES = [0, 1, 2]

fig, axes = plt.subplots(len(QUERY_INDICES), K + 1, figsize=(3 * (K + 1), 3 * len(QUERY_INDICES)))

for row, q in enumerate(QUERY_INDICES):
    sims = sim_matrix[q].clone()
    sims[q] = -1
    topk = torch.topk(sims, k=K).indices.tolist()

    # column 0: the query image itself
    query_path = os.path.join(IMAGES_DIR, meta.iloc[q]["image_path"])
    axes[row, 0].imshow(Image.open(query_path))
    axes[row, 0].set_title("QUERY", fontsize=10, fontweight="bold")
    axes[row, 0].axis("off")

    # columns 1..K: the retrieved matches
    for col, idx in enumerate(topk, start=1):
        match_path = os.path.join(IMAGES_DIR, meta.iloc[idx]["image_path"])
        axes[row, col].imshow(Image.open(match_path))
        axes[row, col].set_title(f"#{col} sim={sims[idx]:.2f}", fontsize=9)
        axes[row, col].axis("off")

plt.tight_layout()
plt.savefig("results/retrieval_examples.png", dpi=150, bbox_inches="tight")
print("saved results/retrieval_examples.png")
