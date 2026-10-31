import os
import torch
import pandas as pd
import gradio as gr

from clip_utils import embed_pil_images

RAW_DIR = "data/raw/fashion-product-images-small"
IMAGES_DIR = os.path.join(RAW_DIR, "images")
K = 5

embeddings = torch.load("data/embeddings/faiss_sample_embeddings.pt")
meta = pd.read_csv("data/embeddings/faiss_sample_meta.csv")

def search(query_image):
    if query_image is None:
        return []

    query_vec = embed_pil_images([query_image])  # shape: (1, 512)
    sims = (query_vec @ embeddings.T).squeeze(0)  # shape: (5000,), similarity to every indexed image
    topk = torch.topk(sims, k=K).indices.tolist()

    results = []
    for idx in topk:
        row = meta.iloc[idx]
        path = os.path.join(IMAGES_DIR, row["image_path"])
        caption = f"{row['productDisplayName']} (sim={sims[idx]:.2f})"
        results.append((path, caption))

    return results

demo = gr.Interface(
    fn=search,
    inputs=gr.Image(type="pil", label="Upload a product image"),
    outputs=gr.Gallery(label="Top 5 similar products", columns=5, height=300),
    title="StyleLens — visual style search",
    description="Upload a fashion product image to find visually similar items from a 5,000-image catalog sample.",
)

demo.launch()
