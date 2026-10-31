import os
import torch
import pandas as pd
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

RAW_DIR = "data/raw/fashion-product-images-small"
IMAGES_DIR = os.path.join(RAW_DIR, "images")
SAMPLE_SIZE = 5000

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"using device: {device}")

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()

df = pd.read_csv("data/processed/styles_clean.csv")
sample = df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)

def load_image(row):
    path = os.path.join(IMAGES_DIR, row["image_path"])
    return Image.open(path).convert("RGB")

embeddings = []
batch_size = 32

with torch.no_grad():
    for start in range(0, len(sample), batch_size):
        batch_rows = sample.iloc[start:start + batch_size]
        images = [load_image(row) for _, row in batch_rows.iterrows()]
        inputs = processor(images=images, return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)  # normalize for cosine sim
        embeddings.append(feats.cpu())
        print(f"embedded {start + len(batch_rows)} / {len(sample)}")

embeddings = torch.cat(embeddings, dim=0)  # shape: (SAMPLE_SIZE, 512)
torch.save(embeddings, "data/embeddings/sample_embeddings.pt")
sample.to_csv("data/embeddings/sample_meta.csv", index=False)

# --- manual sanity check: pick 3 random queries, print their top-5 neighbors ---
sim_matrix = embeddings @ embeddings.T  # cosine sim since vectors are normalized

for query_idx in [0, 1, 2]:
    sims = sim_matrix[query_idx]
    top5 = torch.topk(sims, k=6).indices.tolist()[1:]  # skip itself at rank 0

    query_row = sample.iloc[query_idx]
    print(f"\nQUERY: {query_row['productDisplayName']} ({query_row['articleType']})")
    for rank, idx in enumerate(top5, start=1):
        r = sample.iloc[idx]
        print(f"  {rank}. {r['productDisplayName']} ({r['articleType']}) sim={sims[idx]:.3f}")
