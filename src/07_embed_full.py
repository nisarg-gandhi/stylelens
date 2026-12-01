import os
import torch
import pandas as pd

from clip_utils import embed_images

RAW_DIR = "data/raw/fashion-product-images-small"
IMAGES_DIR = os.path.join(RAW_DIR, "images")
OUT_DIR = "data/embeddings/full"
CHUNK_SIZE = 2000  # save every 2000 images so a crash doesn't lose everything

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv("data/processed/styles_clean.csv")
df.to_csv(os.path.join(OUT_DIR, "full_meta.csv"), index=False)  # row i of meta == row i of embeddings

for start in range(0, len(df), CHUNK_SIZE):
    chunk_path = os.path.join(OUT_DIR, f"chunk_{start:05d}.pt")
    if os.path.exists(chunk_path):
        print(f"skipping {chunk_path}, already done")
        continue

    rows = df.iloc[start:start + CHUNK_SIZE]
    image_paths = [os.path.join(IMAGES_DIR, p) for p in rows["image_path"]]
    torch.save(embed_images(image_paths, batch_size=64), chunk_path)
    print(f"saved {chunk_path} ({start + len(rows)} / {len(df)})")

# stitch chunks back together in order
chunk_files = sorted(f for f in os.listdir(OUT_DIR) if f.startswith("chunk_"))
embeddings = torch.cat([torch.load(os.path.join(OUT_DIR, f)) for f in chunk_files], dim=0)
assert embeddings.shape[0] == len(df), "embeddings and meta are out of sync"
torch.save(embeddings, os.path.join(OUT_DIR, "full_embeddings.pt"))
print(f"done: {tuple(embeddings.shape)}")
