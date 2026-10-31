import os
import pandas as pd

RAW_DIR = "data/raw/fashion-product-images-small"
IMAGES_DIR = os.path.join(RAW_DIR, "images")
CSV_PATH = os.path.join(RAW_DIR, "styles.csv")

# on_bad_lines="skip": a few rows in this CSV have extra commas in the
# product name and break the default parser
df = pd.read_csv(CSV_PATH, on_bad_lines="skip")

print(df.shape)
print(df.columns.tolist())
print(df.head())

# check every row's image actually exists on disk
df["image_path"] = df["id"].astype(str) + ".jpg"
df["exists"] = df["image_path"].apply(
    lambda fname: os.path.exists(os.path.join(IMAGES_DIR, fname))
)
print(f"missing images: {(~df['exists']).sum()} / {len(df)}")

# drop rows with no matching image, keep only what we can actually use
df = df[df["exists"]].drop(columns=["exists"])

print(df["masterCategory"].value_counts())
print(df["subCategory"].value_counts().head(10))

df.to_csv("data/processed/styles_clean.csv", index=False)
