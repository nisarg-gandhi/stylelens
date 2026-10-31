import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

_model = None
_processor = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

def load_clip():
    global _model, _processor
    if _model is None:
        _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(_device)
        _processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _model.eval()
    return _model, _processor

def embed_pil_images(images):
    """images: list of already-opened PIL.Image objects"""
    model, processor = load_clip()
    with torch.no_grad():
        inputs = processor(images=images, return_tensors="pt").to(_device)
        feats = model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu()

def embed_images(image_paths, batch_size=32):
    embeddings = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        embeddings.append(embed_pil_images(images))
        print(f"embedded {start + len(batch_paths)} / {len(image_paths)}")
    return torch.cat(embeddings, dim=0)
