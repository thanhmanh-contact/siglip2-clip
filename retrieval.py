"""Tìm ảnh bằng văn bản: mã hoá ảnh và câu truy vấn, xếp hạng theo cosine similarity."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODELS = {
    "OpenCLIP": "laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
    "SigLIP2": "google/siglip2-base-patch16-224",
}
FALLBACK_MODELS = {
    "OpenCLIP": "openai/clip-vit-base-patch16",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATHS = sorted(
    p for p in Path("data/images").glob("*")
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
)


@lru_cache(maxsize=None)
def load(name):
    model_id = MODELS[name]
    try:
        model = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
        processor = AutoProcessor.from_pretrained(model_id)
        return model, processor
    except (ValueError, OSError):
        fallback_id = FALLBACK_MODELS.get(name)
        if not fallback_id:
            raise
        print(f"[Lưu ý] {model_id} không tương thích trực tiếp với Transformers; chuyển sang {fallback_id}")
        model = AutoModel.from_pretrained(fallback_id).to(DEVICE).eval()
        processor = AutoProcessor.from_pretrained(fallback_id)
        return model, processor


def normalize(out):
    # transformers 4.x trả về tensor, 5.x trả về object có pooler_output
    v = out if torch.is_tensor(out) else out.pooler_output
    return torch.nn.functional.normalize(v, dim=-1).cpu().numpy()


@lru_cache(maxsize=None)
def image_embeddings(name):
    if not PATHS:
        raise SystemExit("Chưa có ảnh trong data/images. Chạy download_data.py trước.")
    model, processor = load(name)
    vectors = []
    for i in range(0, len(PATHS), 8):
        images = [Image.open(p).convert("RGB") for p in PATHS[i:i + 8]]
        inputs = processor(images=images, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            vectors.append(normalize(model.get_image_features(**inputs)))
    return np.concatenate(vectors)


def search(query, name, k=5):
    """Trả về [(image_id, path, score)] theo thứ tự giảm dần."""
    model, processor = load(name)
    if name == "SigLIP2":  # đúng cách mô hình được huấn luyện
        kwargs = dict(text=[query.lower()], padding="max_length", max_length=64, truncation=True)
    else:
        kwargs = dict(text=[query], padding=True, truncation=True)
    inputs = processor(return_tensors="pt", **kwargs).to(DEVICE)
    with torch.no_grad():
        q = normalize(model.get_text_features(**inputs))[0]
    scores = image_embeddings(name) @ q
    order = np.argsort(-scores)[:k]
    return [(PATHS[i].stem, str(PATHS[i]), float(scores[i])) for i in order]