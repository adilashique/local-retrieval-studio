from io import BytesIO
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from .database import Database
from .search import VectorSearch


IMAGE_MODEL_NAME = "MobileCLIP2-S0"
IMAGE_CHECKPOINT = "dfndr2b"
IMAGE_MODEL_VERSION = f"{IMAGE_MODEL_NAME}/{IMAGE_CHECKPOINT}"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class ImageEncoder:
    def __init__(self) -> None:
        self._components = None
        self._lock = Lock()

    def _get_components(self):
        with self._lock:
            if self._components is None:
                import open_clip
                from timm.utils import reparameterize_model

                model, _, preprocess = open_clip.create_model_and_transforms(
                    IMAGE_MODEL_NAME, pretrained=IMAGE_CHECKPOINT, device="cpu",
                )
                model = reparameterize_model(model.eval())
                tokenizer = open_clip.get_tokenizer(IMAGE_MODEL_NAME)
                self._components = model, preprocess, tokenizer
            return self._components

    def encode_image(self, data: bytes, suffix: str) -> np.ndarray:
        import torch

        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            expected = "PNG" if suffix == ".png" else "JPEG"
            if image.format != expected:
                raise ValueError(f"Image contents do not match {suffix}")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        model, preprocess, _ = self._get_components()
        with torch.inference_mode():
            embedding = model.encode_image(preprocess(rgb).unsqueeze(0), normalize=True)
        return embedding.float().cpu().numpy()

    def encode_query(self, query: str) -> np.ndarray:
        import torch

        model, _, tokenizer = self._get_components()
        with torch.inference_mode():
            embedding = model.encode_text(tokenizer([query]), normalize=True)
        return embedding.float().cpu().numpy()


class ImageSearch(VectorSearch):
    def __init__(self, database: Database, encoder: ImageEncoder, cache_capacity: int = 0) -> None:
        super().__init__(encoder, cache_capacity)
        self.database = database

    def _load_records(self) -> list[dict]:
        return self.database.indexed_images(IMAGE_MODEL_VERSION)
