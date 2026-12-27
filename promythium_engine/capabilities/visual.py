"""Image/text embedding into one shared space, for open-vocabulary visual search.

Indexing and querying must use the same model and the same normalisation, so
both live on one object: a query encoded differently from the frames returns
ranked, confident nonsense.

`get_image_features` / `get_text_features` return a ModelOutput where a tensor
is documented, so the submodule path (vision_model -> visual_projection) is
used instead. SigLIP requires padding='max_length' for text; getting it wrong
does not raise, it silently shifts the text embedding.
"""
import io
import threading
import time
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import VisualConfig
from ..types import ImageVectors


QUERY_FORMATS = ("JPEG", "PNG", "WEBP")

# The minimum size a JPEG query is decoded at: `draft` scales in the DCT domain
# so a phone photo never exists at full resolution. Twice the model's 224 input,
# so the processor still resamples down rather than up.
DRAFT_SIZE = (448, 448)


class QueryImageRefused(ValueError):
    """A query picture this engine will not decode. The message is safe to
    show whoever sent it."""


def decode_query_image(data: bytes, max_pixels: int):
    """Bytes from a stranger -> one RGB image, or QueryImageRefused.

    The ceiling is checked against the size the header declares, before
    anything is decoded: that is the only point at which a hostile file is
    cheap. Pillow's own bomb guard only warns in a middle band, so the warning
    is made an error too.
    """
    from PIL import Image, ImageOps
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(data), formats=QUERY_FORMATS)
            w, h = im.size
            if w * h > max_pixels:
                raise QueryImageRefused(
                    f"the picture is {w}x{h}, over the {max_pixels:,} pixel limit")
            if im.format == "JPEG":
                im.draft("RGB", DRAFT_SIZE)
            # a phone photo carries its rotation as a tag; the frames are upright
            im = ImageOps.exif_transpose(im)
            return im.convert("RGB")    # the first frame of an animation
    except QueryImageRefused:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise QueryImageRefused("the picture is too large to read") from exc
    except Image.UnidentifiedImageError as exc:
        raise QueryImageRefused(
            "not a picture this can read (JPEG, PNG or WebP)") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        # truncated or corrupt data surfaces from the decoder, not from open
        raise QueryImageRefused("the picture could not be decoded") from exc


def _is_siglip(model_id: str) -> bool:
    return "siglip" in model_id.lower()


def encode_images(model, processor, images, batch=32, fp16=True):
    """PIL images -> L2-normalised float32 array, one row each."""
    import torch
    out = []
    device = next(model.parameters()).device
    for i in range(0, len(images), batch):
        inputs = processor(images=images[i:i + batch], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            pooled = model.vision_model(**inputs).pooler_output
            proj = getattr(model, "visual_projection", None)
            feats = proj(pooled) if proj is not None else pooled
        out.append(torch.nn.functional.normalize(feats, dim=-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def encode_text(model, processor, texts, model_id=""):
    """Query strings -> L2-normalised float32 array, in the image space."""
    import torch
    padding = "max_length" if _is_siglip(model_id) else True
    inputs = processor(text=list(texts), return_tensors="pt", padding=padding)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        pooled = model.text_model(**inputs).pooler_output
        proj = getattr(model, "text_projection", None)
        feats = proj(pooled) if proj is not None else pooled
    return torch.nn.functional.normalize(feats, dim=-1).float().cpu().numpy()


class SiglipEmbedder:
    def __init__(self, config: VisualConfig | None = None):
        self.config = config or VisualConfig()
        self._loaded = None
        self._lock = threading.Lock()

    def _load(self):
        # One load at a time: transformers' meta-device initialisation is
        # process-global and not thread-safe, and the loser of two concurrent
        # loads raises "Cannot copy out of meta tensor; no data!".
        if self._loaded is None:
            with self._lock:
                if self._loaded is None:
                    import torch
                    from transformers import AutoModel, AutoProcessor
                    name = self.config.model
                    m = AutoModel.from_pretrained(name).eval()
                    if self.config.device:
                        m = m.to(self.config.device)
                    elif torch.cuda.is_available():
                        m = m.cuda()
                    self._loaded = (m, AutoProcessor.from_pretrained(name))
        return self._loaded

    def embed_files(self, paths: Iterable[str | Path]) -> ImageVectors:
        """Embeds the stored JPEGs, not a fresh decode: re-embedding later must
        read the same pixels these vectors did."""
        from concurrent.futures import ThreadPoolExecutor

        from PIL import Image
        model, processor = self._load()
        batch = self.config.batch
        paths = list(paths)

        def decode(chunk):
            return [Image.open(p).convert("RGB") for p in chunk]

        t0 = time.time()
        out = []
        # decode batch N+1 while batch N is on the GPU; decoding costs several
        # times the forward pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = None
            for i in range(0, len(paths), batch):
                images = pending.result() if pending else decode(paths[i:i + batch])
                nxt = paths[i + batch:i + 2 * batch]
                pending = pool.submit(decode, nxt) if nxt else None
                out.append(encode_images(model, processor, images, batch=batch))
        vectors = (np.concatenate(out) if out
                   else np.zeros((0, 0), dtype=np.float32))
        return ImageVectors(vectors=vectors, model=self.config.model,
                            elapsed_s=time.time() - t0)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        model, processor = self._load()
        return encode_text(model, processor, texts, self.config.model)

    def encode_image_bytes(self, blobs: list[bytes], max_pixels: int) -> np.ndarray:
        """Query pictures -> rows in the space `embed_files` wrote.

        Every blob is decoded before the model is touched, so a refused one
        costs no forward pass."""
        images = [decode_query_image(b, max_pixels) for b in blobs]
        model, processor = self._load()
        return encode_images(model, processor, images, batch=self.config.batch)
