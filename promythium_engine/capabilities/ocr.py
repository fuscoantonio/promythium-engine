"""Read on-screen text from images, via doctr.

torch-native, so it runs on sm_120; the onnxruntime-backed alternatives fall
back to CPU silently on this card.

The confidence gate lives here because it decides which words exist in the
output; the min-words row gate stays with whoever turns pages into rows.
"""
import time
from pathlib import Path
from typing import Iterable

from ..config import OcrConfig
from ..types import OcrPage, OcrResult


class DoctrReader:
    def __init__(self, config: OcrConfig | None = None):
        self.config = config or OcrConfig()
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from doctr.models import ocr_predictor
            c = self.config
            # doctr splits detection into its own mini-batches of det_bs,
            # whatever `batch` says. A batch-shape change may alter output
            # (cudnn may pick different algorithms): verify word for word
            # before raising it.
            m = ocr_predictor(
                det_arch=c.det_arch,
                reco_arch=c.reco_arch,
                det_bs=c.det_bs,
                pretrained=True, assume_straight_pages=True).eval()
            if c.device:
                m = m.to(c.device)
            elif torch.cuda.is_available():
                m = m.cuda()
            self._model = m
        return self._model

    def _pages(self, paths: list):
        """doctr's page results, in the order of `paths`."""
        import torch
        from doctr.io import DocumentFile

        from concurrent.futures import ThreadPoolExecutor

        c = self.config
        model = self._load()

        def read_chunk(chunk):
            return DocumentFile.from_images([str(p) for p in chunk])

        # reads the next chunk's JPEGs while the GPU works on this one
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = None
            for i in range(0, len(paths), c.batch):
                chunk = paths[i:i + c.batch]
                doc = pending.result() if pending else read_chunk(chunk)
                nxt = paths[i + c.batch:i + 2 * c.batch]
                pending = pool.submit(read_chunk, nxt) if nxt else None
                with torch.inference_mode():
                    result = model(doc)
                yield from result.pages

    def read(self, paths: Iterable[str | Path]) -> OcrResult:
        c = self.config
        self._load()
        t0 = time.time()
        pages = []
        for page in self._pages(list(paths)):
            words = [w.value for block in page.blocks
                     for line in block.lines
                     for w in line.words
                     if w.confidence >= c.min_confidence]
            pages.append(OcrPage(words=tuple(words)))
        return OcrResult(pages=tuple(pages),
                         model=f"{c.det_arch}+{c.reco_arch}",
                         elapsed_s=time.time() - t0)

    def read_lines(self, paths: Iterable[str | Path]) -> list:
        """Per page, its lines in reading order as (text, box): what a
        document needs and keyframes do not. A box is doctr's own geometry,
        fractions of the image, y down. Not its blocks: doctr returns a whole
        page as one."""
        c = self.config
        out = []
        for page in self._pages(list(paths)):
            lines = []
            for block in page.blocks:
                for line in block.lines:
                    kept = [w for w in line.words if w.confidence >= c.min_confidence]
                    if not kept:
                        continue
                    box = (min(w.geometry[0][0] for w in kept),
                           min(w.geometry[0][1] for w in kept),
                           max(w.geometry[1][0] for w in kept),
                           max(w.geometry[1][1] for w in kept))
                    lines.append((" ".join(w.value for w in kept),
                                  tuple(round(float(v), 4) for v in box)))
            out.append(lines)
        return out
