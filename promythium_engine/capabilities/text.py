"""Semantic vectors for text, via sentence-transformers.

Indexed text and queries MUST share an encoder: a query from a different model
returns confident nonsense rather than an error. The result carries the model
name so whoever stores vectors can record what wrote them.
"""
import threading
import time

import numpy as np

from ..config import TextConfig
from ..types import TextVectors


# The words each encoder family was trained with in front of a query and a
# passage, matched on the start of the model's short name, lowercased.
# `query_prefix` / `passage_prefix` in the config win over this table.
PREFIXES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("e5-", "multilingual-e5-"), "query: ", "passage: "),
    (("embeddinggemma",), "task: search result | query: ", "title: none | text: "),
    (("snowflake-arctic-embed", "arctic-embed"), "query: ", ""),
    (("nomic-embed-text",), "search_query: ", "search_document: "),
    (("qwen3-embedding",),
     "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", ""),
)


def prefix(model: str, kind: str, override: str | None = None) -> str:
    if kind not in ("passage", "query"):
        raise ValueError(f"kind must be passage or query, not {kind!r}")
    if override is not None:
        return override
    name = model.split("/")[-1].lower()
    for names, query, passage in PREFIXES:
        if name.startswith(names):
            return query if kind == "query" else passage
    return ""


def known_family(model: str) -> bool:
    name = model.split("/")[-1].lower()
    return any(name.startswith(names) for names, _q, _p in PREFIXES)


class SentenceTextEmbedder:
    # One load at a time in this PROCESS, so the lock is on the class, not the
    # instance: transformers' meta-device initialisation is not thread-safe,
    # and a concurrent load breaks every later load in the process too. Two
    # embedders (two encoder spaces) can exist at once.
    _load_lock = threading.Lock()

    def __init__(self, config: TextConfig | None = None):
        self.config = config or TextConfig()
        self._model = None

    def _load(self):
        if self._model is None:
            with SentenceTextEmbedder._load_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer
                    c = self.config
                    if (c.query_prefix is None or c.passage_prefix is None) and not known_family(c.model):
                        # a wrong prefix is never an error, only lost recall
                        print(f"text encoder {c.model}: family unknown to PREFIXES and no "
                              f"query_prefix/passage_prefix configured -- encoding with none",
                              flush=True)
                    if c.device:
                        self._model = SentenceTransformer(c.model, device=c.device)
                    else:
                        self._model = SentenceTransformer(c.model)
        return self._model

    def embed(self, texts: list[str], kind: str = "passage") -> TextVectors:
        """`kind` is "passage" for text being indexed and "query" for text
        being searched; the prefix is decided from the model name."""
        model = self._load()
        t0 = time.time()
        c = self.config
        p = prefix(c.model, kind, c.query_prefix if kind == "query" else c.passage_prefix)
        texts = [f"{p}{t}" for t in texts]
        vectors = np.asarray(model.encode(texts, batch_size=c.batch_size,
                                          normalize_embeddings=True,
                                          show_progress_bar=False))
        if c.dims and vectors.ndim == 2 and c.dims < vectors.shape[1]:
            # Matryoshka: the leading dims, re-normalised
            vectors = vectors[:, :c.dims].astype(np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
        return TextVectors(vectors=vectors,
                           model=c.model,
                           elapsed_s=time.time() - t0)
