"""What a capability must look like, whoever provides it.

Protocols rather than base classes: a provider should not have to import the
engine to satisfy it. Everything the engine calls on a capability must be
declared here; structural typing alone lets a partial implementation
type-check and then crash mid-archive.
"""
from pathlib import Path
from typing import Iterable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from .types import (Analysis, ContentSummary, Diarization, FaceTracking,
                    FaceVectors, ImageVectors, OcrResult, Readings,
                    MomentTraits, SectionActivities, TextVectors, Transcription)


@runtime_checkable
class Transcriber(Protocol):
    def transcribe(self, path: str) -> Transcription: ...


@runtime_checkable
class Diarizer(Protocol):
    def diarize(self, path: str) -> Diarization: ...


@runtime_checkable
class FaceTracker(Protocol):
    def track(self, path: str) -> FaceTracking: ...


@runtime_checkable
class FaceEmbedder(Protocol):
    def embed_crops(self, crops: list[np.ndarray]) -> np.ndarray: ...
    def embed_tracks(self, track_crops: list[list[np.ndarray]]) -> FaceVectors: ...


@runtime_checkable
class ImageEmbedder(Protocol):
    def embed_files(self, paths: Iterable[str | Path]) -> ImageVectors: ...
    def encode_texts(self, texts: list[str]) -> np.ndarray: ...
    def encode_image_bytes(self, blobs: list[bytes], max_pixels: int) -> np.ndarray: ...


@runtime_checkable
class OcrReader(Protocol):
    def read(self, paths: Iterable[str | Path]) -> OcrResult: ...


@runtime_checkable
class TextEmbedder(Protocol):
    def embed(self, texts: list[str]) -> TextVectors: ...


@runtime_checkable
class Analyzer(Protocol):
    def analyze(self, transcription: Transcription,
                diarization: Diarization | None = None,
                ocr: Sequence[tuple[float, str]] | None = None,
                context: Mapping | None = None) -> Analysis: ...

    def read_spans(self, transcription: Transcription,
                   spans: Sequence[Mapping],
                   diarization: Diarization | None = None,
                   ocr: Sequence[tuple[float, str]] | None = None,
                   context: Mapping | None = None,
                   seen: Sequence[tuple[float, float, str]] | None = None
                   ) -> Readings: ...

    def section_activities(self, items: Sequence[Mapping],
                           labels: Sequence[Mapping],
                           instruction: str | None = None) -> SectionActivities: ...

    def content_summary(self, items: Sequence[Mapping], instruction: str,
                      context: Mapping | None = None, min_points: int = 3,
                      max_points: int = 6) -> ContentSummary: ...

    def moment_traits(self, items: Sequence[Mapping], traits: Sequence[Mapping],
                      instruction: str | None = None, medium: str | None = None) -> MomentTraits: ...


# capability name -> (module under .capabilities, class). The names are also
# the vocabulary requests and results use.
DEFAULTS: dict[str, tuple[str, str]] = {
    "transcriber": ("transcription", "FasterWhisperTranscriber"),
    "diarizer": ("diarization", "PyannoteDiarizer"),
    "face_tracker": ("faces", "RetinaFaceTracker"),
    "face_embedder": ("faces", "ArcFaceEmbedder"),
    "image_embedder": ("visual", "SiglipEmbedder"),
    "ocr_reader": ("ocr", "DoctrReader"),
    "text_embedder": ("text", "SentenceTextEmbedder"),
    "analyzer": ("analysis", "OllamaAnalyzer"),
}

PROTOCOLS = {
    "transcriber": Transcriber,
    "diarizer": Diarizer,
    "face_tracker": FaceTracker,
    "face_embedder": FaceEmbedder,
    "image_embedder": ImageEmbedder,
    "ocr_reader": OcrReader,
    "text_embedder": TextEmbedder,
    "analyzer": Analyzer,
}
