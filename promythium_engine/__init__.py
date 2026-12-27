"""The extraction engine: media in, data out, no opinion about storage.

Self-contained on purpose: nothing in here imports the host's store, planner,
catalog or config. A host hands the engine an `EngineConfig` and bytes, and
gets plain-data results back (types.py), in-process or over HTTP.

Importing this package costs numpy and nothing else; model libraries load
lazily inside the capability that needs them.
"""
from .config import (AnalysisConfig, DiarizationConfig, Directive,
                     EngineConfig, ExtractionConfig, FaceEmbeddingConfig,
                     FaceTrackingConfig, KeyframesConfig, MediaConfig,
                     OcrConfig, RuntimeConfig, TextConfig,
                     TranscriptionConfig, VisualConfig)
from .capabilities.visual import QueryImageRefused
from .client import EngineClient, EngineError
from .core import CAPABILITIES, EXTRACTABLE, Engine, Lane
from .types import (Analysis, Diarization, DirectiveResult, ExtractionResult,
                    FaceTrack, FaceTracking, FaceVectors, ImageVectors,
                    KeyframeSample, OcrPage, OcrResult, SpeechTurn,
                    TextVectors, TrackCrop, Transcription, Word, as_jsonable,
                    decode, from_jsonable)

__all__ = [
    "Engine", "EngineConfig", "CAPABILITIES", "EXTRACTABLE", "Lane",
    "EngineClient", "EngineError", "QueryImageRefused",
    "MediaConfig", "TranscriptionConfig", "DiarizationConfig",
    "KeyframesConfig", "FaceTrackingConfig", "FaceEmbeddingConfig",
    "VisualConfig", "OcrConfig", "TextConfig", "AnalysisConfig",
    "Directive", "ExtractionConfig", "RuntimeConfig",
    "Word", "Transcription", "SpeechTurn", "Diarization",
    "TrackCrop", "FaceTrack", "FaceTracking", "FaceVectors",
    "ImageVectors", "OcrPage", "OcrResult", "TextVectors",
    "KeyframeSample", "Analysis", "DirectiveResult",
    "ExtractionResult", "as_jsonable", "from_jsonable", "decode",
]
