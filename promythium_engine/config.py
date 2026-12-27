"""Everything the engine can be told, as one typed contract.

The engine is configured here and nowhere else. A host, the server's
environment mapping and a test all build this same object.

`from_mapping` rejects unknown sections and keys: a typo that silently fell
back to a default would re-run the archive under the wrong setting.

Device fields are None for "detect" (cuda when torch sees a card, else cpu).
Transcription defaults to "auto" because faster-whisper resolves it itself
and never reads torch.
"""
from dataclasses import dataclass, field, fields
from typing import Any, Mapping


@dataclass(frozen=True)
class MediaConfig:
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    # Diarization holds a whole decoded media in RAM. None = no guard.
    max_decode_bytes: int | None = None


@dataclass(frozen=True)
class TranscriptionConfig:
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "float16"
    language: str = "en"
    batch_size: int = 8
    vad_filter: bool = True
    beam_size: int = 5


@dataclass(frozen=True)
class DiarizationConfig:
    pipeline: str = "pyannote/speaker-diarization-3.1"
    embedder: str = "speechbrain/spkrec-ecapa-voxceleb"
    # How far apart two voices are before they are two people; None is the
    # pipeline's own. Lower finds more people: an old recording's narrow sound
    # brings different voices close.
    clustering_threshold: float | None = None
    # Resolved lazily at model build, token first: a transcription-only
    # process must not fail on a missing diarization credential.
    hf_token: str | None = None
    hf_token_env: str = "HF_TOKEN"
    min_turn_s: float = 0.8
    embed_max_s: float = 12.0
    embedder_cache: str = "data/models/ecapa"
    device: str | None = None


@dataclass(frozen=True)
class KeyframesConfig:
    interval_s: float = 5.0
    max_height: int = 1080
    quality: int = 3


@dataclass(frozen=True)
class FaceTrackingConfig:
    network: str = "mobilenet"
    threshold: float = 0.9
    sample_fps: float = 1.0
    skip_frame: str | None = None
    max_height: int = 720
    batch: int = 32
    iou_min: float = 0.3
    max_gap_s: float = 1.5
    min_frames: int = 2
    appearance_min: float = 0.35
    keep_crops: int = 4
    min_crop_quality: float = 24.0
    device: str | None = None


@dataclass(frozen=True)
class FaceEmbeddingConfig:
    model: str = "hf_hub:gaunernst/vit_tiny_patch8_112.arcface_ms1mv3"
    batch: int = 256
    group_distance: float = 0.50
    device: str | None = None


@dataclass(frozen=True)
class VisualConfig:
    model: str = "google/siglip2-base-patch16-224"
    batch: int = 32
    device: str | None = None


@dataclass(frozen=True)
class OcrConfig:
    det_arch: str = "fast_base"
    reco_arch: str = "crnn_vgg16_bn"
    # doctr batches detection internally, whatever `batch` says. A batch-shape
    # change must pass a word-for-word output check before the default moves.
    det_bs: int = 2
    min_confidence: float = 0.5
    min_words: int = 2
    batch: int = 8
    every_n: int = 2
    device: str | None = None


@dataclass(frozen=True)
class DocumentsConfig:
    # a rendered page's height in pixels: about 200 dpi for A4, enough for OCR
    max_height: int = 2200
    quality: int = 85
    # A page holding a picture and fewer characters of its own text than this
    # is a scan, and is read by OCR when `ocr` is on.
    min_chars: int = 16
    ocr: bool = True


@dataclass(frozen=True)
class TextConfig:
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 128
    device: str | None = None
    # None means "decide from the model name" (capabilities/text.PREFIXES); a
    # string, including "", IS the answer and the table is not consulted.
    query_prefix: str | None = None
    passage_prefix: str | None = None
    # Matryoshka truncation, for both kinds; None is the model's full width.
    # Only a model trained for it degrades gracefully.
    dims: int | None = None


# What extract() can be asked for, in the built-in order; analysis last because
# it reads what the others produced. Asking for ocr brings keyframes along.
EXTRACTABLE = ("transcription", "diarization", "keyframes", "faces",
               "face_vectors", "frame_vectors", "ocr", "analysis",
               "pages", "document_text")
NEEDS = {"face_vectors": ("faces",), "frame_vectors": ("keyframes",),
         "ocr": ("keyframes",), "analysis": ("transcription",)}
# Gate only when the dependency is IN the plan: analysis must not drag a GPU
# pass in for a caller who asked for a transcript-only summary.
SOFT_NEEDS = {"analysis": ("diarization", "ocr"),
              # reuses the rendered pages for OCR when they are in the plan
              "document_text": ("pages",)}
NEEDS_VIDEO = {"keyframes", "faces", "face_vectors", "frame_vectors", "ocr"}
DOCUMENT = {"pages", "document_text"}


@dataclass(frozen=True)
class Directive:
    """One interpretive question the analyzer answers about a content.

    `schema` is a JSON Schema the answer must satisfy, enforced at the
    endpoint, so a parse failure is a retry, not a crash. `inputs` is any of
    transcript, ocr, context. Claim-bearing schemas must demand verbatim
    evidence quotes with timestamps, so a claim can be checked.
    """
    name: str
    instruction: str
    schema: Mapping[str, Any]
    inputs: tuple[str, ...] = ("transcript",)

    def __post_init__(self):
        raw = self.inputs
        if isinstance(raw, str):
            raw = tuple(p.strip() for p in raw.split(",") if p.strip())
        object.__setattr__(self, "inputs", tuple(raw))
        unknown = sorted(set(self.inputs) - {"transcript", "ocr", "context"})
        if unknown:
            raise ValueError(
                f"directive '{self.name}': unknown input(s) "
                f"{', '.join(unknown)}. Known: transcript, ocr, context")


@dataclass(frozen=True)
class AnalysisConfig:
    """The analyzer: directives run against a configured model endpoint.

    `backend`: `ollama` uses the native API because it is the only way to set
    num_ctx (the default silently truncates a long transcript); `openai` is
    any OpenAI-compatible chat completions server; `gemini` is native
    generateContent, whose block and finish reasons the OpenAI-compatible
    endpoint collapses. `base_url` empty means the driver's own default.

    `thinking` is only sent when set, and its TYPE selects the wire form: a
    string is a Gemini-3 thinkingLevel, an int a Gemini-2.5 thinkingBudget.
    Thinking tokens share the answer's budget, so default-on thinking with a
    small max_output_tokens can return nothing at all.

    `safety_threshold`, when set, applies to every harm category; unscripted
    speech trips the default filters.

    An empty `model` means unconfigured: the default extraction plan sheds
    analysis, an explicit request refuses. A cloud base_url ships transcripts
    off the machine.
    """
    backend: str = "ollama"
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    context_window: int = 32768
    max_output_tokens: int = 2048
    temperature: float = 0.0
    seed: int = 0
    thinking: str | int | None = None
    safety_threshold: str = ""
    # Gemini's resolution for the images a call carries; empty sends nothing
    # (the model's default). "low" misses visual moments that "medium" keeps.
    media_resolution: str = "medium"
    timeout_s: float = 600.0
    # Spans a reading pass has in flight at once: wall-clock only, no token
    # cost. Bounded because the endpoint answers 503 under load.
    concurrency: int = 4
    max_retries: int = 3
    # close enough for budgeting without a tokenizer per backend
    chars_per_token: float = 4.0
    directives: tuple = ()

    def __post_init__(self):
        if self.backend not in ("ollama", "openai", "gemini"):
            raise ValueError(f"unknown analysis backend '{self.backend}'. "
                             f"Known: ollama, openai, gemini")
        rows = []
        for d in self.directives:
            rows.append(d if isinstance(d, Directive) else Directive(**d))
        object.__setattr__(self, "directives", tuple(rows))


@dataclass(frozen=True)
class RuntimeConfig:
    """The lanes extract() schedules onto.

    `devices` names the GPU lanes ("cuda:0,cuda:1" or a yaml list); empty
    means every visible GPU, and no GPU means one lane on the default device.
    Each device must appear ONCE.

    `slots_per_device` is how many lanes each device becomes. Above 1, a
    capability may build that many resident copies of its model on one card.
    It is declared, not discovered, because free memory and compute headroom
    cannot be safely read from the machine.

    `cpu_lanes` bounds concurrent CPU-bound tasks (keyframe sampling); one
    ffmpeg decode already saturates most desktops.
    """
    devices: tuple[str, ...] = ()
    slots_per_device: int = 1
    cpu_lanes: int = 1
    # concurrent endpoint-bound tasks (analysis)
    network_lanes: int = 1

    def __post_init__(self):
        raw = self.devices
        if isinstance(raw, str):
            raw = tuple(p.strip() for p in raw.split(",") if p.strip())
        raw = tuple(raw)
        object.__setattr__(self, "devices", raw)
        # lanes are keyed by the device string, so a duplicate would silently
        # collapse into one lane
        dupes = sorted({d for d in raw if raw.count(d) > 1})
        if dupes:
            raise ValueError(
                f"runtime.devices names {', '.join(dupes)} more "
                f"than once. One entry per device; use "
                f"runtime.slots_per_device to run several jobs on one device.")
        if self.slots_per_device < 1:
            raise ValueError(
                f"runtime.slots_per_device must be at least 1, "
                f"got {self.slots_per_device}")


@dataclass(frozen=True)
class ExtractionConfig:
    """The default extraction order, for requests that do not choose.
    Capabilities it omits follow in their built-in order: it orders, it never
    selects."""
    order: tuple[str, ...] = ()

    def __post_init__(self):
        raw = self.order
        if isinstance(raw, str):
            raw = tuple(p.strip() for p in raw.split(",") if p.strip())
        object.__setattr__(self, "order", tuple(raw))
        unknown = sorted(set(self.order) - set(EXTRACTABLE))
        if unknown:
            raise ValueError(
                f"unknown capability in extraction.order: {', '.join(unknown)}. "
                f"Known: {', '.join(EXTRACTABLE)}")


@dataclass(frozen=True)
class EngineConfig:
    media: MediaConfig = field(default_factory=MediaConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    keyframes: KeyframesConfig = field(default_factory=KeyframesConfig)
    face_tracking: FaceTrackingConfig = field(default_factory=FaceTrackingConfig)
    face_embedding: FaceEmbeddingConfig = field(default_factory=FaceEmbeddingConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    ocr: OcrConfig = field(default_factory=OcrConfig)
    documents: DocumentsConfig = field(default_factory=DocumentsConfig)
    text: TextConfig = field(default_factory=TextConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Mapping[str, Any]]) -> "EngineConfig":
        sections = {f.name: f.default_factory for f in fields(cls)}
        unknown = sorted(set(data) - set(sections))
        if unknown:
            raise ValueError(
                f"unknown engine config section(s): {', '.join(unknown)}. "
                f"Known: {', '.join(sections)}")
        built = {}
        for name, factory in sections.items():
            section = data.get(name)
            if section is None:
                continue
            built[name] = _build(factory(), name, section)
        return cls(**built)

    def pinned(self, device: str) -> "EngineConfig":
        """This config with every UNSET capability device set to `device`.
        Transcription's "auto" counts as unset."""
        from dataclasses import replace
        out = {}
        for f in fields(self):
            section = getattr(self, f.name)
            current = getattr(section, "device", "absent")
            if current is None or current == "auto":
                out[f.name] = replace(section, device=device)
        return replace(self, **out)

    def describe(self) -> dict:
        """The config as plain data, credentials redacted."""
        out = {}
        for f in fields(self):
            section = getattr(self, f.name)
            row = {k.name: getattr(section, k.name) for k in fields(section)}
            if "hf_token" in row:
                row["hf_token"] = bool(row["hf_token"])
            out[f.name] = row
        return out


def _build(defaults, name: str, section: Mapping[str, Any]):
    known = {f.name for f in fields(defaults)}
    unknown = sorted(set(section) - known)
    if unknown:
        raise ValueError(
            f"unknown key(s) in engine config '{name}': {', '.join(unknown)}. "
            f"Known: {', '.join(sorted(known))}")
    return type(defaults)(**{k: v for k, v in section.items()})
