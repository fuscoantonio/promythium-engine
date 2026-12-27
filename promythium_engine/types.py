"""What the engine returns: extracted data, and nothing of the host's world.

No store ids, no run ids, no workspace: a result must mean the same thing to
an in-process caller, to an HTTP client, and to a host that persists nothing.
Vectors are float32 numpy arrays; narrowing them for storage is the persister's
decision.

Each result carries the model that produced it, so a host can store it beside
the data and refuse a vector space it cannot rank.
"""
import dataclasses
import types as _pytypes
import typing
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Word:
    """One non-empty ASR token on the media's own timeline."""
    start: float
    end: float
    token: str
    probability: float | None


@dataclass(frozen=True)
class Transcription:
    words: tuple[Word, ...]
    model: str
    elapsed_s: float


@dataclass(frozen=True)
class SpeechTurn:
    """One diarized turn. `label` is local to this media (SPEAKER_00...).
    `vector` is None for turns too short to embed stably."""
    start: float
    end: float
    label: str
    vector: np.ndarray | None


@dataclass(frozen=True)
class Diarization:
    turns: tuple[SpeechTurn, ...]
    pipeline: str
    embedder: str
    elapsed_s: float


@dataclass(frozen=True)
class TrackCrop:
    """One landmark-aligned face crop kept for a track, best-quality first.
    The image is BGR uint8, None once dropped by without_pixels."""
    quality: float
    time: float
    image: np.ndarray | None


@dataclass(frozen=True)
class FaceTrack:
    start: float
    end: float
    face_box: tuple[int, int, int, int]
    body_box: tuple[int, int, int, int]
    trajectory: tuple[tuple[float, int, int, int, int], ...]
    score_median: float
    frames: int
    crops: tuple[TrackCrop, ...]


@dataclass(frozen=True)
class FaceTracking:
    tracks: tuple[FaceTrack, ...]
    frame_width: int
    frame_height: int
    frames_seen: int
    sample_fps: float
    model: str
    elapsed_s: float


@dataclass(frozen=True)
class FaceVectors:
    """One vector per track and a local people grouping.

    `tracks` names which track row i describes, since a track can lose every
    crop to the quality gate. Empty when the caller controls its own alignment."""
    vectors: np.ndarray
    labels: tuple[int, ...]
    model: str
    elapsed_s: float
    tracks: tuple[int, ...] = ()


@dataclass(frozen=True)
class ImageVectors:
    """L2-normalised float32 rows, one per input image, input order kept."""
    vectors: np.ndarray
    model: str
    elapsed_s: float


@dataclass(frozen=True)
class OcrPage:
    """Accepted words for one input image, reading order kept. Empty when the
    page failed the gates, indistinguishable from a blank page on purpose."""
    words: tuple[str, ...]


@dataclass(frozen=True)
class OcrResult:
    pages: tuple[OcrPage, ...]
    model: str
    elapsed_s: float
    # pages[i] reads files[i * every_n]. Carried here because only the engine
    # that ran knows it; 0 means an older engine that did not say.
    every_n: int = 0


@dataclass(frozen=True)
class TextVectors:
    vectors: np.ndarray
    model: str
    elapsed_s: float


@dataclass(frozen=True)
class DirectiveResult:
    """One directive's answer: JSON satisfying the directive's schema.
    Interpretive, not extracted, so whoever stores it stores `model` beside it."""
    name: str
    data: Any
    model: str
    elapsed_s: float


@dataclass(frozen=True)
class Analysis:
    results: tuple[DirectiveResult, ...]
    model: str
    context_used: bool
    elapsed_s: float


@dataclass(frozen=True)
class SpanReading:
    """A faithful account of one span, and the span it accounts for.

    `start`/`end` are plain seconds, not a section id. `idx` is the caller's
    own ordering, echoed back so matching does not rely on list order.
    `text` is one field on purpose: splitting it into columns would decide in
    advance which questions are askable.
    """
    idx: int
    start: float
    end: float
    text: str
    model: str
    # an opaque token the caller attached to the span, echoed back untouched
    ref: str | None = None
    # What this reading was made from, as `observation.modality` values, not
    # medium-specific words like `transcript` or `ocr`:
    #   segments  the linguistic content: a transcript, or a page's text
    #   voice     speech turns were present
    #   speakers  those turns carried resolved names, not local labels
    #   text      text read off the visual channel: a screen, or a page image
    #   face      people visible in the span, whether or not they spoke
    used: tuple[str, ...] = ()


@dataclass(frozen=True)
class Readings:
    """What was read, and what would not read.

    `failed` carries (idx, reason) for spans that raised or came back empty.
    It is not an error channel: the successful items are still worth
    persisting, rather than discarded and paid for again on retry.
    """
    items: tuple[SpanReading, ...]
    model: str
    elapsed_s: float
    failed: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class ItemActivity:
    """One label applied to one item, with the words of the item it rests on.

    `evidence` is meant to be copied verbatim from the item's text. The engine
    asks for that and cannot enforce it: the caller keeps the text and checks."""
    activity: str
    evidence: str


@dataclass(frozen=True)
class ItemActivities:
    """The labels for one item, clearest first. `idx` and `ref` are the
    caller's, echoed back untouched."""
    idx: int
    activities: tuple[ItemActivity, ...]
    ref: str | None = None


@dataclass(frozen=True)
class TraitHit:
    """One trait judged present in one stretch: `heat` 1 to 5, a line of why,
    and a quote meant to be verbatim from the transcript, which the caller
    checks."""
    trait: str
    heat: int
    why: str
    quote: str


@dataclass(frozen=True)
class StretchTraits:
    """The traits of one stretch, as the model gave them. `idx` and `ref` are
    the caller's, echoed back untouched."""
    idx: int
    traits: tuple[TraitHit, ...]
    ref: str | None = None


@dataclass(frozen=True)
class MomentTraits:
    """A stretch carrying no trait is in `items` with none: an answer, not a
    failure. `failed` carries (idx, reason); `frames` counts the images
    actually sent, so a judgement made blind is visible as one."""
    items: tuple[StretchTraits, ...]
    model: str
    elapsed_s: float
    failed: tuple[tuple[int, str], ...] = ()
    frames: int = 0


@dataclass(frozen=True)
class SectionActivities:
    """An item with no label that applies is in `items` with no activities: an
    answer, not a failure. `failed` carries (idx, reason) and, like
    `Readings.failed`, is not an error channel."""
    items: tuple[ItemActivities, ...]
    model: str
    elapsed_s: float
    failed: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class SummaryPoint:
    """One point of a summary, resting on one item. `evidence` is meant to be
    verbatim from that item's text, which the caller checks. `idx` and `ref`
    are the caller's keys for the item, echoed back untouched."""
    text: str
    evidence: str
    idx: int
    ref: str | None = None


@dataclass(frozen=True)
class ContentSummary:
    """A summary of one content: a line, and points each citing an item.
    One call per content, so `failed` holds plain reasons, not (idx, why) pairs."""
    line: str
    points: tuple[SummaryPoint, ...]
    model: str
    elapsed_s: float
    failed: tuple[str, ...] = ()


@dataclass(frozen=True)
class KeyframeSample:
    """Keyframes written to disk as NNNNNN.jpg, N the sample index, so the
    filename is the timestamp."""
    directory: str
    files: tuple[str, ...]
    interval_s: float
    elapsed_s: float


@dataclass(frozen=True)
class PageSample:
    """A document's pages written to disk as NNNNNN.jpg, N the page number
    from 1, with each page's width and height in points as displayed."""
    directory: str
    files: tuple[str, ...]
    sizes: tuple[tuple[float, float], ...]
    elapsed_s: float


@dataclass(frozen=True)
class Passage:
    """A stretch of a document's text, `start` and `end` character offsets
    into it. `page` is from 1, None for text with no pages; each box is
    (x0, y0, x1, y1) as fractions of that page, y down, one per line."""
    start: int
    end: int
    page: int | None
    boxes: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True)
class TextPage:
    """Where one page's text sits in the document's, and whether it was read
    by OCR because the page had no text of its own."""
    n: int
    start: int
    end: int
    width: float
    height: float
    ocr: bool


@dataclass(frozen=True)
class DocumentText:
    text: str
    passages: tuple[Passage, ...]
    pages: tuple[TextPage, ...]
    # "text layer", "text", or the OCR model when any page needed it
    model: str
    elapsed_s: float


@dataclass(frozen=True)
class ExtractionResult:
    """Everything one `Engine.extract` pass produced for one media file.
    A capability that did not run is None, never an empty result. One
    exception: face_vectors is also None when every crop failed the quality
    gate, and timings then still records the attempt."""
    media: str
    transcription: Transcription | None = None
    diarization: Diarization | None = None
    face_tracking: FaceTracking | None = None
    face_vectors: FaceVectors | None = None
    keyframes: KeyframeSample | None = None
    frame_vectors: ImageVectors | None = None
    ocr: OcrResult | None = None
    analysis: Analysis | None = None
    pages: PageSample | None = None
    document_text: DocumentText | None = None
    timings: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def without_pixels(result: "ExtractionResult") -> "ExtractionResult":
    """The same result with crop images dropped, so a retained result does
    not hold hundreds of MB of pixels."""
    from dataclasses import replace
    if result.face_tracking is None:
        return result
    tracks = tuple(
        replace(track, crops=tuple(replace(c, image=None) for c in track.crops))
        for track in result.face_tracking.tracks)
    return replace(result,
                   face_tracking=replace(result.face_tracking, tracks=tracks))


def as_jsonable(value: Any) -> Any:
    """Results -> plain JSON types. Crop images are never serialised; they
    travel in the scratch."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, TrackCrop):
        return {"quality": value.quality, "time": value.time}
    if isinstance(value, dict):
        return {k: as_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(v) for v in value]
    if hasattr(value, "__dataclass_fields__"):
        return {f: as_jsonable(getattr(value, f))
                for f in value.__dataclass_fields__}
    return value


def _decode(value, hint):
    """A JSON value as the type its dataclass field declares."""
    origin = typing.get_origin(hint)
    if origin in (_pytypes.UnionType, typing.Union):
        if value is None:
            return None
        inner = [a for a in typing.get_args(hint) if a is not type(None)]
        return _decode(value, inner[0])
    if hint is np.ndarray:
        # .tolist() lost the dtype; the engine emits float32
        return np.asarray(value, dtype=np.float32)
    if origin is tuple:
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(v, args[0]) for v in value)
        return tuple(_decode(v, a) for v, a in zip(value, args))
    if dataclasses.is_dataclass(hint):
        return _decode_dataclass(value, hint)
    if hint is float:
        # JSON integers legitimately arrive for float fields; anything else is
        # refused, or a hostile string rides through to format codes and filenames
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"float field got {type(value).__name__}")
        return float(value)
    if hint in (int, str, bool):
        if not isinstance(value, hint) or (hint is int
                                           and isinstance(value, bool)):
            raise TypeError(f"{hint.__name__} field got {type(value).__name__}")
        return value
    return value


def _decode_dataclass(payload, cls):
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in payload:
            kwargs[f.name] = _decode(payload[f.name], hints[f.name])
        elif (f.default is not dataclasses.MISSING
              or f.default_factory is not dataclasses.MISSING):
            continue
        elif type(None) in typing.get_args(hints[f.name]):
            kwargs[f.name] = None
        else:
            raise ValueError(
                f"{cls.__name__}.{f.name} is missing from the payload")
    return cls(**kwargs)


def decode(payload: Any, cls):
    """`payload` as `cls`, for a request body carrying a result type."""
    return _decode_dataclass(payload, cls)


def from_jsonable(payload: Any) -> "ExtractionResult":
    """The inverse of `as_jsonable`, for a client reading a result over HTTP.

    Crop pixels come back None because they were never sent. A field the
    payload omits and the type cannot hold as None raises: a truncated body
    should fail at the boundary.
    """
    return _decode_dataclass(payload, ExtractionResult)

