"""The engine: capabilities built from one config, owned in one place.

Construction is lazy and cached per capability, and a loaded capability stays
resident for the process lifetime. A host may inject a ready capability
through `overrides`.

`extract` drains a media file through the requested capabilities, isolating
per-capability failures. Vision embeds the JPEG FILES it wrote to scratch,
not the in-memory pixels, so the vectors describe what survives.

extract() schedules onto device LANES (one per GPU slot, plus CPU and network
lanes):
  - a task never starts before its dependencies; the caller's order breaks
    ties among the ready
  - a capability HOMES on the lanes it was built on and waits for them rather
    than loading another copy, up to runtime.slots_per_device copies
  - one lane runs one capability at a time
"""
import threading
import time
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Callable, Mapping, NamedTuple

from . import documents, media
from .config import (DOCUMENT, EXTRACTABLE, NEEDS, NEEDS_VIDEO, SOFT_NEEDS,
                     EngineConfig, TextConfig)
from .protocols import DEFAULTS
from .types import ExtractionResult, KeyframeSample

# (?s) because these messages begin with a blank line and filterwarnings
# anchors the pattern at the start of the message.
for _msg in ("torchcodec", "TensorFloat-32", "degrees of freedom",
             "Could not parse CUDA device", "std\\(\\): degrees"):
    warnings.filterwarnings("ignore", message=rf"(?s).*{_msg}.*")


CAPABILITIES = tuple(DEFAULTS)

# A runner whose precondition is unmet (no tracks, no keyframes) is SKIPPED:
# no timing, no error, result None. Not the same as running and finding nothing.
_SKIP = object()

_TASK_CAP = {"transcription": "transcriber", "diarization": "diarizer",
             "faces": "face_tracker", "face_vectors": "face_embedder",
             "frame_vectors": "image_embedder", "ocr": "ocr_reader",
             # on a GPU lane for the scanned pages it may read
             "document_text": "ocr_reader"}
_CPU_TASKS = {"keyframes", "pages"}
# endpoint-bound: must never squat a GPU lane
_NETWORK_TASKS = {"analysis"}


class Lane(NamedTuple):
    """One schedulable slot on one device. `slot` makes two lanes on the same
    device distinct, so each holds its own copy of a capability."""
    device: str | None
    slot: int = 0


class Engine:
    def __init__(self, config: EngineConfig | None = None,
                 overrides: Mapping[str, object] | None = None):
        self.config = config or EngineConfig()
        unknown = sorted(set(overrides or {}) - set(DEFAULTS))
        if unknown:
            raise ValueError(
                f"unknown capability override(s): {', '.join(unknown)}. "
                f"Known: {', '.join(DEFAULTS)}")
        # an override serves every lane: whoever injects it owns its
        # thread-safety
        self._overrides: dict[str, object] = dict(overrides or {})
        self._cache: dict[tuple[str, str | None], object] = {}
        self._build_lock = threading.RLock()
        # Text embedders a caller asked for by spec, beyond the configured
        # one. Bounded to two: each is a resident model.
        self._spaces: dict[TextConfig, object] = {}
        self._lanes: tuple[Lane, ...] | None = None
        # engine-wide, shared by concurrent extracts
        self._sched = threading.Condition()
        self._busy: dict[Lane, bool] = {}
        self._cpu_active = 0
        self._net_active = 0
        # capability -> the lanes it has a copy on, at most slots_per_device
        self._home: dict[str, list[Lane]] = {}

    def capability(self, name: str):
        return self._cap(name, None)

    def _cap(self, name: str, lane=None):
        """The capability, built for one lane: a Lane, a bare device string,
        or None for the unpinned instance. The cache key carries the slot."""
        if name not in DEFAULTS:
            raise ValueError(f"unknown capability '{name}'. "
                             f"Known: {', '.join(DEFAULTS)}")
        if name in self._overrides:
            return self._overrides[name]
        device = lane.device if isinstance(lane, Lane) else lane
        slot = lane.slot if isinstance(lane, Lane) else 0
        key = (name, device, slot)
        # Reentrant because `_build` reaches back in here: the face tracker
        # takes the face embedder.
        if key not in self._cache:
            with self._build_lock:
                if key not in self._cache:
                    self._cache[key] = self._build(name, device)
        return self._cache[key]

    @staticmethod
    def _pin(section, device: str | None):
        """A section bound to a lane. Explicit devices in config stay; only
        unset (and transcription's "auto") follows the lane."""
        if device is None:
            return section
        current = getattr(section, "device", "pinless")
        if current is None or current == "auto":
            return replace(section, device=device)
        return section

    def _build(self, name: str, device: str | None = None):
        c = self.config
        if name == "transcriber":
            from .capabilities.transcription import FasterWhisperTranscriber
            return FasterWhisperTranscriber(self._pin(c.transcription, device))
        if name == "diarizer":
            from .capabilities.diarization import PyannoteDiarizer
            return PyannoteDiarizer(self._pin(c.diarization, device), c.media)
        if name == "face_embedder":
            from .capabilities.faces import ArcFaceEmbedder
            return ArcFaceEmbedder(self._pin(c.face_embedding, device))
        if name == "face_tracker":
            from .capabilities.faces import RetinaFaceTracker
            # the tracker's appearance check and the track vectors must come
            # from ONE embedder, or the same crop scores differently
            return RetinaFaceTracker(self._pin(c.face_tracking, device), c.media,
                                     embedder=self._cap("face_embedder", device))
        if name == "image_embedder":
            from .capabilities.visual import SiglipEmbedder
            return SiglipEmbedder(self._pin(c.visual, device))
        if name == "ocr_reader":
            from .capabilities.ocr import DoctrReader
            return DoctrReader(self._pin(c.ocr, device))
        if name == "analyzer":
            if c.analysis.backend == "openai":
                from .capabilities.analysis import OpenAICompatAnalyzer
                return OpenAICompatAnalyzer(c.analysis)
            if c.analysis.backend == "gemini":
                from .capabilities.analysis import GeminiAnalyzer
                return GeminiAnalyzer(c.analysis)
            from .capabilities.analysis import OllamaAnalyzer
            return OllamaAnalyzer(c.analysis)
        from .capabilities.text import SentenceTextEmbedder
        return SentenceTextEmbedder(self._pin(c.text, device))

    def _devices(self) -> tuple[Lane, ...]:
        """The GPU lanes: configured, else discovered, else one default lane,
        each split into runtime.slots_per_device slots. Resolved once, because
        homes point at them."""
        if self._lanes is None:
            declared = self.config.runtime.devices
            if declared:
                devices = tuple(declared)
            else:
                try:
                    import torch
                    n = (torch.cuda.device_count()
                         if torch.cuda.is_available() else 0)
                except ImportError:
                    n = 0
                devices = tuple(f"cuda:{i}" for i in range(n)) or (None,)
            slots = max(1, self.config.runtime.slots_per_device)
            self._lanes = tuple(Lane(device, slot)
                                for device in devices
                                for slot in range(slots))
        return self._lanes

    def transcribe(self, path: str):
        return self.capability("transcriber").transcribe(path)

    def diarize(self, path: str):
        return self.capability("diarizer").diarize(path)

    def track_faces(self, path: str):
        return self.capability("face_tracker").track(path)

    def embed_face_tracks(self, track_crops):
        return self.capability("face_embedder").embed_tracks(track_crops)

    def embed_image_files(self, paths):
        return self.capability("image_embedder").embed_files(paths)

    def encode_visual_texts(self, texts: list[str]):
        return self.capability("image_embedder").encode_texts(texts)

    def encode_visual_images(self, blobs: list[bytes], max_pixels: int):
        return self.capability("image_embedder").encode_image_bytes(blobs, max_pixels)

    def read_text(self, paths):
        return self.capability("ocr_reader").read(paths)

    def embed_texts(self, texts: list[str], kind: str = "passage",
                    encoder: Mapping | None = None):
        """Vectors for `texts` in one space. `encoder` names it (ENCODER_KEYS
        of TextConfig); None is this engine's configured one."""
        return self._text_embedder(encoder).embed(texts, kind=kind)

    ENCODER_KEYS = ("model", "query_prefix", "passage_prefix", "dims")

    def _text_embedder(self, encoder: Mapping | None):
        if not encoder:
            return self.capability("text_embedder")
        unknown = sorted(set(encoder) - set(self.ENCODER_KEYS))
        if unknown:
            raise ValueError(f"unknown encoder key(s): {', '.join(unknown)}. "
                             f"Known: {', '.join(self.ENCODER_KEYS)}")
        spec = replace(self.config.text, **{k: encoder[k] for k in self.ENCODER_KEYS if k in encoder})
        if spec == self.config.text or "text_embedder" in self._overrides:
            return self.capability("text_embedder")
        with self._build_lock:
            if spec not in self._spaces:
                if len(self._spaces) >= 2:
                    del self._spaces[next(iter(self._spaces))]
                from .capabilities.text import SentenceTextEmbedder
                self._spaces[spec] = SentenceTextEmbedder(spec)
            return self._spaces[spec]

    def for_work(self, media_path: str):
        """This engine, bound to one media path. Itself, here: a local engine
        holds nothing per media. A remote one returns a view over one pass."""
        return self

    @staticmethod
    def keyframe_files(local_dir) -> tuple[str, ...]:
        """The keyframe names in `local_dir`; a remote engine answers with what
        it sampled."""
        return tuple(sorted(p.name for p in Path(local_dir).glob("*.jpg")))

    def has_video(self, path: str) -> bool:
        return media.has_video(path, ffprobe=self.config.media.ffprobe)

    @staticmethod
    def face_vectors():
        """None: a local caller has the crops and embeds them itself. A remote
        engine returns the vectors it computed."""
        return None

    def analyze(self, transcription, diarization=None, ocr=None, context=None):
        return self.capability("analyzer").analyze(
            transcription, diarization, ocr, context)

    def read_spans(self, transcription, spans, diarization=None, ocr=None,
                   context=None, seen=None):
        return self.capability("analyzer").read_spans(
            transcription, spans, diarization, ocr, context, seen)

    def section_activities(self, items, labels, instruction=None):
        return self.capability("analyzer").section_activities(items, labels, instruction)

    def content_summary(self, items, instruction, context=None, min_points=3,
                      max_points=6):
        return self.capability("analyzer").content_summary(
            items, instruction, context, min_points, max_points)

    def moment_traits(self, items, traits, instruction=None, medium=None):
        return self.capability("analyzer").moment_traits(items, traits, instruction, medium)

    def sample_keyframes(self, path: str, dest_dir) -> KeyframeSample:
        c = self.config.keyframes
        t0 = time.time()
        files = media.extract_keyframes(
            path, dest_dir, interval_s=c.interval_s, max_height=c.max_height,
            quality=c.quality, ffmpeg=self.config.media.ffmpeg)
        return KeyframeSample(directory=str(dest_dir),
                              files=tuple(f.name for f in files),
                              interval_s=c.interval_s,
                              elapsed_s=time.time() - t0)

    def render_pages(self, path: str, dest_dir, only=None):
        c = self.config.documents
        if documents.is_image(path):
            return documents.render_image(path, dest_dir, c.max_height, c.quality)
        if not documents.is_pdf(path):
            raise ValueError(f"{Path(path).name} is neither a PDF nor a picture: only those have pages")
        return documents.render_pages(path, dest_dir, c.max_height, c.quality, only)

    def _document_text(self, path: str, device, scratch, rendered):
        """The text of a PDF or a text file, a scanned page read by OCR from
        its picture: the one already rendered when `pages` ran, else one
        rendered here for it alone."""
        import tempfile
        t0 = time.time()
        if documents.is_image(path):
            return self._image_text(path, device, scratch, rendered, t0)
        if not documents.is_pdf(path):
            if not documents.is_text(path):
                raise ValueError(f"{Path(path).name} is neither a PDF nor a "
                                 f"text file ({', '.join(documents.TEXT_SUFFIXES)})")
            return documents.read_text_file(path)
        c = self.config.documents
        layouts = documents.text_layer(path)
        scanned = [n for n, page in enumerate(layouts, 1)
                   if page.pictured
                   and sum(len(t.strip()) for lines in page.passages
                           for t, _ in lines) < c.min_chars]
        model = "text layer"
        if c.ocr and scanned:
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                have = set(rendered.files) if rendered else set()
                missing = [n for n in scanned if f"{n:06d}.jpg" not in have]
                fresh = (self.render_pages(path, tmp, only=missing)
                         if missing else None)
                paths = [Path(rendered.directory if f"{n:06d}.jpg" in have
                              else fresh.directory) / f"{n:06d}.jpg"
                         for n in scanned]
                read = self._cap("ocr_reader", device).read_lines(paths)
            for n, lines in zip(scanned, read):
                layouts[n - 1] = layouts[n - 1]._replace(
                    passages=documents.paragraphs(lines), ocr=True)
            oc = self.config.ocr
            model = f"text layer, {oc.det_arch}+{oc.reco_arch}"
        return documents.assemble(layouts, model, round(time.time() - t0, 3))

    def _image_text(self, path: str, device, scratch, rendered, t0):
        """A picture's text, read by OCR from its one page (#23): the page
        `pages` rendered, else one rendered here. None found is no passages."""
        import tempfile
        c = self.config.documents
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            page = (Path(rendered.directory) / "000001.jpg"
                    if rendered and "000001.jpg" in rendered.files
                    else Path(self.render_pages(path, tmp).directory) / "000001.jpg")
            w, h = documents.verify_image(path) or (0, 0)
            lines = (self._cap("ocr_reader", device).read_lines([page])[0]
                     if c.ocr else [])
        oc = self.config.ocr
        layout = documents.Layout(width=float(w), height=float(h),
                                  passages=documents.paragraphs(lines), ocr=True, pictured=True)
        return documents.assemble([layout], f"{oc.det_arch}+{oc.reco_arch}" if c.ocr else "none",
                                  round(time.time() - t0, 3))

    def describe(self) -> dict:
        # `lanes` is a COUNT, never device names. Reported only once resolved:
        # `_devices()` imports torch and takes a CUDA context, which a status
        # query must not cost. None means "not resolved yet".
        return {"capabilities": {n: {"loaded": n in self._cache,
                                     "default": ".".join(DEFAULTS[n])}
                                 for n in DEFAULTS},
                "lanes": None if self._lanes is None else len(self._lanes),
                "config": self.config.describe()}

    def extraction_order(self) -> tuple[str, ...]:
        listed = self.config.extraction.order
        return listed + tuple(c for c in EXTRACTABLE if c not in listed)

    def extract(self, path: str, capabilities: tuple[str, ...] | None = None,
                scratch: str | Path | None = None,
                progress: Callable[[str, str], None] | None = None,
                context: Mapping | None = None,
                on_result: Callable[[str, object], None] | None = None
                ) -> ExtractionResult:
        """Drain `path` through the requested capabilities, across the lanes.

        `capabilities` is selection AND priority (None means everything, in
        extraction_order()): among ready tasks the earliest-listed gets a lane
        first. Dependencies are hoisted, so order never changes the result.

        `on_result(name, result)` hands each result over the moment it exists.
        Deliveries are serialised under one lock, since capabilities finish on
        different threads. A callback that raises is recorded in `errors` and
        does not void the pass: the result is still in the returned bundle.
        """
        requested = list(capabilities if capabilities is not None
                         else self.extraction_order())
        unknown = sorted(set(requested) - set(EXTRACTABLE))
        if unknown:
            raise ValueError(f"unknown extraction(s): {', '.join(unknown)}. "
                             f"Known: {', '.join(EXTRACTABLE)}")
        ordered = list(dict.fromkeys(requested))
        # The default plan follows the file: a document gets the document
        # capabilities and nothing else, media everything else.
        if capabilities is None:
            if documents.is_document(path):
                ordered = [c for c in ordered if c in DOCUMENT
                           and (c != "pages" or not documents.is_text(path))]
            else:
                ordered = [c for c in ordered if c not in DOCUMENT]
        # unconfigured analysis is shed from the DEFAULT plan; an explicit
        # request keeps it, and the capability then refuses with the reason
        if (capabilities is None and not self.config.analysis.model
                and "analysis" in ordered):
            ordered.remove("analysis")
        wanted = set(ordered)
        for cap in ordered:
            wanted.update(NEEDS.get(cap, ()))
        m = self.config.media
        if wanted & NEEDS_VIDEO and not media.has_video(path, ffprobe=m.ffprobe):
            ordered = [c for c in ordered if c not in NEEDS_VIDEO]
        if set(ordered) & NEEDS_VIDEO and scratch is None:
            raise ValueError(
                "vision extraction writes keyframes and crops as files; "
                "pass a scratch directory or drop the vision capabilities")
        if "pages" in ordered and scratch is None:
            raise ValueError("pages are written as files; pass a scratch "
                             "directory or drop pages")

        if scratch is not None:
            Path(scratch).mkdir(parents=True, exist_ok=True)

        plan: list[str] = []

        def add(name: str):
            if name in plan:
                return
            for dep in NEEDS.get(name, ()):
                add(dep)
            plan.append(name)

        for cap in ordered:
            add(cap)

        results: dict[str, object] = {}
        timings: dict[str, float] = {}
        errors: dict[str, str] = {}
        say = progress or (lambda stage, state: None)
        deliver = threading.Lock()

        def step(name: str, fn):
            say(name, "running")
            t0 = time.time()
            try:
                out = fn()
            except Exception as exc:
                # one capability failing must not void the others' work
                errors[name] = f"{type(exc).__name__}: {exc}"
                say(name, "failed")
                return None
            if out is _SKIP:
                say(name, "skipped")
                return None
            timings[name] = round(time.time() - t0, 3)
            if on_result is not None:
                # timing before delivery, state after: a caller that sees
                # "done" already has the result, and a slow host cannot
                # inflate the timing
                with deliver:
                    try:
                        on_result(name, out)
                    except Exception as exc:
                        errors[f"{name}:on_result"] = f"{type(exc).__name__}: {exc}"
            say(name, "done")
            return out

        def keyframe_paths():
            keyframes = results.get("keyframes")
            if keyframes is None or not keyframes.files:
                return None
            root = Path(keyframes.directory)
            return [root / f for f in keyframes.files]

        def run_face_vectors(device):
            tracking = results.get("faces")
            if tracking is None or not tracking.tracks:
                return _SKIP
            return self._track_vectors(tracking, Path(scratch) / "crops",
                                       device)

        def run_frame_vectors(device):
            paths = keyframe_paths()
            if paths is None:
                return _SKIP
            return self._cap("image_embedder", device).embed_files(paths)

        def run_ocr(device):
            paths = keyframe_paths()
            if paths is None:
                return _SKIP
            stride = max(1, self.config.ocr.every_n)
            # stamped beside the slice, so the reported stride is the applied one
            return replace(self._gated_ocr(paths[::stride], device),
                           every_n=stride)

        def run_analysis(device):
            transcription = results.get("transcription")
            if transcription is None:
                return _SKIP
            ocr_lines = None
            keyframes, pages = results.get("keyframes"), results.get("ocr")
            if keyframes is not None and pages is not None:
                # the stride the OCR result reports; the config only for a
                # result that does not say
                every_n = max(1, getattr(pages, "every_n", 0)
                              or self.config.ocr.every_n)
                ocr_lines = []
                for fname, page in zip(keyframes.files[::every_n],
                                       pages.pages):
                    if not page.words:
                        continue
                    try:
                        idx = int(Path(fname).stem)
                    except ValueError:
                        continue
                    ocr_lines.append(((idx - 1) * keyframes.interval_s,
                                      " ".join(page.words)))
            return self._cap("analyzer", None).analyze(
                transcription, results.get("diarization"), ocr_lines, context)

        runners = {
            "transcription": lambda dev: self._cap("transcriber",
                                                   dev).transcribe(path),
            "diarization": lambda dev: self._cap("diarizer", dev).diarize(path),
            "keyframes": lambda dev: self.sample_keyframes(
                path, Path(scratch) / "frames"),
            "faces": lambda dev: self._cap("face_tracker", dev).track(path),
            "face_vectors": run_face_vectors,
            "frame_vectors": run_frame_vectors,
            "ocr": run_ocr,
            "analysis": run_analysis,
            "pages": lambda dev: self.render_pages(path, Path(scratch) / "pages"),
            "document_text": lambda dev: self._document_text(
                path, dev, scratch, results.get("pages")),
        }

        self._schedule(plan, runners, results, step)

        return ExtractionResult(
            media=str(path),
            transcription=results.get("transcription"),
            diarization=results.get("diarization"),
            face_tracking=results.get("faces"),
            face_vectors=results.get("face_vectors"),
            keyframes=results.get("keyframes"),
            frame_vectors=results.get("frame_vectors"),
            ocr=results.get("ocr"),
            analysis=results.get("analysis"),
            pages=results.get("pages"),
            document_text=results.get("document_text"),
            timings=timings, errors=errors)

    def _schedule(self, plan, runners, results, step):
        """Run the plan across the lanes, under one engine-wide lock so
        concurrent extracts arbitrate the same hardware.

        A GPU task goes to an idle lane the capability already has a copy on,
        else claims a free lane as an additional home (up to
        slots_per_device), else waits. A worker that dies still frees its
        lane, or every later task would wait forever.
        """
        lanes = self._devices()
        max_homes = max(1, self.config.runtime.slots_per_device)
        cpu_lanes = max(1, self.config.runtime.cpu_lanes)
        net_lanes = max(1, self.config.runtime.network_lanes)
        done: set[str] = set()
        launched: set[str] = set()

        def pick_locked():
            for name in plan:
                if name in launched:
                    continue
                if any(dep in plan and dep not in done
                       for dep in (NEEDS.get(name, ())
                                   + SOFT_NEEDS.get(name, ()))):
                    continue
                if name in _CPU_TASKS:
                    if self._cpu_active < cpu_lanes:
                        return name, "cpu", None
                    continue
                if name in _NETWORK_TASKS:
                    if self._net_active < net_lanes:
                        return name, "net", None
                    continue
                capname = _TASK_CAP[name]
                homes = self._home.get(capname, ())
                for lane in homes:
                    if not self._busy.get(lane, False):
                        return name, "gpu", lane
                if len(homes) < max_homes:
                    for lane in lanes:
                        if lane in homes:
                            continue
                        if not self._busy.get(lane, False):
                            return name, "gpu", lane
            return None

        def claim_locked(name, kind, device):
            launched.add(name)
            if kind == "cpu":
                self._cpu_active += 1
                return
            if kind == "net":
                self._net_active += 1
                return
            self._busy[device] = True
            self._claim_home(_TASK_CAP[name], device)
            if name == "faces":
                # tracking embeds crops through the face embedder on its lane
                self._claim_home("face_embedder", device)

        def work(name, kind, device):
            out = None
            try:
                out = step(name, lambda: runners[name](device))
            finally:
                with self._sched:
                    results[name] = out
                    done.add(name)
                    if kind == "cpu":
                        self._cpu_active -= 1
                    elif kind == "net":
                        self._net_active -= 1
                    else:
                        self._busy[device] = False
                    self._sched.notify_all()

        with self._sched:
            while len(done) < len(plan):
                picked = pick_locked()
                if picked is None:
                    self._sched.wait()
                    continue
                name, kind, device = picked
                claim_locked(name, kind, device)
                threading.Thread(target=work, args=(name, kind, device),
                                 daemon=True,
                                 name=f"engine-{name}").start()

    def _claim_home(self, capname: str, lane) -> None:
        """Record that `capname` has a copy on `lane`. Called under the
        scheduler lock."""
        homes = self._home.setdefault(capname, [])
        if lane not in homes:
            homes.append(lane)

    def _gated_ocr(self, paths, device: str | None = None):
        """OCR with the min-words page gate applied, since extract() is the
        host here."""
        from .types import OcrPage
        result = self._cap("ocr_reader", device).read(paths)
        return replace(result, pages=tuple(
            page if len(page.words) >= self.config.ocr.min_words else OcrPage(())
            for page in result.pages))

    def _track_vectors(self, tracking, crops_dir: Path,
                       device: str | None = None):
        """Write each track's aligned crops as JPEGs, then embed the FILES.

        The disk round-trip is deliberate: the stored crop is what a later
        re-embed reads, so the vectors must describe those exact pixels, JPEG
        loss included.
        """
        import cv2
        crops_dir.mkdir(parents=True, exist_ok=True)
        for old in crops_dir.glob("*.jpg"):
            old.unlink()
        by_track = []
        for track_no, track in enumerate(tracking.tracks):
            paths = []
            for crop in track.crops:
                p = crops_dir / f"{track_no:05d}_{crop.time:09.2f}.jpg"
                cv2.imwrite(str(p), crop.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                paths.append(p)
            by_track.append(paths)
        loaded = [(i, [img for img in (cv2.imread(str(p)) for p in paths)
                       if img is not None])
                  for i, paths in enumerate(by_track)]
        kept = [i for i, images in loaded if images]
        images = [images for _, images in loaded if images]
        if not images:
            return None
        vectors = self._cap("face_embedder", device).embed_tracks(images)
        return replace(vectors, tracks=tuple(kept))
