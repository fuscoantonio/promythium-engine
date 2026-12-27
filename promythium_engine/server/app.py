"""The engine's HTTP surface: submit, poll, fetch.

Media travels by path, never by upload: the files are multi-gigabyte and
already on a volume both sides can see. Every mutating route checks the token
when one is set; unset means open.
"""
import base64
import json
import os
import re
import secrets as _secrets
import shutil
import threading
import time
import time as _clock
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field

from ..capabilities.analysis import TRAIT_FRAMES
from ..capabilities.visual import QueryImageRefused
from ..core import EXTRACTABLE, Engine
from ..types import Diarization, Transcription, as_jsonable, decode
from .jobs import CANCELLED, JobQueue

# A job id reaches the filesystem. The router already stops traversal today;
# this guard is what still stands if the route is widened to `{job_id:path}`.
JOB_ID = re.compile(r"[0-9a-f]{32}")


CALLBACK_SCHEMES = ("http://", "https://")
CALLBACK_TIMEOUT_S = 10


def announce(job) -> None:
    """POST the finished job's summary to its callback_url. Best effort.

    A pointer, not a payload: the client mounts the scratch volume and reads
    `result_path` itself. Never fails a job; the outcome lands on
    `callback_status`.
    """
    body = json.dumps(job.summary()).encode()
    for attempt in (1, 2):
        try:
            req = urllib.request.Request(
                job.callback_url, data=body, method="POST",
                headers={"Content-Type": "application/json"})
            # As trusted as whoever submitted the job; the scheme was checked at
            # submit time.
            # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            with urllib.request.urlopen(
                    req, timeout=CALLBACK_TIMEOUT_S) as resp:
                job.callback_status = f"{resp.status}"
                return
        except urllib.error.HTTPError as exc:
            job.callback_status = f"{exc.code}"
        except Exception as exc:
            job.callback_status = f"{type(exc).__name__}: {exc}"[:200]
        if attempt == 1:
            time.sleep(1)


def reap(scratch_root: Path, ttl_s: float, now: float | None = None) -> int:
    """Delete finished jobs' scratch directories older than `ttl_s`.
    Returns how many.

    Off the filesystem rather than the job table: `keep_finished` evicts a
    summary long before the bundle it names. Only directories with a
    result.json are reaped, so a running job's scratch is never deleted.
    """
    if ttl_s <= 0 or not scratch_root.is_dir():
        return 0
    cutoff = (time.time() if now is None else now) - ttl_s
    gone = 0
    for entry in scratch_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        if not JOB_ID.fullmatch(entry.name):
            continue
        result = entry / "result.json"
        try:
            if not result.is_file() or result.stat().st_mtime > cutoff:
                continue
        except OSError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        gone += 1
    return gone


def publish(path: Path, payload) -> None:
    """Write, then rename: a reader must never see half a JSON file under the
    final name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(as_jsonable(payload), ensure_ascii=False))
    tmp.replace(path)


class ExtractRequest(BaseModel):
    path: str
    capabilities: list[str] | None = None
    priority: int = 0
    # host knowledge for this one job, e.g. {"speakers": {...}, "title": ...};
    # the engine stays stateless
    context: dict | None = None
    callback_url: str | None = None
    # per-job overrides onto this engine's config, {section: {key: value}}.
    # The job runs on an overlay engine that builds its own models.
    config: dict | None = None


class EmbedTextsRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    kind: str = "passage"        # passage | query
    # TextConfig keys for the space to embed into; absent means this engine's own
    encoder: dict | None = None


class EncodeQueryRequest(BaseModel):
    text: str = ""
    space: str = "text"          # text | visual
    image: str | None = None     # base64 picture, visual only
    max_pixels: int = 16_000_000


class AnalyzeRequest(BaseModel):
    """A transcript the caller already has, not an extraction. `ocr_lines` is
    [[seconds, text], ...]; `context` carries what the caller learned after
    extraction, such as speaker names."""
    transcription: dict
    diarization: dict | None = None
    ocr_lines: list[tuple[float, str]] | None = None
    context: dict | None = None


class ReadSpansRequest(AnalyzeRequest):
    """The same material as AnalyzeRequest plus the spans to read it in.

    A span is {idx, start, end, title?}: plain numbers, deliberately not
    section ids (see types.py)."""
    spans: list[dict]
    # (start, end, name) for people visible in the content, who may never speak
    seen: list[tuple[float, float, str]] | None = None


class SectionActivitiesRequest(BaseModel):
    """Items to label and the labels to label them with.

    An item is {idx, text, ref?}; `idx` and `ref` are echoed back. A label is
    {name, definition}; the set travels with every call, so the engine holds
    no vocabulary of its own."""
    items: list[dict]
    labels: list[dict]
    instruction: str | None = None


class MomentTraitsRequest(BaseModel):
    """Stretches to judge and the traits to judge them by.

    A stretch is {idx, text, frames, ref?}, `frames` being paths the caller
    placed beside the engine. A trait is {slug, name, definition}. `medium`
    says what the items are, "video" (the default) or "document", and so which
    frame they are judged in."""
    items: list[dict]
    traits: list[dict]
    instruction: str | None = None
    medium: str | None = None


class ContentSummaryRequest(BaseModel):
    """One content's readings to summarise, and what the summary should say.

    An item is {idx, ref?, start, end, chapter?, speakers?, text}; `idx` and
    `ref` are echoed back on each point that cites it. `instruction` is
    required: the engine holds only the frame that makes the answer checkable."""
    items: list[dict]
    instruction: str
    context: dict | None = None
    min_points: int = 3
    max_points: int = 6


def create_app(engine: Engine, concurrency: int = 1,
               scratch_root: str | Path = "scratch",
               token: str = "", keep_finished: int = 32,
               result_ttl_s: float = 0.0,
               evict_on_collect: bool = False) -> FastAPI:
    """`concurrency` is jobs in flight on the one engine, whose lanes
    serialise every model. `keep_finished` bounds the job summaries kept in
    memory, not results, which are read from the scratch."""
    scratch_root = Path(scratch_root)

    def run(job, eng: Engine):
        eng = job.engine or eng
        job.scratch = str(scratch_root / job.id)
        ws = Path(job.scratch)
        parts = ws / "parts"
        result = eng.extract(
            job.path, capabilities=job.capabilities, scratch=job.scratch,
            progress=lambda stage, state: job.progress.__setitem__(stage, state),
            # crash insurance until the complete bundle below supersedes them
            on_result=lambda name, out: publish(parts / f"{name}.json", out),
            context=job.context)
        if result.errors and not result.timings:
            job.error = "; ".join(f"{k}: {v}" for k, v in result.errors.items())
        publish(ws / "result.json", result)
        shutil.rmtree(parts, ignore_errors=True)
        job.result_path = str(ws / "result.json")
        job.timings = dict(result.timings)
        job.errors = dict(result.errors)

    def finished(job):
        """Announce in a thread of its own: this runs on the worker that is
        about to pick up the next job."""
        if not job.callback_url:
            return
        threading.Thread(target=announce, args=(job,), daemon=True,
                         name=f"engine-callback-{job.id[:8]}").start()

    # A timer, not a sweep on request: an idle engine is when the disk should
    # come back, and no request is coming to trigger it.
    if result_ttl_s > 0:
        def _reaper():
            every = max(5.0, min(60.0, result_ttl_s / 4))
            while True:
                _clock.sleep(every)
                reap(scratch_root, result_ttl_s)

        threading.Thread(target=_reaper, daemon=True,
                         name="engine-reaper").start()

    queue = JobQueue(run, contexts=(engine,) * max(1, concurrency),
                     keep_finished=keep_finished, on_finished=finished)
    # The synchronous query routes are serialised: a model object must never
    # see two threads. Do not add a local `import threading` to this function:
    # it makes the name local everywhere in it and breaks the reaper above.
    query_lock = threading.Lock()
    app = FastAPI(title="promythium-engine")
    # the result bundle is mostly vectors as decimal text
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    # compare_digest, not !=: no timing leak
    def require_token(x_engine_token: str = Header(default="")):
        if token and not _secrets.compare_digest(x_engine_token, token):
            raise HTTPException(status_code=401, detail="bad or missing token")

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/api/capabilities", dependencies=[Depends(require_token)])
    def capabilities():
        # `concurrency` is jobs in flight; the engine's lanes are parallelism
        # within one job. `revision` is baked at build time, since the host
        # cannot otherwise tell which code produced a result.
        return {"extractable": list(EXTRACTABLE), "concurrency": concurrency,
                "revision": os.environ.get(
                    "PROMYTHIUM_ENGINE_REVISION", "unknown") or "unknown",
                **engine.describe()}

    @app.post("/api/extract", status_code=202,
              dependencies=[Depends(require_token)])
    def extract(req: ExtractRequest):
        unknown = sorted(set(req.capabilities or []) - set(EXTRACTABLE))
        if unknown:
            raise HTTPException(422, f"unknown capabilities: {', '.join(unknown)}. "
                                     f"Known: {', '.join(EXTRACTABLE)}")
        if not Path(req.path).exists():
            raise HTTPException(422, f"no such file: {req.path}")
        # http(s) only: urllib will happily open file:// on a caller's instruction
        if req.callback_url and not req.callback_url.startswith(CALLBACK_SCHEMES):
            raise HTTPException(422, "callback_url must be http:// or https://")
        overlay = None
        if req.config:
            from dataclasses import asdict

            from ..config import EngineConfig
            data = {k: dict(v) for k, v in asdict(engine.config).items()}
            for section, keys in req.config.items():
                if not isinstance(keys, dict):
                    raise HTTPException(
                        422, f"config.{section} must be a mapping of keys")
                data.setdefault(section, {}).update(keys)
            try:
                overlay = Engine(EngineConfig.from_mapping(data))
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"config refused: {exc}")
        job = queue.submit(req.path, capabilities=req.capabilities,
                           priority=req.priority, context=req.context,
                           callback_url=req.callback_url, engine=overlay)
        return {"job_id": job.id, "status": job.status}

    @app.get("/api/jobs", dependencies=[Depends(require_token)])
    def jobs():
        return {"jobs": queue.jobs()}

    def _job(job_id: str):
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(404, f"no job {job_id}")
        return job

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(require_token)])
    def job_status(job_id: str):
        return _job(job_id).summary()

    @app.get("/api/jobs/{job_id}/result", dependencies=[Depends(require_token)])
    def job_result(job_id: str):
        """Served from the scratch, so a result outlives the job history."""
        if not JOB_ID.fullmatch(job_id):
            raise HTTPException(404, f"no job {job_id}")
        path = scratch_root / job_id / "result.json"
        if not path.exists():
            job = queue.get(job_id)
            if job is None:
                raise HTTPException(404, f"no job {job_id}")
            raise HTTPException(409, f"job {job_id} is {job.status}; no result")
        # The bytes pass through unparsed. The file can vanish between exists()
        # and this read (reaper, or a concurrent evicting fetch): that is a 404.
        try:
            payload = path.read_text()
        except OSError:
            raise HTTPException(404, f"no result for {job_id}") from None
        body = ('{"job_id": %s, "scratch": %s, "result": %s}'
                % (json.dumps(job_id),
                   json.dumps(str(scratch_root / job_id)),
                   payload))
        # Off by default: a client that dies before persisting, or retries after
        # a dropped connection, would find nothing.
        if evict_on_collect:
            shutil.rmtree(scratch_root / job_id, ignore_errors=True)
        return Response(content=body, media_type="application/json")

    @app.delete("/api/jobs/{job_id}", dependencies=[Depends(require_token)])
    def job_cancel(job_id: str):
        job = queue.cancel(job_id)
        if job is None:
            raise HTTPException(404, f"no job {job_id}")
        if job.status != CANCELLED:
            # a no-op wearing a 200 is indistinguishable from a cancel
            raise HTTPException(409, f"job {job_id} is {job.status}; only a "
                                     f"queued job can be cancelled")
        return job.summary()

    @app.post("/api/embed_texts", dependencies=[Depends(require_token)])
    def embed_texts(req: EmbedTextsRequest):
        with query_lock:
            try:
                out = engine.embed_texts(req.texts, kind=req.kind, encoder=req.encoder)
            except ValueError as exc:      # an unknown encoder key is the caller's error
                raise HTTPException(422, str(exc))
        return {"model": out.model, "dim": int(out.vectors.shape[1]),
                "vectors": out.vectors.tolist()}

    @app.post("/api/analyze", dependencies=[Depends(require_token)])
    def analyze(req: AnalyzeRequest):
        try:
            transcription = decode(req.transcription, Transcription)
            diarization = (decode(req.diarization, Diarization)
                           if req.diarization else None)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, f"undecodable transcript: {exc}") from exc
        if not engine.config.analysis.model:
            raise HTTPException(
                409, "this engine has no analysis.model configured")
        # 424, not a bare 500: a client retries a 500, and an exhausted paid
        # balance would be asked again on every attempt. The analyzer's words
        # go back so the caller can tell why.
        try:
            with query_lock:
                out = engine.analyze(
                    transcription, diarization,
                    [tuple(row) for row in req.ocr_lines] if req.ocr_lines else None,
                    req.context)
        except RuntimeError as exc:
            raise HTTPException(424, str(exc)[:500]) from exc
        return as_jsonable(out)

    @app.post("/api/read_spans", dependencies=[Depends(require_token)])
    def read_spans(req: ReadSpansRequest):
        """One reading per span, cut from one copy of the material.

        Without a configured model this is a 409, not an empty result: "no
        analyzer" and "nothing to say" must not look identical."""
        try:
            transcription = decode(req.transcription, Transcription)
            diarization = (decode(req.diarization, Diarization)
                           if req.diarization else None)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, f"undecodable transcript: {exc}") from exc
        if not engine.config.analysis.model:
            raise HTTPException(
                409, "this engine has no analysis.model configured")
        if not req.spans:
            raise HTTPException(422, "no spans to read")
        # Deliberately not under `query_lock`: the analyzer is an endpoint, not
        # a resident model, and holding the lock would pin every synchronous
        # route for the length of a reading pass.
        out = engine.read_spans(
            transcription, req.spans, diarization,
            [tuple(row) for row in req.ocr_lines] if req.ocr_lines else None,
            req.context,
            [tuple(row) for row in req.seen] if req.seen else None)
        return as_jsonable(out)

    @app.post("/api/section_activities", dependencies=[Depends(require_token)])
    def section_activities(req: SectionActivitiesRequest):
        """Labels for each item, from the label set in the request. No lock,
        as in `/api/read_spans`."""
        if not engine.config.analysis.model:
            raise HTTPException(
                409, "this engine has no analysis.model configured")
        if not req.items:
            raise HTTPException(422, "no items to label")
        labels = [lab for lab in req.labels
                  if str(lab.get("name") or "").strip()
                  and str(lab.get("definition") or "").strip()]
        if not labels:
            raise HTTPException(422, "no labels to label with: each needs a "
                                     "name and a definition")
        return as_jsonable(engine.section_activities(req.items, labels, req.instruction))

    @app.post("/api/moment_traits", dependencies=[Depends(require_token)])
    def moment_traits(req: MomentTraitsRequest):
        """The traits in the request, judged over each stretch.

        A frame path that is not an existing JPEG is dropped before anything
        reads it, so this route cannot be asked to read some other file. No
        lock, as in `/api/read_spans`."""
        if not engine.config.analysis.model:
            raise HTTPException(
                409, "this engine has no analysis.model configured")
        if not req.items:
            raise HTTPException(422, "no stretches to judge")
        traits = [t for t in req.traits
                  if str(t.get("slug") or "").strip()
                  and str(t.get("definition") or "").strip()]
        if not traits:
            raise HTTPException(422, "no traits to judge by: each needs a "
                                     "slug and a definition")
        items = [{**i, "frames": [f for f in (i.get("frames") or [])
                                  if str(f).lower().endswith((".jpg", ".jpeg"))
                                  and Path(str(f)).is_file()]}
                 for i in req.items]
        if req.medium is not None and req.medium not in TRAIT_FRAMES:
            raise HTTPException(422, f"unknown medium {req.medium!r}: {', '.join(TRAIT_FRAMES)}")
        return as_jsonable(engine.moment_traits(items, traits, req.instruction, req.medium))

    @app.post("/api/content_summary", dependencies=[Depends(require_token)])
    def content_summary(req: ContentSummaryRequest):
        """A summary of one content from its readings, in one call. No lock, as
        in `/api/read_spans`."""
        if not engine.config.analysis.model:
            raise HTTPException(
                409, "this engine has no analysis.model configured")
        if not any(str(i.get("text") or "").strip() for i in req.items):
            raise HTTPException(422, "no readings to summary")
        if not req.instruction.strip():
            raise HTTPException(422, "no instruction: what a summary says is "
                                     "the caller's to configure")
        return as_jsonable(engine.content_summary(
            req.items, req.instruction, req.context, req.min_points,
            req.max_points))

    @app.post("/api/encode_query", dependencies=[Depends(require_token)])
    def encode_query(req: EncodeQueryRequest):
        if req.space == "visual" and req.image is not None:
            try:
                data = base64.b64decode(req.image, validate=True)
            except ValueError:
                raise HTTPException(422, "image is not base64")
            try:
                with query_lock:
                    vec = engine.encode_visual_images([data], req.max_pixels)[0]
            except QueryImageRefused as exc:
                raise HTTPException(422, str(exc))
            model = engine.config.visual.model
        elif req.space == "visual":
            with query_lock:
                vec = engine.encode_visual_texts([req.text])[0]
            model = engine.config.visual.model
        elif req.space == "text":
            with query_lock:
                vec = engine.embed_texts([req.text]).vectors[0]
            model = engine.config.text.model
        else:
            raise HTTPException(422, "space must be 'text' or 'visual'")
        return {"model": model, "vector": [float(v) for v in vec]}

    app.state.queue = queue
    app.state.engine = engine
    return app
