"""Drive a remote engine over the HTTP surface `server/` exposes.

Polls rather than waiting on `callback_url`: a client behind NAT has nowhere
to receive a callback, but it can always ask.
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Iterable, Mapping

import numpy as np

from .types import (Analysis, ContentSummary, ExtractionResult, Readings,
                    MomentTraits, SectionActivities, TextVectors, as_jsonable, decode,
                    from_jsonable)

RETRY_STATUS = (429, 500, 502, 503, 504)

# urllib's default "Python-urllib/x.y" is banned by Cloudflare's Browser
# Integrity Check (403, error 1010), so the client names itself. Read from the
# environment, not the host's config: the engine imports nothing from the host.
VERSION = os.environ.get("PROMYTHIUM_VERSION", "dev")
USER_AGENT = f"promythium-engine-client/{VERSION}"

# The largest response the host will hold from an engine: a hostile engine
# chooses the size of what it sends, and an unbounded read is a remote OOM.
MAX_RESPONSE_BYTES = 512 * 1024 * 1024


def _read_capped(resp, limit: int) -> bytes:
    """Read at most `limit` bytes, refusing a response that would exceed it.

    One byte over the limit is read deliberately, so an exactly-limit response
    passes and a larger one is caught without trusting Content-Length.
    """
    chunks, seen = [], 0
    while True:
        chunk = resp.read(min(1 << 20, limit + 1 - seen))
        if not chunk:
            break
        chunks.append(chunk)
        seen += len(chunk)
        if seen > limit:
            raise EngineError(
                f"engine response exceeds {limit} bytes; refusing to buffer it")
    return b"".join(chunks)


class EngineError(RuntimeError):
    """The engine refused, or a job failed. Carries the status when there is
    one, so a caller can tell "wrong token" from "no such file"."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class EngineClient:
    def __init__(self, base_url: str, token: str = "", timeout_s: float = 30.0,
                 poll_s: float = 2.0, job_timeout_s: float = 7200.0,
                 max_retries: int = 3, access_id: str = "",
                 access_secret: str = "",
                 access_headers: tuple[str, str] = ("", ""),
                 max_response_bytes: int = MAX_RESPONSE_BYTES):
        # A service token for an access gate in front of the engine, sent in
        # the two headers that gate reads: both or neither. Presenting one
        # gets a 403 that reads exactly like a bad engine token, so a
        # half-wired deployment fails here instead.
        if bool(access_id) != bool(access_secret):
            raise ValueError(
                "access_id and access_secret go together: got only "
                f"{'access_id' if access_id else 'access_secret'}")
        if access_id and not all(access_headers):
            raise ValueError(
                "access_headers must name the two headers the gate reads "
                "the access id and secret from")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.access_id = access_id
        self.access_secret = access_secret
        self.access_headers = access_headers
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.job_timeout_s = job_timeout_s
        self.max_retries = max(1, max_retries)
        self.max_response_bytes = max_response_bytes

    def _call(self, method: str, path: str, payload: Mapping | None = None,
              timeout: float | None = None):
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        if self.token:
            headers["X-Engine-Token"] = self.token
        if self.access_id:
            headers[self.access_headers[0]] = self.access_id
            headers[self.access_headers[1]] = self.access_secret
        body = None
        if payload is not None:
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(f"{self.base_url}{path}", data=body,
                                         headers=headers, method=method)
            try:
                # The URL is the operator's `base_url` plus a fixed API path,
                # never anything a caller's data reaches.
                # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
                with urllib.request.urlopen(
                        req, timeout=timeout or self.timeout_s) as resp:
                    raw = _read_capped(resp, self.max_response_bytes)
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:400].decode(errors="replace")
                if exc.code in RETRY_STATUS and attempt < self.max_retries:
                    time.sleep(min(30.0, 2.0 ** attempt))
                    continue
                raise EngineError(f"{method} {path}: {exc.code} {detail}",
                                  exc.code) from exc
            except urllib.error.URLError as exc:
                # a dropped tunnel is the expected failure: retry it
                if attempt < self.max_retries:
                    time.sleep(min(30.0, 2.0 ** attempt))
                    continue
                raise EngineError(f"{method} {path}: {exc.reason}") from exc
        raise EngineError(f"{method} {path}: out of retries")

    def capabilities(self) -> dict:
        return self._call("GET", "/api/capabilities")

    def submit(self, path: str, capabilities: Iterable[str] | None = None,
               priority: int = 0, context: Mapping | None = None,
               callback_url: str | None = None,
               config: Mapping | None = None) -> str:
        payload = {"path": str(path), "priority": priority}
        if capabilities is not None:
            payload["capabilities"] = list(capabilities)
        if context is not None:
            payload["context"] = dict(context)
        if callback_url:
            payload["callback_url"] = callback_url
        if config:
            # per-job overrides in the ENGINE's vocabulary ({section: {key:
            # value}}); the server refuses typos at submit
            payload["config"] = {k: dict(v) for k, v in config.items()}
        return self._call("POST", "/api/extract", payload)["job_id"]

    def status(self, job_id: str) -> dict:
        return self._call("GET", f"/api/jobs/{job_id}")

    def collect(self, job_id: str) -> dict:
        """The finished envelope, RAW: {job_id, scratch, result}, the result
        still jsonable exactly as the engine published it."""
        return self._call("GET", f"/api/jobs/{job_id}/result",
                          timeout=max(self.timeout_s, 600.0))

    def result(self, job_id: str) -> ExtractionResult:
        return from_jsonable(self.collect(job_id)["result"])

    def extract(self, path: str, capabilities: Iterable[str] | None = None,
                priority: int = 0, context: Mapping | None = None,
                progress: Callable[[str, str], None] | None = None
                ) -> ExtractionResult:
        """Submit, wait, fetch. `progress` gets the same (stage, state) pairs
        the local engine reports, once per transition."""
        job_id = self.submit(path, capabilities, priority, context)
        seen: dict[str, str] = {}
        deadline = time.monotonic() + self.job_timeout_s
        while True:
            state = self.status(job_id)
            if progress:
                for stage, value in (state.get("progress") or {}).items():
                    if seen.get(stage) != value:
                        seen[stage] = value
                        progress(stage, value)
            if state["status"] in ("done", "failed"):
                break
            if state["status"] == "cancelled":
                raise EngineError(f"job {job_id} was cancelled")
            if time.monotonic() > deadline:
                raise EngineError(
                    f"job {job_id} still {state['status']} after "
                    f"{self.job_timeout_s:g}s")
            time.sleep(self.poll_s)
        if state["status"] == "failed" and not state.get("result_path"):
            raise EngineError(f"job {job_id} failed: {state.get('error')}")
        return self.result(job_id)

    def embed_texts(self, texts: Iterable[str], kind: str = "passage",
                    encoder: Mapping | None = None) -> TextVectors:
        """`kind` is "passage" or "query"; `encoder` names the space
        (TextConfig keys) when it is not the engine's default."""
        body: dict = {"texts": list(texts), "kind": kind}
        if encoder:
            body["encoder"] = dict(encoder)
        out = self._call("POST", "/api/embed_texts", body)
        return TextVectors(vectors=np.asarray(out["vectors"], dtype=np.float32),
                           model=out["model"], elapsed_s=0.0)

    def analyze(self, transcription, diarization=None, ocr=None,
                context=None) -> Analysis:
        """Directives over a transcript the caller has."""
        payload = {"transcription": as_jsonable(transcription)}
        if diarization is not None:
            payload["diarization"] = as_jsonable(diarization)
        if ocr:
            payload["ocr_lines"] = [[float(t), str(txt)] for t, txt in ocr]
        if context is not None:
            payload["context"] = dict(context)
        return decode(self._call("POST", "/api/analyze", payload,
                                 timeout=max(self.timeout_s, 1800.0)),
                      Analysis)

    def read_spans(self, transcription, spans, diarization=None, ocr=None,
                   context=None, seen=None) -> "Readings":
        """One reading per span. The whole transcript goes over once and is cut
        on the far side."""
        payload = {"transcription": as_jsonable(transcription),
                   "spans": [dict(s) for s in spans]}
        if diarization is not None:
            payload["diarization"] = as_jsonable(diarization)
        if ocr:
            payload["ocr_lines"] = [[float(t), str(txt)] for t, txt in ocr]
        if context is not None:
            payload["context"] = dict(context)
        if seen:
            payload["seen"] = [[float(a), float(b), str(who)]
                               for a, b, who in seen]
        return decode(self._call("POST", "/api/read_spans", payload,
                                 timeout=max(self.timeout_s, 3600.0)),
                      Readings)

    def section_activities(self, items, labels, instruction=None) -> "SectionActivities":
        """Labels for each item from the label set given, which is the caller's
        configuration, not the engine's."""
        payload = {"items": [dict(i) for i in items],
                   "labels": [{"name": str(lab["name"]),
                               "definition": str(lab["definition"])}
                              for lab in labels]}
        if instruction:
            payload["instruction"] = str(instruction)
        return decode(self._call("POST", "/api/section_activities", payload,
                                 timeout=max(self.timeout_s, 3600.0)),
                      SectionActivities)

    def content_summary(self, items, instruction, context=None, min_points=3,
                      max_points=6) -> "ContentSummary":
        """A summary of one content from its readings."""
        payload = {"items": [dict(i) for i in items],
                   "instruction": str(instruction or ""),
                   "min_points": int(min_points), "max_points": int(max_points)}
        if context is not None:
            payload["context"] = dict(context)
        return decode(self._call("POST", "/api/content_summary", payload,
                                 timeout=max(self.timeout_s, 1800.0)),
                      ContentSummary)

    def moment_traits(self, items, traits, instruction=None, medium=None) -> "MomentTraits":
        """The traits given, judged over each item. Frames travel as paths the
        engine can read; `medium` ("video", "audio" or "document") picks the frame."""
        payload = {"items": [dict(i) for i in items],
                   "traits": [{"slug": str(t["slug"]), "name": str(t["name"]),
                               "definition": str(t["definition"])} for t in traits]}
        if instruction:
            payload["instruction"] = str(instruction)
        if medium:
            payload["medium"] = str(medium)
        return decode(self._call("POST", "/api/moment_traits", payload,
                                 timeout=max(self.timeout_s, 3600.0)),
                      MomentTraits)

    def encode_query(self, text: str, space: str = "text") -> np.ndarray:
        out = self._call("POST", "/api/encode_query",
                         {"text": text, "space": space})
        return np.asarray(out["vector"], dtype=np.float32)

    def encode_image(self, data: bytes, max_pixels: int) -> np.ndarray:
        """A query picture's vector in the keyframe space. The engine applies
        `max_pixels` itself; a refusal comes back 422."""
        out = self._call("POST", "/api/encode_query",
                         {"space": "visual", "max_pixels": int(max_pixels),
                          "image": base64.b64encode(data).decode("ascii")})
        return np.asarray(out["vector"], dtype=np.float32)
