"""Interpretive directives over extracted data, answered by a model endpoint.

These are judgements, so:
  - every claim-bearing schema demands verbatim evidence quotes with
    timestamps, so a claim can be checked
  - decoding is schema-constrained, and every result carries its model
  - per-call output stays short: hallucinations concentrate in the tails of
    long generations, so long material is chunked and merged

The drivers speak plain HTTP via the stdlib.
"""
import http.client
import base64
import json
import re
import socket
from concurrent.futures import ThreadPoolExecutor
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Mapping, Sequence

from ..config import AnalysisConfig, Directive
from ..types import (Analysis, ContentSummary, Diarization, DirectiveResult,
                     ItemActivities, ItemActivity, Readings, SummaryPoint,
                     MomentTraits, SectionActivities, SpanReading, StretchTraits,
                     TraitHit, Transcription)

_EVIDENCE = {
    "type": "array",
    "items": {"type": "object",
              "properties": {"t": {"type": "number"},
                             "quote": {"type": "string"}},
              "required": ["t", "quote"]},
}

# The span directive. Not named `summary`: the directive name travels into the
# host's `observation.evidence_type` and must agree with `section.reading`.
READING = Directive(
    name="reading",
    instruction=(
        "Write a READING of this span: a faithful, specific "
        "account of what actually happens in it. Someone who never saw it "
        "must be able to read it and know what took place; someone "
        "searching months later must be able to find this span by describing "
        "what they half-remember about it.\n"
        "Include, where the material supports it: what happens, in order, "
        "concretely; who speaks and who is discussed, by name; claims, jokes, "
        "bits, arguments, reactions, and how they land; proper nouns -- "
        "people, brands, places, titles, products; and what is on screen "
        "where on-screen text is given.\n"
        "Be faithful to the REGISTER of the source. Unscripted material is "
        "often crude, profane or offensive; report it plainly, without "
        "euphemism, sanitising, moralising or warning the reader. A sanitised "
        "record is a FALSE record, and it makes the span unfindable by anyone "
        "searching for what actually happened.\n"
        "Never invent: everything must be supported by the material given. "
        "When you cite the position of something, cite it as (t=N) using the "
        "(t=N) stamps in the material, and in no other form.\n"
        "Write flowing prose, not bullet points, with no preamble."),
    schema={"type": "object",
            "properties": {"reading": {"type": "string"}},
            "required": ["reading"]},
    inputs=("transcript", "ocr", "context"),
)

# The frame for labelling a stretch from its reading. The labels themselves
# are the caller's configuration and arrive with every request. The wording
# was measured; the "substantial part" sentence stops over-labelling.
ACTIVITY_INSTRUCTION = (
    "You label a stretch of a recorded show by WHAT IS HAPPENING in it, from a "
    "summary of that stretch. Labels describe what happens, never how funny or "
    "good it is, and several can apply at once: an argument played for laughs "
    "is still an argument. Label only what takes up a substantial part of the "
    "stretch, never a single passing moment. Use only these labels:")
ACTIVITY_EVIDENCE = (
    "For each label that clearly applies, give as evidence a phrase or sentence "
    "copied EXACTLY from the summary. Give at most four labels, the clearest "
    "first. If none clearly applies, give none.")
#: Enforced on the answer too, because not every backend honours `maxItems`.
MAX_ACTIVITIES = 4

#: An endpoint answer about the ACCOUNT, not the item (402 balance empty, 429
#: quota): every later item would get the same answer, so the pass stops
#: asking. The host matches the same words to hold paid work.
ACCOUNT_STOP = re.compile(r"answered (402|429)\b")


def activity_system(labels: Sequence[Mapping], instruction: str | None = None) -> str:
    lines = "\n".join(f"- {lab['name']}: {lab['definition']}" for lab in labels)
    return f"{instruction or ACTIVITY_INSTRUCTION}\n{lines}\n\n{ACTIVITY_EVIDENCE}"


def activity_schema(names: Sequence[str]) -> dict:
    return {"type": "object", "properties": {"activities": {
        "type": "array", "maxItems": MAX_ACTIVITIES, "items": {
            "type": "object",
            "properties": {"activity": {"type": "string", "enum": list(names)},
                           "evidence": {"type": "string"}},
            "required": ["activity", "evidence"]}}},
        "required": ["activities"]}


# The frame for judging which of the caller's traits a stretch of about a
# minute carries, from its transcript lines and a few frames. The wording was
# measured; a "relative to the video" heat scale measured worse.
MOMENT_TRAIT_INSTRUCTION = (
    "You review one stretch of a video for a show's research team, who react "
    "to videos on air and need the moments worth stopping for.\n\n"
    "You are given the transcript of about one minute, each line with its time "
    "in seconds as [t=N], and frames from the stretch. Say which of the TRAITS "
    "below the stretch carries, if any. Most stretches carry none: answer with "
    "an empty list then. Never stretch a definition to fit.\n\n"
    "For each trait it does carry:\n"
    "- heat: 1 to 5, how strongly. 5 is a moment the team would certainly stop "
    "the video for; 3 is worth a look; below 3, leave it out.\n"
    "- why: one sentence a producer can act on, concrete about what happens, "
    "never \"the speakers discuss\".\n"
    "- quote: copied EXACTLY from the transcript, a few words to two sentences, "
    "the line where it happens. For a trait judged from the frames, quote the "
    "words said while it happens.\n\n"
    "Be faithful to the register: the material is often offensive, and naming "
    "what is said is the job.")
# The same judgement over a document, a page (or a page's worth of text) at a
# time: its passages marked [p=N], and a picture of the page when it has one.
# Measured on two real PDFs; every quote was on its page.
DOCUMENT_TRAIT_INSTRUCTION = (
    "You review one page of a document for a research team, who need the "
    "passages worth stopping for.\n\n"
    "You are given the page's text, each passage marked [p=N], and a picture of "
    "the page when there is one. Say which of the TRAITS below the page carries, "
    "if any. Most pages carry none: answer with an empty list then. Never stretch "
    "a definition to fit.\n\n"
    "For each trait it does carry:\n"
    "- heat: 1 to 5, how strongly. 5 is a passage the team would certainly stop "
    "for; 3 is worth a look; below 3, leave it out.\n"
    "- why: one sentence a researcher can act on, concrete about what the passage "
    "says.\n"
    "- quote: copied EXACTLY from the page text, a few words to two sentences.")
# The video's judgement over a recording with no picture (#13): its words alone,
# so nothing is said of frames, and nothing can be judged from what is seen.
AUDIO_TRAIT_INSTRUCTION = (
    "You review one stretch of a recording for a research team, who need the "
    "moments worth stopping for.\n\n"
    "You are given the transcript of about one minute, each line with its time "
    "in seconds as [t=N]. There is no picture: judge only what is said. Say which "
    "of the TRAITS below the stretch carries, if any. Most stretches carry none: "
    "answer with an empty list then. Never stretch a definition to fit.\n\n"
    "For each trait it does carry:\n"
    "- heat: 1 to 5, how strongly. 5 is a moment the team would certainly stop "
    "the recording for; 3 is worth a look; below 3, leave it out.\n"
    "- why: one sentence a producer can act on, concrete about what is said, "
    "never \"the speakers discuss\".\n"
    "- quote: copied EXACTLY from the transcript, a few words to two sentences, "
    "the line where it happens.\n\n"
    "Be faithful to the register: the material is often offensive, and naming "
    "what is said is the job.")
#: What the items are -> the frame they are judged in.
TRAIT_FRAMES = {"video": MOMENT_TRAIT_INSTRUCTION, "audio": AUDIO_TRAIT_INSTRUCTION,
                "document": DOCUMENT_TRAIT_INSTRUCTION}
MAX_TRAITS = 4


def moment_trait_system(traits: Sequence[Mapping], instruction: str | None = None,
                        medium: str | None = None) -> str:
    """The caller's own instruction if it gives one, else the frame for what the
    items are: a video's stretches by default, a recording's, or a document's pages."""
    if medium is not None and medium not in TRAIT_FRAMES:
        raise ValueError(f"unknown medium {medium!r}: {', '.join(TRAIT_FRAMES)}")
    lines = "\n".join(f"- {t['slug']} ({t['name']}): {t['definition']}" for t in traits)
    return f"{instruction or TRAIT_FRAMES[medium or 'video']}\n\nTRAITS:\n{lines}"


def moment_trait_schema(slugs: Sequence[str]) -> dict:
    return {"type": "object", "properties": {"traits": {
        "type": "array", "maxItems": MAX_TRAITS, "items": {
            "type": "object",
            "properties": {"trait": {"type": "string", "enum": list(slugs)},
                           "heat": {"type": "integer"},
                           "why": {"type": "string"},
                           "quote": {"type": "string"}},
            "required": ["trait", "heat", "why", "quote"]}}},
        "required": ["traits"]}


# The frame that makes a content summary checkable; the caller's instruction
# goes before it and never replaces it, because the caller's check depends on
# it: every point names ONE reading by its number (from 1) and quotes it.
SUMMARY_FRAME = (
    "The material is the READINGS of one recorded content, in the order they "
    "happen. Each reading is a faithful account of one stretch of it, headed by "
    "its number and its times, the chapter it falls in and who spoke in it, and "
    "it cites positions as (t=N), in seconds.\n"
    "Answer with `line`, one sentence, and `points`, between {lo} and {hi} of "
    "them, in the order they happen. Every point rests on ONE reading: give that "
    "reading's number as `reading`, and as `evidence` a phrase or sentence "
    "copied EXACTLY, word for word, from that reading, which supports the "
    "point. A point whose evidence is not in the reading it names is thrown "
    "away.")


def _points_bounds(min_points, max_points) -> tuple[int, int]:
    """(lo, hi), each at least 1 and lo never above hi; a bound may arrive as
    a string."""
    try:
        lo = max(1, int(min_points))
    except (TypeError, ValueError):
        lo = 3
    try:
        hi = max(1, int(max_points))
    except (TypeError, ValueError):
        hi = 6
    return min(lo, hi), max(lo, hi)


def summary_system(instruction: str, min_points=3, max_points=6) -> str:
    lo, hi = _points_bounds(min_points, max_points)
    return f"{(instruction or '').strip()}\n\n{SUMMARY_FRAME.format(lo=lo, hi=hi)}"


def summary_user(items: Sequence[Mapping], context: Mapping | None = None) -> str:
    context = dict(context or {})
    head = []
    if context.get("title"):
        head.append(f"Title: {context['title']}")
    if context.get("date"):
        head.append(f"Published: {context['date']}")
    blocks = []
    for n, item in enumerate(items, 1):
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        lines = [f"READING {n}, {_clock(start)} to {_clock(end)} "
                 f"(t={start:.0f} to t={end:.0f})"]
        if item.get("chapter"):
            lines.append(f"Chapter: {item['chapter']}")
        speakers = [str(s) for s in (item.get("speakers") or ()) if s]
        if speakers:
            lines.append(f"Spoke: {', '.join(speakers)}")
        lines.append(str(item.get("text") or "").strip())
        blocks.append("\n".join(lines))
    return "\n\n".join(["\n".join(head)] + blocks if head else blocks)


def summary_schema(min_points=3, max_points=6) -> dict:
    """`parse_summary` enforces the most points too, because not every
    backend honours `maxItems`."""
    lo, hi = _points_bounds(min_points, max_points)
    return {"type": "object", "properties": {
        "line": {"type": "string"},
        "points": {"type": "array", "minItems": lo, "maxItems": hi, "items": {
            "type": "object",
            "properties": {"text": {"type": "string"},
                           "reading": {"type": "integer"},
                           "evidence": {"type": "string"}},
            "required": ["text", "reading", "evidence"]}}},
        "required": ["line", "points"]}


def summary_request(items: Sequence[Mapping], instruction: str,
                  context: Mapping | None = None, min_points=3,
                  max_points=6) -> tuple[str, str, dict]:
    """(system, user, schema): exactly what `content_summary` sends."""
    return (summary_system(instruction, min_points, max_points),
            summary_user(items, context), summary_schema(min_points, max_points))


def parse_summary(data, items: Sequence[Mapping], max_points=6
                ) -> tuple[str, tuple[SummaryPoint, ...]]:
    """(line, points) from the model's answer, each point carrying the keys of
    the item its number names. A number naming no item is kept with idx -1, so
    the caller counts it as dropped rather than never hearing of it."""
    _lo, hi = _points_bounds(1, max_points)
    by_number = {n: item for n, item in enumerate(items, 1)}
    points = []
    for p in (data or {}).get("points") or ():
        if not isinstance(p, dict):
            continue
        try:
            item = by_number.get(int(p.get("reading")))
        except (TypeError, ValueError):
            item = None
        points.append(SummaryPoint(
            text=str(p.get("text") or ""), evidence=str(p.get("evidence") or ""),
            idx=int(item.get("idx", -1)) if item is not None else -1,
            ref=item.get("ref") if item is not None else None))
        if len(points) >= hi:
            break
    return str((data or {}).get("line") or "").strip(), tuple(points)


# Overridable by name from config; an unknown name in config ADDS a directive.
BUILT_IN = (
    Directive(
        name="summary",
        instruction=(
            "Write a conceptual summary of this content: what it is about, what "
            "actually happens, what positions are taken. Ground every part "
            "in the material; do not pad. Also give a single sentence "
            "essence."),
        schema={"type": "object",
                "properties": {"summary": {"type": "string"},
                               "one_liner": {"type": "string"}},
                "required": ["summary", "one_liner"]},
    ),
    Directive(
        name="subjects",
        instruction=(
            "List the people, organizations, works and concepts REPRESENTED "
            "in this material -- discussed or shown, not merely speaking. "
            "For each: its name, what kind of thing it is, and a description "
            "of what it represents IN THIS WORK (not general knowledge). "
            "Only include subjects the material itself supports, each with "
            "verbatim evidence."),
        schema={"type": "object",
                "properties": {"subjects": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"},
                                   "kind": {"type": "string",
                                            "enum": ["person", "organization",
                                                     "work", "concept"]},
                                   "description": {"type": "string"},
                                   "evidence": _EVIDENCE},
                    "required": ["name", "kind", "description", "evidence"]}}},
                "required": ["subjects"]},
    ),
    Directive(
        name="topics",
        instruction=(
            "List the topics this content spends real time on, in order of the "
            "time spent. Short human-readable labels, one line of what is "
            "said about each, evidence from where the topic is discussed."),
        schema={"type": "object",
                "properties": {"topics": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"label": {"type": "string"},
                                   "about": {"type": "string"},
                                   "evidence": _EVIDENCE},
                    "required": ["label", "about", "evidence"]}}},
                "required": ["topics"]},
    ),
    Directive(
        name="speaker_names",
        instruction=(
            "The speakers carry anonymous labels. Propose real names for "
            "them using ONLY evidence inside the material: someone addressed "
            "by name who then responds, self-introductions, a host "
            "introducing a guest, a name on screen. The person NAMED in an "
            "utterance is almost never its speaker -- they are usually the "
            "addressee. Propose nothing for a speaker the material never "
            "names; never guess from general knowledge. These are proposals "
            "for human review, not facts."),
        schema={"type": "object",
                "properties": {"speakers": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"label": {"type": "string"},
                                   "name": {"type": "string"},
                                   "confidence": {"type": "string",
                                                  "enum": ["high", "medium",
                                                           "low"]},
                                   "evidence": _EVIDENCE},
                    "required": ["label", "name", "confidence", "evidence"]}}},
                "required": ["speakers"]},
    ),
)

_SYSTEM = (
    "You analyze one piece of media from its transcript and on-screen text. "
    "Answer ONLY with JSON matching the given schema. Claim only what the "
    "provided material supports. Every evidence quote must be VERBATIM from "
    "the material, with the timestamp (in seconds) where it occurs.")


def _clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"


def render_transcript(transcription: Transcription,
                      diarization: Diarization | None,
                      speakers: Mapping[str, str] | None = None) -> str:
    """Words + turns -> one line per speaker turn, stamped
    `Name [h:mm:ss] (t=seconds):`. The seconds form is what evidence quotes
    cite, so it must appear in the material. Without diarization, a stamp
    every minute.
    """
    speakers = speakers or {}
    words = transcription.words
    if diarization is None or not diarization.turns:
        lines, mark = [], None
        for w in words:
            if mark is None or w.start - mark >= 60.0:
                mark = w.start
                lines.append(f"\n[{_clock(mark)}] (t={mark:.0f})")
            lines.append(w.token)
        return " ".join(lines).strip()

    turns = sorted(diarization.turns, key=lambda t: t.start)
    texts: list[list[str]] = [[] for _ in turns]
    i = 0
    for w in words:
        mid = (w.start + w.end) / 2
        while i + 1 < len(turns) and mid >= turns[i].end:
            i += 1
        texts[i].append(w.token)

    lines: list[str] = []
    last_label = None
    for turn, tokens in zip(turns, texts):
        if not tokens:
            continue
        who = speakers.get(turn.label, turn.label)
        text = " ".join(tokens)
        if who == last_label:
            lines[-1] += " " + text
        else:
            lines.append(f"{who} [{_clock(turn.start)}] "
                         f"(t={turn.start:.0f}): {text}")
            last_label = who
    return "\n".join(lines)


def _ocr_tokens(text: str) -> frozenset:
    """A line's token set for near-duplicate comparison. Single characters
    are dropped because that is where OCR noise concentrates."""
    return frozenset(w for w in re.findall(r"[A-Za-z0-9]+", text.upper())
                     if len(w) > 1)


def collapse_ocr(lines: Sequence[tuple[float, str]],
                 threshold: float = 0.35) -> list[tuple[float, str]]:
    """Drop lines that repeat the last KEPT one, by token-set overlap.

    Jaccard rather than equality, because OCR noise defeats equality on every
    frame. The LONGEST variant of a run wins, since OCR drops characters.
    Lower thresholds start eating distinct events.
    """
    out: list[list] = []
    for t, text in lines:
        if not text or not text.strip():
            continue
        tokens = _ocr_tokens(text)
        if not tokens:
            continue
        if out:
            prev = out[-1]
            union = len(tokens | prev[2])
            if union and len(tokens & prev[2]) / union >= threshold:
                if len(text) > len(prev[1]):
                    prev[1] = text
                prev[2] = prev[2] | tokens
                continue
        out.append([t, text, tokens])
    return [(row[0], row[1]) for row in out]


def render_seen(spans: Sequence[tuple[float, float, str]]) -> str:
    """Who is VISIBLE in this stretch, longest on screen first."""
    total: dict[str, float] = {}
    for start, end, who in spans:
        if who:
            total[who] = total.get(who, 0.0) + max(0.0, float(end) - float(start))
    if not total:
        return ""
    order = sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{who} ({secs:.0f}s)" for who, secs in order)


def render_ocr(lines: Sequence[tuple[float, str]],
               threshold: float = 0.35) -> str:
    """Timestamped on-screen text, near-duplicates collapsed."""
    return "\n".join(f"[{_clock(t)}] (t={t:.0f}) {text}"
                      for t, text in collapse_ocr(lines, threshold))


class HttpAnalyzer:
    """The directive loop and chunking; subclasses only speak their wire
    protocol. Errors name the endpoint: a missing model server must not read
    as an empty analysis."""

    DEFAULT_BASE_URL = ""

    def __init__(self, config: AnalysisConfig | None = None):
        self.config = config or AnalysisConfig()
        if not self.config.model:
            raise ValueError(
                "analysis has no model configured. Set analysis.model and "
                "point analysis.base_url at your model server "
                "(ollama, llama-server, vllm, or a provider endpoint).")
        self.base_url = (self.config.base_url
                         or self.DEFAULT_BASE_URL).rstrip("/")

    def directives(self) -> tuple[Directive, ...]:
        override = {d.name: d for d in self.config.directives}
        merged = [override.pop(d.name, d) for d in BUILT_IN]
        return tuple(merged + list(override.values()))

    def analyze(self, transcription: Transcription,
                diarization: Diarization | None = None,
                ocr: Sequence[tuple[float, str]] | None = None,
                context: Mapping | None = None) -> Analysis:
        c = self.config
        context = dict(context or {})
        speakers = context.pop("speakers", None)
        transcript = render_transcript(transcription, diarization, speakers)
        ocr_text = render_ocr(ocr) if ocr else ""

        t0 = time.time()
        results = []
        for directive in self.directives():
            if directive.name == "speaker_names" and (
                    diarization is None or not diarization.turns):
                continue
            parts = []
            if "transcript" in directive.inputs:
                parts.append(("TRANSCRIPT", transcript))
            if "ocr" in directive.inputs and ocr_text:
                parts.append(("ON-SCREEN TEXT", ocr_text))
            if "context" in directive.inputs and context:
                parts.append(("KNOWN CONTEXT",
                              json.dumps(context, ensure_ascii=False)))
            d0 = time.time()
            data = self._run_directive(directive, parts)
            results.append(DirectiveResult(name=directive.name, data=data,
                                           model=c.model,
                                           elapsed_s=time.time() - d0))
        return Analysis(results=tuple(results), model=c.model,
                        context_used=bool(speakers or context),
                        elapsed_s=time.time() - t0)

    def read_spans(self, transcription: Transcription,
                   spans: Sequence[Mapping],
                   diarization: Diarization | None = None,
                   ocr: Sequence[tuple[float, str]] | None = None,
                   context: Mapping | None = None,
                   seen: Sequence[tuple[float, float, str]] | None = None
                   ) -> Readings:
        """One reading per span, from material sliced to that span.

        A span whose slice holds no words is SKIPPED, not read: a model asked
        about silence invents. Slicing happens first; the calls then run
        concurrently.
        """
        c = self.config
        context = dict(context or {})
        speakers = context.pop("speakers", None)
        words = transcription.words
        turns = tuple(diarization.turns) if diarization else ()
        ocr = tuple(ocr or ())
        seen = tuple(seen or ())

        t0 = time.time()
        jobs: list[tuple] = []
        for i, span in enumerate(spans):
            start = float(span.get("start", 0.0))
            end = float(span.get("end", 0.0))
            idx = int(span.get("idx", i))
            in_span = tuple(w for w in words
                            if start <= (w.start + w.end) / 2 < end)
            if not in_span:
                continue
            span_turns = tuple(tn for tn in turns
                               if tn.end > start and tn.start < end)
            span_ocr = tuple((t, txt) for t, txt in ocr if start <= t < end)
            span_seen = tuple((s, e, who) for s, e, who in seen
                              if e > start and s < end)
            body = render_transcript(
                Transcription(words=in_span, model=transcription.model,
                              elapsed_s=0.0),
                (Diarization(turns=span_turns, pipeline="", embedder="",
                             elapsed_s=0.0) if span_turns else None),
                speakers)
            ocr_text = render_ocr(span_ocr) if span_ocr else ""
            seen_text = render_seen(span_seen) if span_seen else ""

            # "TRANSCRIPT" only when there IS speech: a book has text and no
            # transcript, and saying otherwise is a false premise to the model.
            parts = [("TRANSCRIPT" if span_turns else "TEXT", body)]
            if seen_text:
                parts.append(("PEOPLE ON SCREEN", seen_text))
            if ocr_text:
                parts.append(("TEXT ON SCREEN", ocr_text))
            here = dict(context)
            here["span"] = f"{start:.0f}-{end:.0f}s"
            if span.get("title"):
                here["span_title"] = span["title"]
            parts.append(("KNOWN CONTEXT",
                          json.dumps(here, ensure_ascii=False)))

            # the host's `observation.modality` words
            used = ["segments"]
            if span_turns:
                used.append("voice")
                if speakers:
                    used.append("speakers")
            if ocr_text:
                used.append("text")
            if seen_text:
                used.append("face")
            jobs.append((idx, start, end, parts, tuple(used), span.get("ref")))

        def read_one(job):
            idx, start, end, parts, used, ref = job
            try:
                data = self._run_directive(READING, parts)
            except Exception as exc:      # noqa: BLE001
                # one span's failure must not discard the spans already read
                return None, (idx, f"{type(exc).__name__}: {exc}"[:200])
            text = (data or {}).get("reading") or ""
            if not text.strip():
                return None, (idx, "empty reading")
            return SpanReading(idx=idx, start=start, end=end, text=text,
                               model=c.model, used=used, ref=ref), None

        workers = max(1, min(int(c.concurrency or 1), len(jobs) or 1))
        if workers == 1:
            results = [read_one(j) for j in jobs]
        else:
            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="read-span") as pool:
                # `map` keeps input order, whatever order the endpoint answers in
                results = list(pool.map(read_one, jobs))

        items = [item for item, _ in results if item is not None]
        failed = [why for _, why in results if why is not None]
        return Readings(items=tuple(items), model=c.model,
                        elapsed_s=time.time() - t0, failed=tuple(failed))

    def section_activities(self, items: Sequence[Mapping],
                           labels: Sequence[Mapping],
                           instruction: str | None = None) -> SectionActivities:
        """Labels for each item, from the caller's own label set.

        An item is {idx, text, ref?}; a label is {name, definition}. One call
        per item, concurrently. A label not asked for is dropped, a repeat
        counts once. The evidence is NOT checked here: the caller keeps the
        text and checks it.
        """
        c = self.config
        names = [str(lab["name"]) for lab in labels]
        known = set(names)
        system = activity_system(labels, instruction)
        schema = activity_schema(names)
        t0 = time.time()
        # the first account answer (402, 429): nothing after it is sent
        stopped: list[str] = []

        def label_one(item):
            idx = int(item.get("idx", 0))
            text = str(item.get("text") or "")
            if not text.strip():
                return None, (idx, "nothing to label")
            if stopped:
                return None, (idx, f"not sent: {stopped[0]}"[:200])
            try:
                data = self._ask_json(system, f"Summary:\n{text}", schema)
            except Exception as exc:      # noqa: BLE001 (one item, not the pass)
                why = f"{type(exc).__name__}: {exc}"[:200]
                if ACCOUNT_STOP.search(why):
                    stopped.append(why)
                return None, (idx, why)
            got, seen = [], set()
            for t in (data or {}).get("activities") or ():
                name = str((t or {}).get("activity") or "")
                if name not in known or name in seen:
                    continue
                seen.add(name)
                got.append(ItemActivity(activity=name,
                                        evidence=str(t.get("evidence") or "")))
                if len(got) >= MAX_ACTIVITIES:
                    break
            return ItemActivities(idx=idx, activities=tuple(got),
                                  ref=item.get("ref")), None

        work = list(items)
        workers = max(1, min(int(c.concurrency or 1), len(work) or 1))
        if workers == 1:
            results = [label_one(i) for i in work]
        else:
            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="activity-item") as pool:
                results = list(pool.map(label_one, work))
        return SectionActivities(items=tuple(i for i, _ in results if i is not None),
                    model=c.model, elapsed_s=time.time() - t0,
                    failed=tuple(w for _, w in results if w is not None))

    def moment_traits(self, items: Sequence[Mapping], traits: Sequence[Mapping],
                      instruction: str | None = None, medium: str | None = None) -> MomentTraits:
        """The caller's traits judged over each stretch.

        A stretch is {idx, text, frames, ref?}: transcript lines as
        `[t=N] Speaker: words`, and PATHS of frames the caller placed beside
        the engine. A trait is {slug, name, definition}. Same account rule as
        `section_activities`. Heat must be an integer from 1 to 5. The quote
        is NOT checked here: the caller keeps the transcript and checks it."""
        c = self.config
        slugs = [str(t["slug"]) for t in traits]
        known = set(slugs)
        system = moment_trait_system(traits, instruction, medium)
        schema = moment_trait_schema(slugs)
        t0 = time.time()
        stopped: list[str] = []
        sent = [0]

        def judge(item):
            idx = int(item.get("idx", 0))
            text = str(item.get("text") or "")
            if not text.strip():
                return None, (idx, "nothing to judge")
            if stopped:
                return None, (idx, f"not sent: {stopped[0]}"[:200])
            images = []
            for path in item.get("frames") or ():
                try:
                    images.append(Path(path).read_bytes())
                except OSError:
                    continue
            try:
                data = self._ask_json(system, text, schema, images)
            except Exception as exc:      # noqa: BLE001 (one stretch, not the pass)
                why = f"{type(exc).__name__}: {exc}"[:200]
                if ACCOUNT_STOP.search(why):
                    stopped.append(why)
                return None, (idx, why)
            sent[0] += len(images)
            got, seen = [], set()
            for t in (data or {}).get("traits") or ():
                slug, heat = str((t or {}).get("trait") or ""), (t or {}).get("heat")
                if slug not in known or slug in seen or not isinstance(heat, int) \
                        or not 1 <= heat <= 5:
                    continue
                seen.add(slug)
                got.append(TraitHit(trait=slug, heat=heat,
                                    why=str(t.get("why") or ""),
                                    quote=str(t.get("quote") or "")))
                if len(got) >= MAX_TRAITS:
                    break
            return StretchTraits(idx=idx, traits=tuple(got), ref=item.get("ref")), None

        work = list(items)
        workers = max(1, min(int(c.concurrency or 1), len(work) or 1))
        if workers == 1:
            results = [judge(i) for i in work]
        else:
            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="trait-stretch") as pool:
                results = list(pool.map(judge, work))
        return MomentTraits(items=tuple(i for i, _ in results if i is not None),
                            model=c.model, elapsed_s=time.time() - t0,
                            failed=tuple(w for _, w in results if w is not None),
                            frames=sent[0])

    def content_summary(self, items: Sequence[Mapping], instruction: str,
                      context: Mapping | None = None, min_points=3,
                      max_points=6) -> ContentSummary:
        """A line and some points for one content, from the readings of its
        stretches, in ONE call (not chunked: merged part answers hallucinate).

        An item is {idx, ref?, start, end, chapter?, speakers?, text}. A failed
        call is reported in `failed` rather than raised.
        """
        c = self.config
        t0 = time.time()
        work = [dict(i) for i in items if str(i.get("text") or "").strip()]
        if not work:
            return ContentSummary(line="", points=(), model=c.model,
                                elapsed_s=0.0, failed=("nothing to summary",))
        system, user, schema = summary_request(work, instruction, context,
                                             min_points, max_points)
        try:
            data = self._ask_json(system, user, schema)
        except Exception as exc:      # noqa: BLE001 (reported, not raised)
            return ContentSummary(line="", points=(), model=c.model,
                                elapsed_s=time.time() - t0,
                                failed=(f"{type(exc).__name__}: {exc}"[:200],))
        line, points = parse_summary(data, work, max_points)
        return ContentSummary(line=line, points=points, model=c.model,
                            elapsed_s=time.time() - t0,
                            failed=() if line else ("the answer has no line",))

    def _budget_chars(self) -> int:
        c = self.config
        # the window holds prompt + answer, plus ~600 tokens of framing
        usable = c.context_window - c.max_output_tokens - 600
        return max(4000, int(usable * c.chars_per_token))

    def _run_directive(self, directive: Directive, parts):
        budget = self._budget_chars()
        total = sum(len(text) for _, text in parts)
        if total <= budget:
            return self._ask(directive.instruction, parts, directive.schema)

        # Chunk the first part (the transcript) on line boundaries; the others
        # ride along with every chunk. The merge is itself a schema-constrained
        # call, because plain concatenation hallucinates on merge.
        (big_name, big_text), rest = parts[0], parts[1:]
        overhead = sum(len(t) for _, t in rest)
        chunk_size = max(4000, budget - overhead)
        chunks = _split_lines(big_text, chunk_size)
        answers = []
        for i, chunk in enumerate(chunks, 1):
            note = (f"{directive.instruction}\n\nThis is part {i} of "
                    f"{len(chunks)} of the material; answer for this part.")
            answers.append(self._ask(
                note, [(big_name, chunk)] + list(rest), directive.schema))
        merge = (f"{directive.instruction}\n\nBelow are answers produced for "
                 f"{len(chunks)} consecutive parts of one content. Merge them "
                 f"into ONE answer for the whole work: deduplicate, keep the "
                 f"strongest evidence, drop nothing that is well-supported.")
        merged_input = json.dumps(answers, ensure_ascii=False)
        return self._ask(merge, [("PART ANSWERS", merged_input)],
                         directive.schema)

    def _ask(self, instruction: str, parts, schema):
        body = "\n\n".join(f"--- {name} ---\n{text}" for name, text in parts)
        return self._ask_json(_SYSTEM, f"{instruction}\n\n{body}", schema)

    def _ask_json(self, system: str, user: str, schema, images: Sequence[bytes] = ()):
        # a text-only call keeps the three-argument shape every backend and
        # test double expects
        def complete(text):
            return (self._complete(system, text, schema, images) if images
                    else self._complete(system, text, schema))
        raw = complete(user)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raw = complete(user + "\n\nYour previous reply was not valid "
                           "JSON. Reply with ONLY the JSON.")
            return json.loads(raw)

    def _complete(self, system: str, user: str, schema,
                  images: Sequence[bytes] = ()) -> str:
        """`images` are JPEG bytes sent after the user text."""
        raise NotImplementedError

    # A 400 is not retried: a rejected schema is rejected identically forever.
    RETRY_STATUS = (429, 500, 502, 503, 504)

    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        attempts = max(1, self.config.max_retries)
        for attempt in range(1, attempts + 1):
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", **headers},
                method="POST")
            try:
                # The URL is `analysis.base_url` plus a literal provider path;
                # analysed content travels in the BODY.
                # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
                with urllib.request.urlopen(
                        req, timeout=self.config.timeout_s) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                detail = e.read()[:500].decode(errors="replace")
                if e.code in self.RETRY_STATUS and attempt < attempts:
                    time.sleep(self._backoff(e, attempt))
                    continue
                raise RuntimeError(
                    f"analyzer endpoint {url} answered {e.code}: "
                    f"{detail}") from e
            except urllib.error.URLError as e:
                raise RuntimeError(
                    f"no analyzer endpoint at {url} -- is the model server "
                    f"running? ({e.reason})") from e
            except (http.client.HTTPException, ConnectionError,
                    TimeoutError, socket.timeout) as e:
                # A dropped connection (`RemoteDisconnected`) is neither an
                # HTTP status nor a dead endpoint, and is the most transient
                # failure there is: hosted endpoints close slow requests.
                if attempt < attempts:
                    time.sleep(self._backoff(None, attempt))
                    continue
                raise RuntimeError(
                    f"analyzer endpoint {url} dropped the connection "
                    f"{attempts} times ({type(e).__name__}: {e})") from e

    @staticmethod
    def _backoff(error, attempt: int) -> float:
        """The server's own Retry-After when it sends one; otherwise doubling.
        `error` may be None (a dropped connection)."""
        after = (getattr(error, "headers", None) or {}).get("Retry-After")
        if after:
            try:
                return min(120.0, float(after))
            except ValueError:
                pass
        return min(60.0, 2.0 ** attempt)


class OllamaAnalyzer(HttpAnalyzer):
    """Ollama's native API, not its OpenAI shim: only the native `options`
    accept num_ctx, and without it Ollama silently truncates the prompt to
    its default window."""

    DEFAULT_BASE_URL = "http://127.0.0.1:11434"

    def _complete(self, system: str, user: str, schema,
                  images: Sequence[bytes] = ()) -> str:
        c = self.config
        message = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(b).decode() for b in images]
        out = self._post(
            f"{self.base_url}/api/chat",
            {"model": c.model,
             "messages": [{"role": "system", "content": system}, message],
             "stream": False,
             "format": schema,
             "options": {"temperature": c.temperature, "seed": c.seed,
                         "num_ctx": c.context_window,
                         "num_predict": c.max_output_tokens}},
            self._auth())
        return out["message"]["content"]

    def _auth(self) -> dict:
        key = os.environ.get(self.config.api_key_env, "") \
            if self.config.api_key_env else ""
        return {"Authorization": f"Bearer {key}"} if key else {}


class OpenAICompatAnalyzer(HttpAnalyzer):
    """OpenAI-compatible chat completions. base_url carries any prefix the
    server wants (e.g. http://host:8000/v1)."""

    DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"

    def _complete(self, system: str, user: str, schema,
                  images: Sequence[bytes] = ()) -> str:
        c = self.config
        headers = {}
        if c.api_key_env:
            key = os.environ.get(c.api_key_env, "")
            if key:
                headers["Authorization"] = f"Bearer {key}"
        content = user if not images else [{"type": "text", "text": user}] + [
            {"type": "image_url",
             "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
            for b in images]
        out = self._post(
            f"{self.base_url}/chat/completions",
            {"model": c.model,
             "messages": [{"role": "system", "content": system},
                          {"role": "user", "content": content}],
             "temperature": c.temperature,
             "seed": c.seed,
             "max_tokens": c.max_output_tokens,
             "response_format": {
                 "type": "json_schema",
                 "json_schema": {"name": "directive", "schema": schema}}},
            headers)
        return out["choices"][0]["message"]["content"]


# Gemini's `responseSchema` is the OpenAPI-derived `Schema` proto, NOT JSON
# Schema: an unknown keyword is SILENTLY IGNORED, so the translation keeps
# exactly the proto's documented fields. This subset differs from the newer
# responseFormat path's (no `$ref`, `minimum`, `additionalProperties` here).
_GEMINI_SCHEMA_KEYS = frozenset({
    "type", "format", "title", "description", "nullable", "enum", "items",
    "properties", "required", "propertyOrdering", "minItems", "maxItems",
    "minProperties", "maxProperties", "minLength", "maxLength", "pattern",
    "example", "anyOf", "default",
})


def gemini_schema(schema):
    """A JSON Schema reduced to what `responseSchema` actually enforces."""
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        # this dialect treats oneOf as anyOf anyway
        if key == "oneOf":
            key = "anyOf"
        if key not in _GEMINI_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {k: gemini_schema(v) for k, v in value.items()}
        elif key == "anyOf" and isinstance(value, list):
            out[key] = [gemini_schema(v) for v in value]
        elif key == "items":
            out[key] = gemini_schema(value)
        else:
            out[key] = value
    return out


_HARM_CATEGORIES = ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "HARM_CATEGORY_DANGEROUS_CONTENT")

# A retry or a different chunking produces the same verdict for these.
_TERMINAL_FINISH = {"SAFETY", "RECITATION", "SPII", "BLOCKLIST",
                    "PROHIBITED_CONTENT", "LANGUAGE"}


def gemini_text(payload: dict) -> str:
    """The generated text, or an error that says what actually happened.

    Every interesting failure arrives as an HTTP 200 with something absent:
    a refused prompt has no candidates, and a model that spent its output
    budget thinking returns a candidate with no parts.
    """
    blocked = (payload.get("promptFeedback") or {}).get("blockReason")
    if blocked:
        raise RuntimeError(
            f"gemini refused the prompt ({blocked}) -- real transcripts carry "
            f"profanity, medical detail and personal information that trip the "
            f"default filters; analysis.safety_threshold is the lever")
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"gemini returned no candidates: "
                           f"{json.dumps(payload)[:300]}")
    first = candidates[0]
    parts = (first.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    reason = first.get("finishReason", "unknown")
    # Truncated is truncated, even when text came back: a reply cut off at
    # the output cap is half-written JSON. Raising here, before `_ask_json`'s
    # "not valid JSON" retry, saves a paid call that would truncate identically.
    if reason == "MAX_TOKENS":
        thoughts = (payload.get("usageMetadata") or {}).get("thoughtsTokenCount")
        got = len(text)
        hint = (" -- thinking tokens come out of the SAME budget as the "
                "answer, so the fix is a lower analysis.thinking level, "
                "not only a higher max_output_tokens")
        if thoughts:
            hint += f" (this call spent {thoughts} tokens thinking)"
        if got:
            hint += (f"; {got} characters came back and were discarded -- a "
                     f"reply cut off mid-schema cannot be parsed")
        raise RuntimeError(f"gemini ran out of output budget (finishReason "
                           f"MAX_TOKENS){hint}")
    if not text.strip():
        if reason in _TERMINAL_FINISH:
            hint = (" -- this will not pass on a retry: loosen "
                    "analysis.safety_threshold, or leave this content "
                    "unanalyzed")
        else:
            hint = ""
        raise RuntimeError(f"gemini returned no text (finishReason "
                           f"{reason}){hint}")
    return text


class GeminiAnalyzer(HttpAnalyzer):
    """Google's native generateContent.

    Native rather than the OpenAI-compatibility path for diagnostics: that
    layer collapses `blockReason` and `finishReason` into OpenAI's three, so
    "retry differently" and "this will never pass" look the same. Native also
    carries safetySettings.

    Sends the deprecated `responseSchema`/`responseMimeType` pair: the newer
    `responseFormat` path's mimeType is ambiguously documented and untested.
    """

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def _key(self) -> str:
        name = self.config.api_key_env or "GEMINI_API_KEY"
        key = os.environ.get(name, "")
        if not key:
            raise RuntimeError(
                f"no Gemini API key: ${name} is unset. analysis.api_key_env "
                f"names the variable; the key itself never belongs in a "
                f"config file.")
        return key

    def _thinking(self) -> dict | None:
        """thinkingLevel for Gemini 3+, thinkingBudget for 2.5, never both.
        The wrong one is a 400, so a mismatch raises here, once."""
        want = self.config.thinking
        if want is None or want == "":
            return None
        model = self.config.model
        if isinstance(want, str):
            if model.startswith("gemini-2"):
                raise ValueError(
                    f"analysis.thinking='{want}' is a thinkingLevel, which "
                    f"{model} rejects. Gemini 2.x takes an integer "
                    f"thinkingBudget instead (0 disables thinking on "
                    f"flash/flash-lite; 2.5-pro cannot disable it).")
            return {"thinkingLevel": want}
        if model.startswith("gemini-3"):
            raise ValueError(
                f"analysis.thinking={want} is a thinkingBudget, which is the "
                f"Gemini 2.x form. On {model} use a level: minimal, low, "
                f"medium or high (and note minimal does not guarantee "
                f"thinking is off, nor does every 3.x model accept it).")
        return {"thinkingBudget": int(want)}

    def request_body(self, system: str, user: str, schema,
                     images: Sequence[bytes] = ()) -> dict:
        """The generateContent body for one call. Pure, so a tool counting
        tokens builds the same body rather than a copy."""
        c = self.config
        generation = {"maxOutputTokens": c.max_output_tokens,
                      "responseMimeType": "application/json"}
        # Gemini 3+ ignores temperature and later models refuse it with a 400.
        if c.model.startswith("gemini-2"):
            generation["temperature"] = c.temperature
        if schema:
            generation["responseSchema"] = gemini_schema(schema)
        if c.seed:
            generation["seed"] = c.seed
        if images and c.media_resolution:
            generation["mediaResolution"] = f"MEDIA_RESOLUTION_{c.media_resolution.upper()}"
        thinking = self._thinking()
        if thinking:
            generation["thinkingConfig"] = thinking
        parts = [{"text": user}] + [
            {"inline_data": {"mime_type": "image/jpeg",
                             "data": base64.b64encode(b).decode()}} for b in images]
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": generation}
        if c.safety_threshold:
            body["safetySettings"] = [
                {"category": category, "threshold": c.safety_threshold}
                for category in _HARM_CATEGORIES]
        return body

    def _complete(self, system: str, user: str, schema,
                  images: Sequence[bytes] = ()) -> str:
        c = self.config
        body = self.request_body(system, user, schema, images)
        out = self._post(
            f"{self.base_url}/models/{c.model}:generateContent", body,
            # the header, not ?key=: a query string lands in logs and tracebacks
            {"x-goog-api-key": self._key()})
        return gemini_text(out)


def _split_lines(text: str, size: int) -> list[str]:
    chunks, current, length = [], [], 0
    for line in text.split("\n"):
        if current and length + len(line) > size:
            chunks.append("\n".join(current))
            current, length = [], 0
        current.append(line)
        length += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks
