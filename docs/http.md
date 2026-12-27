# The HTTP API

Start it with `python -m promythium_engine.server`. JSON in, JSON out, on
`127.0.0.1:8600` unless `HOST` and `PORT` say otherwise. The running server
describes itself at `/docs` and `/openapi.json`, both open.

When `ENGINE_TOKEN` is set, every route except `/healthz` and those two needs it
in the `X-Engine-Token` header and answers 401 without it. When it is not set,
nothing is checked.

## Jobs

Extraction takes minutes, so it is submitted, watched and collected.

| | |
|---|---|
| `POST /api/extract` | submit; 202 with `{"job_id", "status"}` |
| `GET /api/jobs` | the jobs it remembers |
| `GET /api/jobs/{id}` | one job: `status`, `progress` per capability, `timings`, `errors`, `result_path` |
| `GET /api/jobs/{id}/result` | `{"job_id", "scratch", "result"}`; 409 while there is none, 404 when it is unknown or gone |
| `DELETE /api/jobs/{id}` | cancel a job still queued; 409 once it has started |

`status` is `queued`, `running`, `done`, `failed` or `cancelled`. A job where
some capabilities failed is still collected: read `errors`.

The body of `POST /api/extract`:

| field | |
|---|---|
| `path` | the file, as the engine sees it. Required; 422 when it does not exist |
| `capabilities` | a list, in order of priority. Left out: everything that applies to the file |
| `priority` | higher first among queued jobs; 0 by default |
| `context` | what you know and the engine cannot, given to `analysis`: `{"title": "...", "speakers": {"SPEAKER_00": "Ada"}}` |
| `config` | settings for this job alone, `{section: {key: value}}` as in [configuration](configuration.md); 422 for one that does not exist. The job builds its own models |
| `callback_url` | `http` or `https`: the job's summary is posted there when it ends, tried twice. Not the result, only where it is |

A job's files (`result.json`, the frames, crops and pages) are in its scratch
directory, `<ENGINE_WORKSPACE>/<job id>`. A client that shares that volume reads
them there; the HTTP result carries paths, never pictures. They stay until you
delete them, unless `ENGINE_RESULT_TTL_S` or `ENGINE_EVICT_ON_COLLECT` is set.

The queue lives in memory. A restarted server has forgotten its jobs, queued
ones included, though the result of a finished one can still be fetched by id.

## Direct calls

These answer in the response. They take data, not a file.

| | body | answers |
|---|---|---|
| `POST /api/embed_texts` | `texts`; `kind`: `passage` or `query`; `encoder`: `text` settings naming another encoder | `model`, `dim`, `vectors` |
| `POST /api/encode_query` | `space`: `text` or `visual`; `text`, or for `visual` an `image` in base64, with `max_pixels` | `model`, `vector` |
| `POST /api/analyze` | `transcription`; optionally `diarization`, `ocr_lines` (`[[seconds, text]]`), `context` | an answer per configured directive |
| `POST /api/read_spans` | the same, with `spans` (`{idx, start, end, title?}`) and optionally `seen` (`[[start, end, name]]`) | a reading per span |
| `POST /api/section_activities` | `items` (`{idx, text, ref?}`), `labels` (`{name, definition}`), `instruction?` | the labels of each item, each with a quote |
| `POST /api/moment_traits` | `items` (`{idx, text, frames, ref?}`), `traits` (`{slug, name, definition}`), `medium?`: `video` (default), `audio` or `document`, `instruction?` | the traits of each item: `heat` 1 to 5, `why`, `quote` |
| `POST /api/content_summary` | `items` (`{idx, start, end, text, chapter?, speakers?, ref?}`), `instruction`, `context?`, `min_points`, `max_points` | a line, and points that each name their item and quote it |

- `transcription` and `diarization` have the shape the engine itself returns.
- `idx` and `ref` are yours and come back untouched.
- `frames` are paths to JPEG files the engine can read; any other path is
  dropped.
- A quote is asked for word for word. The engine cannot enforce that: check it
  against your text before you trust it.
- Items the model would not answer are listed in `failed`, with the reason, and
  the rest are kept.

## Errors

| | |
|---|---|
| 401 | the token is missing or wrong |
| 404 | no such job, or its result is gone |
| 409 | the job has no result yet or cannot be cancelled; or a language-model call on an engine with no `analysis.model` |
| 422 | the request cannot be right: an unknown capability, setting or file |
| 424 | `/api/analyze` only: the language model refused or failed; its own words are in the answer. Do not retry it blindly, since an account out of credit answers the same each time |
