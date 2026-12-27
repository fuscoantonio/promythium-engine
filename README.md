<p align="center">
  <img src="docs/assets/logo.svg" alt="promythium-engine logo" width="120">
</p>

<h1 align="center">promythium-engine</h1>

Media in, plain data out. The engine takes a video, a sound file, a document or
a picture and returns what is in it: a word-timed transcript, who spoke when,
frames, faces, text on screen, vectors to search by, a document's text with the
place of every passage, and, if you connect a language model, readings and
judgements over all of it.

It keeps nothing and knows nothing about you. It has no database, no users, no
library and no idea who a voice or a face belongs to: you give it a file and it
hands back data. It runs as a Python library or as a small HTTP server.

It is the engine of [promythium](https://github.com/fuscoantonio/promythium),
which adds the library, the scheduling, the names and the search. Nothing here
depends on it.

## What it can do

| capability | takes | gives |
|---|---|---|
| `transcription` | sound | every word with its start, end and probability (Whisper large-v3) |
| `diarization` | sound | speaker turns with labels local to the file (`SPEAKER_00`), and a voice vector per turn (pyannote, ECAPA) |
| `keyframes` | video | a frame every few seconds, as JPEG files |
| `faces` | video | face tracks with their boxes, and a few aligned crops of each |
| `face_vectors` | `faces` | a vector per track, and which tracks look like the same person within the file |
| `frame_vectors` | `keyframes` | a vector per frame, for search by description or by picture (SigLIP2) |
| `ocr` | `keyframes` | the words read on each frame (docTR) |
| `pages` | PDF or picture | each page as a JPEG, with its size |
| `document_text` | PDF, picture, `.txt`, `.md` | the text, its passages with character offsets, and a box per line on the page; a scanned page is read by OCR |
| `analysis` | `transcription` | answers to questions you define, each held to a JSON schema (needs a language model) |

What a capability needs is added for you: asking for `ocr` samples the
keyframes first. A file with no picture drops the capabilities that need one.

These work on data you already have, not on a file, and are called directly:

| call | gives |
|---|---|
| `embed_texts` | a vector per text, with the text encoder you name |
| `encode_query` | a vector for a search, in the text space or the picture space |
| `read_spans` | a written reading of each span of a transcript |
| `section_activities` | which of your labels apply to each text, with a quote |
| `moment_traits` | which of your traits a stretch or a page carries, how strongly, why, and a quote |
| `content_summary` | a line and a few points, each resting on one of the texts given |

The last four, and `analysis`, call the language model you configure: Ollama,
any OpenAI-compatible server, or Gemini. A hosted one costs money per call and
receives your text and frames.

## Install

- Python 3.13 or newer.
- `ffmpeg` and `ffprobe` on `PATH`.
- For speed, an NVIDIA GPU. The pinned PyTorch is the CUDA 12.8 build, which
  the newest cards need. The `transcription` layer alone needs no PyTorch.

```bash
git clone https://github.com/fuscoantonio/promythium-engine
cd promythium-engine
python3.13 -m venv venv
./venv/bin/python -m pip install -r requirements/torch-gpu.txt \
  --index-url https://download.pytorch.org/whl/cu128
./venv/bin/python -m pip install -r requirements/engine.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

PyTorch goes first, from its own index: left to itself, pip picks a build that
installs cleanly and then finds no kernel for the card. To install only some
capabilities, see [requirements](requirements/README.md).

Every capability has a default model, and [a setting](docs/configuration.md#settings)
to use another. Models are downloaded the first time a capability runs.
**The default ones for diarization are gated**: accept the terms of
[speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) on your
account, then set `HF_TOKEN`. Each model has its own license, not this
repository's: read [the list](docs/configuration.md#the-models-and-their-terms)
before using the results commercially.

## Use it as a library

```python
from promythium_engine import Engine, EngineConfig

engine = Engine(EngineConfig.from_mapping({
    "transcription": {"model": "large-v3", "language": "en"},
}))
result = engine.extract("talk.mp4", ("transcription", "keyframes", "ocr"),
                        scratch="scratch/talk")

for word in result.transcription.words[:5]:
    print(word.start, word.token)
print(result.errors)          # {capability: reason}, for any that failed
```

- `capabilities` is both the choice and the priority. Left out, the file
  decides: everything that applies to media, or to a document.
- `scratch` is a directory for the files a capability writes (`keyframes`,
  `faces` and `pages` need one). You own it and you clean it up.
- One capability failing does not lose the others: its field stays `None` and
  the reason is in `errors`.
- `progress(name, state)` and `on_result(name, value)` report as it goes.

Importing the package loads numpy and nothing else. A model loads when the
capability that needs it first runs, and stays in memory for the next file.

Every result type is a frozen dataclass in
[`promythium_engine/types.py`](promythium_engine/types.py), and carries the name
of the model that made it. `as_jsonable` and `from_jsonable` turn one into JSON
and back.

**Your own model for a capability**: pass any object with the right method in
`overrides`. The methods are in
[`promythium_engine/protocols.py`](promythium_engine/protocols.py).

```python
engine = Engine(overrides={"transcriber": MyTranscriber()})
```

## Use it as a server

```bash
ENGINE_TOKEN=$(openssl rand -hex 24) ./venv/bin/python -m promythium_engine.server
```

It listens on `127.0.0.1:8600`. Submit a file, wait, collect:

```bash
curl -X POST http://127.0.0.1:8600/api/extract \
  -H "X-Engine-Token: $ENGINE_TOKEN" -H "content-type: application/json" \
  -d '{"path": "/media/talk.mp4", "capabilities": ["transcription"]}'
curl -H "X-Engine-Token: $ENGINE_TOKEN" http://127.0.0.1:8600/api/jobs/JOB_ID
curl -H "X-Engine-Token: $ENGINE_TOKEN" http://127.0.0.1:8600/api/jobs/JOB_ID/result
```

or from Python, with the client in the package, which needs only numpy:

```python
from promythium_engine import EngineClient

client = EngineClient("http://127.0.0.1:8600", token="...")
result = client.extract("/media/talk.mp4", ("transcription",))
```

**Read this before you expose it.**

- The media is named by *path*: the engine opens a file it can already reach,
  and never receives an upload. Whoever may submit a job may therefore have it
  read any file its user can.
- Without `ENGINE_TOKEN` it is **open**: every route answers anyone who can
  reach the port. Set one whenever it listens beyond `127.0.0.1`.
- It has no TLS and no limits of its own. Keep it on a private network.

All routes: [the HTTP API](docs/http.md). All settings and variables:
[configuration](docs/configuration.md).

## In a container

No image is published: with the CUDA libraries it is several gigabytes, so
build it where it will run.

```bash
docker build -t promythium-engine \
  --build-arg ENGINE_REVISION=$(git rev-parse --short HEAD) .

docker run --gpus all -p 127.0.0.1:8600:8600 \
  -e HOST=0.0.0.0 -e ENGINE_TOKEN -e HF_TOKEN \
  -v /srv/media:/media:ro \
  -v engine-models:/app/data -v engine-scratch:/app/scratch \
  promythium-engine
```

- `HOST=0.0.0.0` is needed for the published port to reach it: inside the image
  it also listens on `127.0.0.1` unless told otherwise.
- It runs as user 10001, which must be able to write both volumes.
- `/app/data` holds the downloaded models and `/app/scratch` the results.
- `--gpus all` makes the cards visible, not exclusive: two engines on one card
  can run it out of memory.

## Layout

| path | |
|---|---|
| `promythium_engine/core.py` | `Engine`: plans the capabilities and spreads them over the devices |
| `promythium_engine/config.py` | every setting, typed |
| `promythium_engine/types.py` | every result |
| `promythium_engine/protocols.py` | what a capability must look like |
| `promythium_engine/capabilities/` | one module per kind of model |
| `promythium_engine/client.py` | the HTTP client |
| `promythium_engine/server/` | the HTTP server and its job queue |
| `requirements/` | dependencies, in layers |
| `tests/` | the suites: the models are faked, no GPU is needed |

## Tests

```bash
make test
make lint
make security     # static analysis, dependency audit, secret scan, as in CI
```

The suites need only `requirements/core.txt`, `web.txt` and `imaging.txt`.

See [CONTRIBUTING](CONTRIBUTING.md) to change something and
[SECURITY](SECURITY.md) to report a vulnerability.

## License

[Apache 2.0](LICENSE), for the code. The models it downloads have licenses of
their own, and the default face model is for non-commercial research:
[the models and their terms](docs/configuration.md#the-models-and-their-terms).
