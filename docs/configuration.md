# Configuration

Every setting is a field of `EngineConfig`, in
[`promythium_engine/config.py`](../promythium_engine/config.py), with a default.
A setting or section that does not exist is refused, wherever it comes from, so
a typo never runs under the wrong value.

| you use it as | you set it with |
|---|---|
| a library | `Engine(EngineConfig.from_mapping({section: {key: value}}))` |
| a server | a YAML file of the same sections named by `ENGINE_CONFIG_FILE`, then `ENGINE_<SECTION>_<KEY>` variables over it |
| a client of a server | `config` on one job: that job alone runs with it |

`ENGINE_OCR_EVERY_N=1` is `ocr.every_n: 1`. In a variable, `true`, `false`,
`null` and numbers are read as such. A list of analysis directives needs the
file.

## The server

| variable | default | |
|---|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8600` | where it listens |
| `ENGINE_TOKEN` | none | the token callers send in `X-Engine-Token`. **Unset, the server is open** |
| `ENGINE_CONFIG_FILE` | none | the YAML file above |
| `ENGINE_CONCURRENCY` | `1` | jobs at once on the one engine. One job already uses the whole machine; two fill the gaps it leaves, for more memory |
| `ENGINE_WORKSPACE` | `scratch` | where each job's files go |
| `ENGINE_KEEP_FINISHED` | `32` | how many finished jobs `GET /api/jobs` remembers. Their results stay on disk regardless |
| `ENGINE_RESULT_TTL_S` | `0` | delete a finished job's files after this many seconds; `0` never does |
| `ENGINE_EVICT_ON_COLLECT` | off | delete them once the result is fetched. A client that then loses it cannot ask again |
| `PROMYTHIUM_ENGINE_REVISION` | `unknown` | the revision `GET /api/capabilities` reports; the image sets it from the build argument `ENGINE_REVISION` |
| `HF_TOKEN` | none | Hugging Face access, for the gated models |
| `HF_HOME` | Hugging Face's own | where models are kept; `/app/data/models/hf` in the image |

## Settings

The ones a deployment changes. The rest are tuning, explained beside each in
`config.py`.

| setting | default | |
|---|---|---|
| `transcription.model` | `large-v3` | any faster-whisper model |
| `transcription.language` | `en` | |
| `transcription.device`, `transcription.compute_type` | `auto`, `float16` | **on a CPU set `compute_type: int8`**: `float16` needs a GPU |
| `diarization.pipeline`, `diarization.embedder` | pyannote 3.1, ECAPA | |
| `diarization.clustering_threshold` | the pipeline's own (0.70) | how far apart two voices are before they are two people. When an old recording comes back as one or two voices, try `0.55` |
| `diarization.hf_token_env` | `HF_TOKEN` | the variable the token is read from |
| `keyframes.interval_s`, `keyframes.max_height` | `5`, `1080` | |
| `face_tracking.sample_fps`, `face_tracking.keep_crops` | `1`, `4` | |
| `face_tracking.network` | `mobilenet` | the RetinaFace backbone that finds faces: `mobilenet` or `resnet50` |
| `face_embedding.model` | an ArcFace ViT | see its terms below |
| `visual.model` | `google/siglip2-base-patch16-224` | |
| `ocr.det_arch`, `ocr.reco_arch` | `fast_base`, `crnn_vgg16_bn` | any docTR detection and recognition models |
| `ocr.every_n` | `2` | read every Nth keyframe; `1` reads all, at the cost |
| `documents.max_height`, `documents.ocr` | `2200`, `true` | the height of a rendered page; whether scanned pages are read |
| `text.model` | `sentence-transformers/all-MiniLM-L6-v2` | the text encoder. A caller can name another per call |
| `text.query_prefix`, `text.passage_prefix` | from the model's family | set them for a model the engine does not know: a wrong prefix is never an error, only worse search |
| `media.ffmpeg`, `media.ffprobe` | on `PATH` | |
| `media.max_decode_bytes` | none | refuse a file whose sound would take more memory than this |

### Devices

| setting | default | |
|---|---|---|
| `runtime.devices` | every GPU | `cuda:0,cuda:1`. With no GPU, one lane on the CPU |
| `runtime.slots_per_device` | `1` | how many models may run on one card at once. Each slot may hold its own copy |
| `runtime.cpu_lanes` | `1` | frame sampling at once |
| `runtime.network_lanes` | `1` | `analysis` at once |

A capability's own `device` pins it: `ocr.device: cuda:1`.

### The language model

| setting | default | |
|---|---|---|
| `analysis.model` | empty | **empty turns off** every call that needs one |
| `analysis.backend` | `ollama` | `ollama`, `openai` (any compatible server) or `gemini` |
| `analysis.base_url` | the backend's own | |
| `analysis.api_key_env` | empty | the *name* of the variable holding the key, never the key. For Gemini, empty means `GEMINI_API_KEY` |
| `analysis.context_window`, `analysis.max_output_tokens` | `32768`, `2048` | Ollama truncates a long transcript silently below the window it needs |
| `analysis.thinking` | unset | Gemini: a level (`minimal`) or a number of tokens, whichever the model takes. Thinking counts against the output |
| `analysis.safety_threshold` | the provider's | Gemini: applied to every category |
| `analysis.media_resolution` | `medium` | Gemini: how closely it looks at frames |
| `analysis.concurrency` | `4` | readings in flight at once |
| `analysis.directives` | built in | the questions `analysis` answers: `{name, instruction, schema, inputs}`, `schema` a JSON Schema the answer must satisfy and `inputs` any of `transcript`, `ocr`, `context`. The built-in ones still run: one with a built-in's name replaces it, any other is added |

A hosted model is sent your transcripts, text and frames, and charges for them.
Nothing here limits the spending: set a limit with the provider.

## The models and their terms

The engine ships no weights. It downloads them, and **each comes with its own
license**, which is between you and its author. As we found them in December
2026; check before you rely on it:

| model | for | terms |
|---|---|---|
| [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | transcription | MIT |
| [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1), [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) | diarization | MIT; gated: accept the terms on your account and set `HF_TOKEN` |
| [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | voice vectors | Apache 2.0 |
| [gaunernst/vit_tiny_patch8_112.arcface_ms1mv3](https://huggingface.co/gaunernst/vit_tiny_patch8_112.arcface_ms1mv3) | face vectors | **states none.** It was trained on MS1MV3, a dataset [InsightFace](https://github.com/deepinsight/insightface) distributes; InsightFace makes its data, and the models trained on it, available for non-commercial research only. Choose another model for commercial use |
| RetinaFace, through [batch-face](https://github.com/elliottzheng/batch-face) | finding faces | the package is MIT; we did not find terms for the weights |
| [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | search by picture | Apache 2.0 |
| [docTR](https://github.com/mindee/doctr) `fast_base`, `crnn_vgg16_bn` | text on screen | the library is Apache 2.0 |
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | text vectors | Apache 2.0 |
| [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) | text vectors, when promythium asks | Gemma's own terms; gated |

A face or voice vector describes a person. In many places it is biometric data,
with rules about consent and keeping it: knowing those that apply to you is
yours to do.
