"""The engine boundary contract. No GPU or model download: fake libraries
record what the engine says to them, and the checks compare that.

Run: python tests/test_engine.py (from the repo root).
"""
import contextlib
import json
import sys
import tempfile
import threading as _thr
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PASS = FAIL = 0


def check(name, got, want=True):
    global PASS, FAIL
    ok = got == want
    PASS += ok
    FAIL += not ok
    if not ok:
        print(f"FAIL  {name}\n      got:  {got!r}\n      want: {want!r}")


def _raises(fn, needle):
    """True when fn() raises with `needle` in the message: the message is the
    contract, since an operator reads it."""
    try:
        fn()
    except Exception as exc:
        return needle in str(exc)
    return False


# CI installs no torch and no PIL, so a module-scope heavy import anywhere in
# promythium_engine is fatal there. This blocker makes the local run behave
# like CI, and stays installed so a fake leaning on a real library fails.
HEAVY = {"torch", "transformers", "faster_whisper", "pyannote", "doctr",
         "insightface", "sentence_transformers", "PIL", "timm", "batch_face",
         "speechbrain", "onnxruntime"}


class _Blocker:
    # find_spec, not the legacy find_module: 3.12+ never calls the old hook.
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in HEAVY and name.split(".")[0] not in sys.modules:
            raise ImportError(f"module-scope import of {name} -- "
                              f"the engine promises to load this lazily")


sys.meta_path.insert(0, _Blocker())

# prove the blocker actually fires on this interpreter
try:
    import torch  # noqa: F401
    print("FAIL  the import blocker is inert -- every discipline check below "
          "is vacuous")
    sys.exit(1)
except ImportError:
    pass

import numpy as np  # noqa: E402

import promythium_engine  # noqa: E402
import promythium_engine.capabilities.diarization as diarization_mod  # noqa: E402
import promythium_engine.capabilities.faces as faces_mod  # noqa: E402
import promythium_engine.capabilities.ocr  # noqa: E402
import promythium_engine.capabilities.text  # noqa: E402
import promythium_engine.capabilities.transcription  # noqa: E402
import promythium_engine.capabilities.visual  # noqa: E402
import promythium_engine.media as media_mod  # noqa: E402
import promythium_engine.server.app  # noqa: E402
import promythium_engine.server.jobs  # noqa: E402
from promythium_engine import (Analysis, Diarization, DirectiveResult,  # noqa: E402
                        Engine, EngineConfig, FaceTrack, KeyframeSample,
                        FaceTracking, FaceVectors, ImageVectors, Lane, OcrPage,
                        OcrResult, SpeechTurn, TextVectors, TrackCrop,
                        Transcription, Word, as_jsonable, decode)
from promythium_engine import client as engine_client  # noqa: E402
from promythium_engine.protocols import DEFAULTS, PROTOCOLS  # noqa: E402
from promythium_engine.server.__main__ import config_from_env  # noqa: E402

check("importing the engine needed no heavy module", True)


# Fake model libraries, inserted after the blocker: sys.modules wins over
# meta_path, so only these names resolve and anything unexpected still raises.
def _module(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self.arr, dim))

    def to(self, device):
        return self

    def squeeze(self):
        return _FakeTensor(np.squeeze(self.arr))

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


_fake_torch = _module(
    "torch",
    from_numpy=lambda a: _FakeTensor(a),
    no_grad=lambda: contextlib.nullcontext(),
    inference_mode=lambda: contextlib.nullcontext(),
    device=lambda s: s,
    cuda=types.SimpleNamespace(is_available=lambda: False),
    backends=types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            matmul=types.SimpleNamespace(allow_tf32=True)),
        cudnn=types.SimpleNamespace(allow_tf32=True)),
)

RECORDED = {}


class _Whisper:
    def __init__(self, model, **kw):
        RECORDED["whisper_init"] = (model, kw)
        RECORDED.setdefault("whisper_builds", []).append(kw)

    def transcribe(self, path, **kw):
        RECORDED["whisper_call"] = (path, kw)
        word = types.SimpleNamespace
        seg1 = types.SimpleNamespace(words=[
            word(word=" Hello ", start=0.0, end=0.4, probability=0.97),
            word(word="   ", start=0.4, end=0.5, probability=0.10),
            word(word="there", start=0.5, end=0.9, probability=None),
        ])
        seg2 = types.SimpleNamespace(words=None)
        return iter([seg1, seg2]), {"info": True}


class _Batched:
    def __init__(self, model):
        RECORDED["whisper_batched"] = type(model).__name__
        self._model = model

    def transcribe(self, path, **kw):
        return self._model.transcribe(path, **kw)


_module("faster_whisper", WhisperModel=_Whisper, BatchedInferencePipeline=_Batched)

_TURNS = [(0.0, 2.0, "SPEAKER_00"),      # long enough to embed
          (2.0, 2.5, "SPEAKER_01"),      # under min_turn_s -> no vector
          (2.5, 22.5, "SPEAKER_00")]     # over embed_max_s -> centre crop


class _Annotation:
    def itertracks(self, yield_label=True):
        for start, end, label in _TURNS:
            seg = types.SimpleNamespace(start=start, end=end,
                                        duration=end - start)
            yield seg, None, label


class _DiarizeOutput:
    """pyannote 4.x wraps results; the capability must unwrap to the
    non-overlapping annotation."""
    exclusive_speaker_diarization = _Annotation()


class _Pipe:
    def parameters(self, instantiated=False):
        return {"segmentation": {"min_duration_off": 0.0},
                "clustering": {"method": "centroid", "threshold": 0.7}} if instantiated else {}

    def instantiate(self, params):
        RECORDED["pyannote_params"] = params
        return self

    def __call__(self, payload):
        RECORDED["pyannote_call"] = {
            "keys": sorted(payload), "sr": payload["sample_rate"],
            "wave_shape": payload["waveform"].arr.shape}
        # pyannote's fix_reproducibility, faithfully reproduced: both TF32
        # flags off, process-global, never restored
        _fake_torch.backends.cuda.matmul.allow_tf32 = False
        _fake_torch.backends.cudnn.allow_tf32 = False
        return _DiarizeOutput()

    def to(self, device):
        RECORDED["pyannote_to"] = device
        return self


class _Pipeline:
    @staticmethod
    def from_pretrained(name, **kw):
        RECORDED["pyannote_init"] = (name, sorted(kw))
        return _Pipe()


_module("pyannote", audio=None)
_module("pyannote.audio", Pipeline=_Pipeline)


class _Ecapa:
    def encode_batch(self, tensor):
        RECORDED.setdefault("ecapa_chunks", []).append(tensor.arr.shape[-1])
        RECORDED.setdefault("ecapa_tf32", []).append(
            _fake_torch.backends.cudnn.allow_tf32)
        return _FakeTensor(np.array([[3.0, 4.0]], dtype=np.float32))

    @classmethod
    def from_hparams(cls, source=None, savedir=None, run_opts=None):
        RECORDED["ecapa_init"] = (source, savedir, run_opts)
        return cls()


_module("speechbrain")
_module("speechbrain.inference")
_module("speechbrain.inference.speaker", EncoderClassifier=_Ecapa)

_module("batch_face", RetinaFace=lambda gpu_id, network: RECORDED.update(
    retinaface=(gpu_id, network)) or (lambda frames, threshold: [[]] * len(frames)))


class _Timm:
    @staticmethod
    def create_model(name, pretrained=None, num_classes=None):
        RECORDED["timm_init"] = (name, pretrained, num_classes)

        class _M:
            def eval(self):
                return self
        return _M()


_module("timm", create_model=_Timm.create_model)


class _AutoModel:
    @staticmethod
    def from_pretrained(name):
        RECORDED["siglip_model"] = name

        class _M:
            def eval(self):
                return self
        return _M()


class _AutoProcessor:
    @staticmethod
    def from_pretrained(name):
        RECORDED["siglip_processor"] = name
        return object()


_module("transformers", AutoModel=_AutoModel, AutoProcessor=_AutoProcessor)


def _ocr_predictor(det_arch=None, reco_arch=None, det_bs=None,
                   pretrained=None, assume_straight_pages=None):
    RECORDED["doctr_init"] = (det_arch, reco_arch, det_bs, pretrained,
                              assume_straight_pages)

    class _M:
        def eval(self):
            return self
    return _M()


_module("doctr")
_module("doctr.models", ocr_predictor=_ocr_predictor)
_module("doctr.io", DocumentFile=None)


class _Sentence:
    _live = 0
    _live_lock = _thr.Lock()

    def __init__(self, name, device=None):
        RECORDED["sentence_init"] = (name, device)
        RECORDED["sentence_inits"] = RECORDED.get("sentence_inits", 0) + 1
        # how many constructions were in flight at once: transformers'
        # meta-device init is process-global, so more than one is the bug
        with _Sentence._live_lock:
            _Sentence._live += 1
            RECORDED["sentence_peak"] = max(RECORDED.get("sentence_peak", 0), _Sentence._live)
        time.sleep(RECORDED.get("sentence_init_delay", 0.0))
        with _Sentence._live_lock:
            _Sentence._live -= 1

    def encode(self, texts, **kw):
        RECORDED["sentence_call"] = (list(texts), kw)
        return np.ones((len(texts), 4), dtype=np.float32)


_module("sentence_transformers", SentenceTransformer=_Sentence)


cfg = EngineConfig()
check("transcription defaults match the stage fallbacks",
      (cfg.transcription.beam_size, cfg.transcription.batch_size,
       cfg.transcription.language, cfg.transcription.vad_filter),
      (5, 8, "en", True))
check("face tracking defaults match the stage fallbacks",
      (cfg.face_tracking.network, cfg.face_tracking.keep_crops,
       cfg.face_tracking.appearance_min, cfg.face_tracking.min_crop_quality,
       cfg.face_tracking.iou_min, cfg.face_tracking.max_gap_s),
      ("mobilenet", 4, 0.35, 24.0, 0.3, 1.5))
check("the ecapa cache stays where 3 GB already sit",
      cfg.diarization.embedder_cache, "data/models/ecapa")

try:
    EngineConfig.from_mapping({"transcriptoin": {}})
    check("a typo'd section is an error, not a default", "accepted", "raises")
except ValueError as e:
    check("a typo'd section is an error, not a default",
          "transcriptoin" in str(e))
try:
    EngineConfig.from_mapping({"ocr": {"every_m": 3}})
    check("a typo'd key is an error, not a default", "accepted", "raises")
except ValueError as e:
    check("a typo'd key is an error, not a default", "every_m" in str(e))

built = EngineConfig.from_mapping({"ocr": {"every_n": 3},
                                   "media": {"ffmpeg": "/opt/ffmpeg"}})
check("from_mapping overrides what it names and defaults the rest",
      (built.ocr.every_n, built.ocr.min_words, built.media.ffmpeg,
       built.media.ffprobe),
      (3, 2, "/opt/ffmpeg", "ffprobe"))

secret = EngineConfig.from_mapping({"diarization": {"hf_token": "hf_abc"}})
check("describe() never leaks a credential",
      secret.describe()["diarization"]["hf_token"], True)

env_cfg = config_from_env({"ENGINE_TRANSCRIPTION_MODEL": "distil-large-v3",
                           "ENGINE_FACE_TRACKING_MAX_GAP_S": "2.5",
                           "ENGINE_OCR_EVERY_N": "4"})
check("server env vars land on the typed config, coerced",
      (env_cfg.transcription.model, env_cfg.face_tracking.max_gap_s,
       env_cfg.ocr.every_n),
      ("distil-large-v3", 2.5, 4))
try:
    config_from_env({"ENGINE_OCR_EVERY_M": "4"})
    check("server: a typo'd env var refuses to boot", "accepted", "raises")
except ValueError as e:
    check("server: a typo'd env var refuses to boot", "every_m" in str(e).lower())


engine = Engine(EngineConfig())
check("nothing loads until something asks",
      [n for n, d in engine.describe()["capabilities"].items() if d["loaded"]],
      [])
try:
    Engine(overrides={"transcriberr": object()})
    check("an unknown override is an error", "accepted", "raises")
except ValueError as e:
    check("an unknown override is an error", "transcriberr" in str(e))

check("the tracker and the track embedder are ONE model",
      engine.capability("face_tracker").embedder
      is engine.capability("face_embedder"))

# the analyzer refuses to build unconfigured, so the conformance engine
# names a model; every other capability builds from pure defaults
_proto_engine = Engine(EngineConfig.from_mapping(
    {"analysis": {"model": "proto"}}))
for name, proto in PROTOCOLS.items():
    impl = type(_proto_engine.capability(name))
    missing = [m for m in dir(proto)
               if not m.startswith("_") and not hasattr(impl, m)]
    check(f"protocol {name}: implementation declares every method",
          missing, [])


tconf = EngineConfig.from_mapping({"transcription": {
    "model": "large-v3", "device": "cuda", "compute_type": "float16"}})
t = Engine(tconf).transcribe("/media/ep.opus")
check("whisper constructed exactly as Models.asr did -- and NO device_index "
      "kwarg on the unindexed path",
      RECORDED["whisper_init"],
      ("large-v3", {"device": "cuda", "compute_type": "float16"}))
check("the batched pipeline wraps the model when available",
      RECORDED["whisper_batched"], "_Whisper")
check("transcribe kwargs are byte-for-byte main's",
      RECORDED["whisper_call"][1],
      {"language": "en", "word_timestamps": True, "vad_filter": True,
       "beam_size": 5, "batch_size": 8})
check("words are stripped, empties dropped, None probability kept",
      [(w.start, w.end, w.token, w.probability) for w in t.words],
      [(0.0, 0.4, "Hello", 0.97), (0.5, 0.9, "there", None)])
check("the result carries no store vocabulary",
      [a for a in ("content_id", "run_id", "segment_id")
       if hasattr(t, a)], [])


_real_load_f32 = media_mod.load_f32
_SR = 16000
media_mod.load_f32 = lambda path, sr, max_bytes=None, ffmpeg=None, ffprobe=None: (
    RECORDED.update(load_f32=(path, sr, max_bytes)) or
    np.zeros(30 * _SR, dtype=np.float32))
try:
    dconf = EngineConfig.from_mapping({
        "diarization": {"hf_token": "hf_test", "min_turn_s": 0.8,
                        "embed_max_s": 12.0},
        "media": {"max_decode_bytes": 3_000_000_000}})
    d = Engine(dconf).diarize("/media/ep.opus")
finally:
    media_mod.load_f32 = _real_load_f32

check("pyannote 4.x gets token=, and the model terms error stays possible",
      RECORDED["pyannote_init"], ("pyannote/speaker-diarization-3.1", ["token"]))
check("the decode guard crosses into the engine",
      RECORDED["load_f32"], ("/media/ep.opus", _SR, 3_000_000_000))
check("the pipeline's own voice threshold is left alone unless one is set",
      "pyannote_params" in RECORDED, False)
diarization_mod.PyannoteDiarizer(EngineConfig.from_mapping(
    {"diarization": {"hf_token": "t", "clustering_threshold": 0.55}}).diarization)._pipeline()
check("a voice threshold replaces the pipeline's, and nothing else of its tuning",
      RECORDED["pyannote_params"], {"segmentation": {"min_duration_off": 0.0},
                                    "clustering": {"method": "centroid", "threshold": 0.55}})
check("pyannote receives a waveform dict, never a path (torchcodec detour)",
      RECORDED["pyannote_call"],
      {"keys": ["sample_rate", "waveform"], "sr": _SR,
       "wave_shape": (1, 30 * _SR)})
check("ecapa cache path and source are unchanged -- moving it re-downloads",
      RECORDED["ecapa_init"],
      ("speechbrain/spkrec-ecapa-voxceleb", "data/models/ecapa",
       {"device": "cpu"}))
check("turns keep pyannote's order and labels",
      [(round(x.start, 1), round(x.end, 1), x.label) for x in d.turns],
      [(0.0, 2.0, "SPEAKER_00"), (2.0, 2.5, "SPEAKER_01"),
       (2.5, 22.5, "SPEAKER_00")])
check("a turn under min_turn_s gets no vector",
      [x.vector is None for x in d.turns], [False, True, False])
check("vectors are L2-normalised float32",
      [round(float(np.linalg.norm(x.vector)), 5) for x in d.turns
       if x.vector is not None], [1.0, 1.0])
check("a 20s turn is centre-cropped to embed_max_s before encoding",
      RECORDED["ecapa_chunks"], [2 * _SR, 12 * _SR])
# pyannote turns the TF32 flags off globally and never back. ECAPA must still
# see them off (restoring earlier would change stored voice vectors), and the
# process must get them back afterwards.
check("ecapa still runs in pyannote's flags-off world -- voice vectors stay "
      "byte-identical", RECORDED["ecapa_tf32"], [False, False])
check("and diarize restores the process-global TF32 flags on the way out",
      (_fake_torch.backends.cuda.matmul.allow_tf32,
       _fake_torch.backends.cudnn.allow_tf32), (True, True))


# A changed constructor default re-runs the archive under a different model
# with nothing marking the output stale.
Engine(EngineConfig()).capability("face_tracker")._load()
check("retinaface: cpu maps to gpu_id -1, network from config",
      RECORDED["retinaface"], (-1, "mobilenet"))
Engine(EngineConfig()).capability("face_embedder")._load()
check("timm: same hub model, pretrained, headless",
      RECORDED["timm_init"],
      ("hf_hub:gaunernst/vit_tiny_patch8_112.arcface_ms1mv3", True, 0))
Engine(EngineConfig()).capability("image_embedder")._load()
check("siglip: one name for model and processor",
      (RECORDED["siglip_model"], RECORDED["siglip_processor"]),
      ("google/siglip2-base-patch16-224", "google/siglip2-base-patch16-224"))
Engine(EngineConfig()).capability("ocr_reader")._load()
check("doctr: same arches, pretrained, straight pages -- and det_bs now "
      "REACHES the model, defaulting to doctr's own 2 so nothing changes "
      "until a word-for-word check clears raising it",
      RECORDED["doctr_init"], ("fast_base", "crnn_vgg16_bn", 2, True, True))

tx = Engine(EngineConfig()).embed_texts(["a", "b"])
# Two callers reaching an unloaded embedder at once must construct the model
# once: concurrent constructions race in transformers' meta-device init.
import threading as _threading  # noqa: E402
from promythium_engine.capabilities.text import SentenceTextEmbedder as _STE  # noqa: E402
RECORDED["sentence_inits"], RECORDED["sentence_init_delay"] = 0, 0.15
_shared = _STE()
_racers = [_threading.Thread(target=lambda: _shared.embed(["x"])) for _ in range(4)]
for _t in _racers: _t.start()
for _t in _racers: _t.join()
RECORDED["sentence_init_delay"] = 0.0
check("four concurrent first calls load the encoder exactly once", RECORDED["sentence_inits"], 1)
# Two different embedders must not load at once either: the hazard is
# process-global, so a per-instance lock does not see the other instance.
from promythium_engine.config import TextConfig as _TC2  # noqa: E402
RECORDED["sentence_peak"], RECORDED["sentence_init_delay"] = 0, 0.15
_pair = [_STE(_TC2(model="intfloat/e5-large-v2")), _STE(_TC2(model="google/embeddinggemma-300m"))]
_threads = [_threading.Thread(target=lambda e=e: e.embed(["x"])) for e in _pair for _ in range(2)]
for _t in _threads: _t.start()
for _t in _threads: _t.join()
RECORDED["sentence_init_delay"] = 0.0
check("two different encoders never load at the same moment, and each loads once",
      (RECORDED["sentence_peak"], RECORDED["sentence_inits"]), (1, 3))
RECORDED["sentence_inits"], RECORDED["sentence_peak"] = 0, 0
RECORDED["sentence_init_delay"] = 0.15
_two = Engine(EngineConfig(text=_TC2(model="intfloat/e5-large-v2")))
_ts = [_threading.Thread(target=lambda: _two.embed_texts(["x"])),
       _threading.Thread(target=lambda: _two.embed_texts(["x"], encoder={"model": "google/embeddinggemma-300m"}))]
for _t in _ts: _t.start()
for _t in _ts: _t.join()
RECORDED["sentence_init_delay"] = 0.0
check("the configured encoder and a named space never load at the same moment (#1183)",
      (RECORDED["sentence_inits"], RECORDED["sentence_peak"]), (2, 1))
tx = Engine(EngineConfig()).embed_texts(["a", "b"])
check("a symmetric encoder gets the text untouched, for passages and queries",
      RECORDED["sentence_call"][0], ["a", "b"])
from promythium_engine.config import TextConfig as _TextConfig  # noqa: E402
from promythium_engine.capabilities.text import prefix as _prefix  # noqa: E402
_e5 = Engine(EngineConfig(text=_TextConfig(model="intfloat/e5-large-v2")))
_e5.embed_texts(["a"])
check("e5 passages carry the passage prefix (#93)", RECORDED["sentence_call"][0], ["passage: a"])
_e5.embed_texts(["a"], kind="query")
check("e5 queries carry the query prefix", RECORDED["sentence_call"][0], ["query: a"])
check("the prefix is decided from the model name alone",
      (_prefix("intfloat/multilingual-e5-base", "query"), _prefix("BAAI/bge-small-en", "query"), _prefix("intfloat/e5-large-v2", "passage")),
      ("query: ", "", "passage: "))
try:
    _prefix("intfloat/e5-large-v2", "document"); check("an unknown kind is refused", "accepted", "ValueError")
except ValueError:
    check("an unknown kind is refused", True, True)
# An explicit config prefix wins over the table, "" too: "no prefix" is a
# decision, not an absence.
check("the family table knows the measured encoders' words",
      (_prefix("google/embeddinggemma-300m", "query"), _prefix("google/embeddinggemma-300m", "passage"),
       _prefix("Snowflake/snowflake-arctic-embed-l-v2.0", "query"), _prefix("Snowflake/snowflake-arctic-embed-l-v2.0", "passage"),
       _prefix("nomic-ai/nomic-embed-text-v2-moe", "query"), _prefix("nomic-ai/nomic-embed-text-v2-moe", "passage"),
       _prefix("Qwen/Qwen3-Embedding-0.6B", "passage")),
      ("task: search result | query: ", "title: none | text: ", "query: ", "", "search_query: ",
       "search_document: ", ""))
check("an explicit prefix wins over the table, and an explicit empty string is an answer",
      (_prefix("intfloat/e5-large-v2", "query", override="Represent this: "),
       _prefix("intfloat/e5-large-v2", "passage", override="")),
      ("Represent this: ", ""))
check("a family the table never heard of gets no prefix", _prefix("acme/mystery-embed", "query"), "")
_gm = Engine(EngineConfig(text=_TextConfig(model="google/embeddinggemma-300m")))
_gm.embed_texts(["a"], kind="query")
check("gemma queries carry gemma's words through the embedder", RECORDED["sentence_call"][0],
      ["task: search result | query: a"])
_ov = Engine(EngineConfig(text=_TextConfig(model="google/embeddinggemma-300m", passage_prefix="doc: ")))
_ov.embed_texts(["a"])
check("a configured prefix reaches the embedder over the table's", RECORDED["sentence_call"][0], ["doc: a"])
# Matryoshka: the fake encoder answers 4 dims of ones; dims=2 keeps two and
# re-normalises, for queries and passages alike.
_mr = Engine(EngineConfig(text=_TextConfig(model="google/embeddinggemma-300m", dims=2)))
_cut = _mr.embed_texts(["a", "b"]).vectors
check("dims truncates to the leading dims and re-normalises",
      (_cut.shape, round(float(np.linalg.norm(_cut[0])), 4), round(float(_cut[0][0]), 4)),
      ((2, 2), 1.0, 0.7071))
check("dims wider than the model changes nothing",
      Engine(EngineConfig(text=_TextConfig(model="x", dims=9))).embed_texts(["a"]).vectors.shape, (1, 4))
# A caller may name the space, so a node embeds into the host's space, not
# its own default.
_eng = Engine(EngineConfig(text=_TextConfig(model="intfloat/e5-large-v2")))
_eng.embed_texts(["a"], encoder={"model": "google/embeddinggemma-300m"})
check("an encoder named by the caller is embedded with, prefixes and all",
      RECORDED["sentence_call"][0], ["title: none | text: a"])
check("the named space's model is what the result reports",
      _eng.embed_texts(["a"], encoder={"model": "google/embeddinggemma-300m"}).model,
      "google/embeddinggemma-300m")
_eng.embed_texts(["a"], encoder={"model": "intfloat/e5-large-v2"})
check("naming the configured space builds nothing extra", (RECORDED["sentence_call"][0], len(_eng._spaces)),
      (["passage: a"], 1))
try:
    _eng.embed_texts(["a"], encoder={"modle": "typo"}); check("an unknown encoder key is refused", "accepted", "ValueError")
except ValueError as exc:
    check("an unknown encoder key is refused", "modle" in str(exc), True)
tx = Engine(EngineConfig()).embed_texts(["a", "b"])
check("sentence-transformers: bare constructor when no device is set "
      "(the library picks cuda exactly as Models.sentence did)",
      RECORDED["sentence_init"], ("sentence-transformers/all-MiniLM-L6-v2", None))
check("encode kwargs are main's: batch from config, normalised, no bars",
      RECORDED["sentence_call"][1],
      {"batch_size": 128, "normalize_embeddings": True,
       "show_progress_bar": False})
check("text vectors carry the model that made them", tx.model,
      "sentence-transformers/all-MiniLM-L6-v2")


_ocr_wire = json.loads(json.dumps(as_jsonable(
    OcrResult(pages=(OcrPage(words=("hi",)),), model="m", elapsed_s=1.0,
              every_n=3))))
check("ocr: the stride that ran survives the wire",
      decode(_ocr_wire, OcrResult).every_n, 3)
check("ocr: an old wire without a stride decodes, and says nothing",
      decode({"pages": [], "model": "m", "elapsed_s": 1.0},
             OcrResult).every_n, 0)
check("wire: a JSON integer is a fine float",
      decode({"start": 2, "end": 3, "token": "x", "confidence": None},
             Word).start, 2.0)
try:
    decode({"start": "00000../..", "end": 3.0, "token": "x",
            "confidence": None}, Word)
    _coerced = "accepted"
except TypeError:
    _coerced = "refused"
check("wire: a string in a float field is refused, not passed along",
      _coerced, "refused")

import cv2  # noqa: E402

_crop = np.zeros((112, 112, 3), dtype=np.uint8)


class _CapFake:
    def __init__(self, result=None, boom=None):
        self.result, self.boom = result, boom

    def _go(self):
        if self.boom:
            raise RuntimeError(self.boom)
        return self.result

    def transcribe(self, path):
        return self._go()

    def diarize(self, path):
        return self._go()


_t = Transcription(words=(), model="m", elapsed_s=0.1)
_d = Diarization(turns=(), pipeline="p", embedder="e", elapsed_s=0.1)

_real_has_video = media_mod.has_video
media_mod.has_video = lambda p, ffprobe=None: False
try:
    e = Engine(overrides={"transcriber": _CapFake(_t),
                          "diarizer": _CapFake(_d)})
    r = e.extract("/media/audio-only.opus")
    check("audio-only media sheds the vision capabilities, no scratch needed",
          (r.transcription is not None, r.diarization is not None,
           r.keyframes, r.face_tracking, r.ocr, r.errors),
          (True, True, None, None, None, {}))

    e = Engine(overrides={"transcriber": _CapFake(boom="asr fell over"),
                          "diarizer": _CapFake(_d)})
    r = e.extract("/media/audio-only.opus")
    check("one capability's crash is recorded as ITS error, the rest still run",
          (r.transcription, "transcription" in r.errors,
           r.diarization is not None),
          (None, True, True))

    r = Engine(overrides={"transcriber": _CapFake(_t)}).extract(
        "/media/audio-only.opus", capabilities=())
    check("an empty capability selection runs nothing",
          (r.transcription, r.diarization, r.timings, r.errors),
          (None, None, {}, {}))
finally:
    media_mod.has_video = _real_has_video

from promythium_engine.server.jobs import JobQueue  # noqa: E402

_q = JobQueue(run=lambda job, ctx: None)
check("the job queue preserves 'nothing' as distinct from 'everything'",
      (_q.submit("/x", capabilities=[]).capabilities,
       _q.submit("/x", capabilities=None).capabilities),
      ((), None))
_q.shutdown()


_pin_base = EngineConfig.from_mapping({"ocr": {"device": "cpu"}})
_pinned = _pin_base.pinned("cuda:1")
check("pinned() sets every unset device, transcription's 'auto' included",
      (_pinned.transcription.device, _pinned.diarization.device,
       _pinned.face_tracking.device, _pinned.visual.device,
       _pinned.text.device),
      ("cuda:1", "cuda:1", "cuda:1", "cuda:1", "cuda:1"))
check("pinned() never overrides an explicit device choice",
      _pinned.ocr.device, "cpu")
check("pinned() leaves the original config untouched",
      (_pin_base.transcription.device, _pin_base.diarization.device),
      ("auto", None))

Engine(EngineConfig.from_mapping(
    {"transcription": {"device": "cuda:1"}})).capability("transcriber")._load()
check("an indexed device splits into (device, device_index) for CTranslate2",
      RECORDED["whisper_init"],
      ("large-v3", {"device": "cuda", "device_index": 1,
                    "compute_type": "float16"}))

_seen_ctx = []
_qq = JobQueue(run=lambda job, ctx: _seen_ctx.append(ctx), contexts=("dev0",))
_job = _qq.submit("/x")
import time as _t2
for _ in range(100):
    if _job.status in ("done", "failed"):
        break
    _t2.sleep(0.02)
check("each job runner runs with ITS context, not a shared one",
      _seen_ctx, ["dev0"])
_qq.shutdown()

# Every barrier below has a timeout, so "not actually concurrent" fails
# instead of hanging.
import threading as _threading  # noqa: E402

check("runtime devices normalize from the env comma form",
      EngineConfig.from_mapping(
          {"runtime": {"devices": "cuda:0, cuda:1"}}).runtime.devices,
      ("cuda:0", "cuda:1"))
check("without a GPU stack the engine has exactly one lane",
      Engine(EngineConfig())._devices(), (Lane(None, 0),))

check("a device named twice refuses instead of collapsing into one lane",
      _raises(lambda: EngineConfig.from_mapping(
          {"runtime": {"devices": ["cuda:0", "cuda:0"]}}),
          "more than once"), True)
check("and so does the env comma form",
      _raises(lambda: EngineConfig.from_mapping(
          {"runtime": {"devices": "cuda:0,cuda:0"}}), "more than once"), True)
check("slots below one refuses",
      _raises(lambda: EngineConfig.from_mapping(
          {"runtime": {"slots_per_device": 0}}), "at least 1"), True)
check("slots split one device into that many lanes",
      Engine(EngineConfig.from_mapping({"runtime": {
          "devices": ["cuda:0"], "slots_per_device": 2}}))._devices(),
      (Lane("cuda:0", 0), Lane("cuda:0", 1)))
check("two devices at two slots are four lanes",
      Engine(EngineConfig.from_mapping({"runtime": {
          "devices": ["cuda:0", "cuda:1"], "slots_per_device": 2}}))._devices(),
      (Lane("cuda:0", 0), Lane("cuda:0", 1),
       Lane("cuda:1", 0), Lane("cuda:1", 1)))

_two_lanes = EngineConfig.from_mapping(
    {"runtime": {"devices": ["cuda:0", "cuda:1"]}})

_bar = _threading.Barrier(2, timeout=10)


class _Meet:
    """Returns only when both capabilities are inside their call."""

    def __init__(self, result):
        self.result = result

    def transcribe(self, path):
        _bar.wait()
        return self.result

    def diarize(self, path):
        _bar.wait()
        return self.result


_real_has_video = media_mod.has_video
media_mod.has_video = lambda p, ffprobe=None: False
try:
    r = Engine(_two_lanes, overrides={"transcriber": _Meet(_t),
                                      "diarizer": _Meet(_d)}).extract(
        "/a.opus", capabilities=("transcription", "diarization"))
    check("two lanes run two independent GPU capabilities concurrently",
          (r.errors, r.transcription is not None, r.diarization is not None),
          ({}, True, True))

    RECORDED["whisper_builds"] = []
    e = Engine(_two_lanes)
    e.extract("/a.opus", capabilities=("transcription",))
    e.extract("/a.opus", capabilities=("transcription",))
    check("a capability homes on one lane: built once, pinned to lane 0, "
          "never resident twice",
          RECORDED["whisper_builds"],
          [{"device": "cuda", "device_index": 0, "compute_type": "float16"}])

    # Two extracts at once, one capability: counts builds rather than
    # inferring queueing from timing.
    def _contend(cfg, timeout):
        built, gate = [], _threading.Barrier(2, timeout=timeout)

        class _Blocking:
            def transcribe(self, path):
                gate.wait()      # only returns if BOTH extracts are inside
                return _t

        class _Counting(Engine):
            def _build(self, name, device=None):
                built.append((name, device))
                return _Blocking()

        engine = _Counting(cfg)
        out = []
        threads = [_threading.Thread(
            target=lambda i=i: out.append(engine.extract(
                f"/{i}.opus", capabilities=("transcription",)).errors))
            for i in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout + 5)
        return built, out

    # one slot: the barrier breaks, which is the proof of queueing
    built, errs = _contend(EngineConfig.from_mapping(
        {"runtime": {"devices": ["cuda:0"]}}), 1)
    check("at one slot a second job queues behind the single copy",
          (built, [bool(e) for e in errs]),
          ([("transcriber", "cuda:0")], [True, True]))
    check("and the wait is reported as the capability's own error",
          all("BrokenBarrier" in "".join(e.values()) for e in errs), True)

    # Two devices at one slot each still queues: only slots_per_device
    # licenses a second copy. This is the only check guarding max_homes.
    built, errs = _contend(_two_lanes, 1)
    check("a second card does NOT get a second copy unasked",
          (built, [bool(e) for e in errs]),
          ([("transcriber", "cuda:0")], [True, True]))

    built, errs = _contend(EngineConfig.from_mapping(
        {"runtime": {"devices": ["cuda:0"], "slots_per_device": 2}}), 5)
    check("at two slots the second job builds its own copy and overlaps",
          (built, errs),
          ([("transcriber", "cuda:0"), ("transcriber", "cuda:0")], [{}, {}]))

    built = []

    class _CountOnce(Engine):
        def _build(self, name, device=None):
            built.append((name, device))
            return _CapFake(_t)

    e2 = _CountOnce(EngineConfig.from_mapping(
        {"runtime": {"devices": ["cuda:0"], "slots_per_device": 2}}))
    e2.extract("/a.opus", capabilities=("transcription",))
    e2.extract("/b.opus", capabilities=("transcription",))
    check("slots do not duplicate a model that nothing is waiting for",
          built, [("transcriber", "cuda:0")])
finally:
    media_mod.has_video = _real_has_video

import http.server  # noqa: E402
import json as _json  # noqa: E402
import os  # noqa: E402

import http.client as _http_client  # noqa: E402
import threading as _thr_mod  # noqa: E402
import time as _time_mod  # noqa: E402
from promythium_engine.capabilities.analysis import (BUILT_IN, HttpAnalyzer,  # noqa: E402
                                              collapse_ocr,
                                              OllamaAnalyzer,
                                              OpenAICompatAnalyzer,
                                              render_ocr, render_seen,
                                              render_transcript)
from promythium_engine.config import AnalysisConfig, Directive  # noqa: E402

try:
    AnalysisConfig(backend="grok")
    check("an unknown analysis backend refuses at construction", "ok", "raises")
except ValueError as err:
    check("an unknown analysis backend refuses at construction",
          "grok" in str(err))
try:
    Directive(name="x", instruction="i", schema={}, inputs=("transcript", "vibes"))
    check("a directive with unknown inputs refuses", "ok", "raises")
except ValueError as err:
    check("a directive with unknown inputs refuses", "vibes" in str(err))
try:
    HttpAnalyzer(AnalysisConfig())
    check("an unconfigured analyzer refuses loudly, naming the fix",
          "built", "raises")
except ValueError as err:
    check("an unconfigured analyzer refuses loudly, naming the fix",
          "analysis.model" in str(err))

_an_cfg = AnalysisConfig(model="test-model", directives=(
    {"name": "summary", "instruction": "OVERRIDDEN", "schema": {}},
    {"name": "custom", "instruction": "count dogs", "schema": {}},
))
_names = [d.name for d in HttpAnalyzer(_an_cfg).directives()]
check("config directives override built-ins by name and append new ones",
      (_names, [d for d in HttpAnalyzer(_an_cfg).directives()
                if d.name == "summary"][0].instruction),
      ([d.name for d in BUILT_IN] + ["custom"], "OVERRIDDEN"))

_tr = Transcription(words=(
    Word(0.0, 0.5, "hey", 0.9), Word(0.5, 1.0, "dov", 0.9),
    Word(2.0, 2.5, "what's", 0.9), Word(2.5, 3.0, "up", 0.9),
    Word(3.1, 3.5, "nothing", 0.9)), model="m", elapsed_s=1.0)
_di = Diarization(turns=(
    SpeechTurn(0.0, 1.5, "SPEAKER_00", None),
    SpeechTurn(2.0, 3.05, "SPEAKER_01", None),
    SpeechTurn(3.05, 4.0, "SPEAKER_01", None)), pipeline="p", embedder="e",
    elapsed_s=1.0)
_rendered = render_transcript(_tr, _di, {"SPEAKER_00": "Elias"})
check("transcript rendering: names from context, midpoint word assignment, "
      "consecutive same-speaker turns merged, seconds cited inline",
      _rendered,
      "Elias [0:00:00] (t=0): hey dov\n"
      "SPEAKER_01 [0:00:02] (t=2): what's up nothing")
check("ocr rendering collapses a static caption into one fact",
      render_ocr([(0.0, "BREAKING"), (5.0, "BREAKING"), (10.0, "SPORTS")]),
      "[0:00:00] (t=0) BREAKING\n[0:00:10] (t=10) SPORTS")

# OCR repeats are near-duplicates, not exact: the same overlay re-read with
# different noise each time.
_overlay = [(0.0, "PARADISE SUPER MAIN EVENT DAY 2B UTG 830 K ZDENEK ZIZKA"),
            (10.0, "PARADISS SUPER MAIN EVENT DAY 2B UTG 830 K ZDENEK ZIZKA"),
            (20.0, "PARADSE SUPER MAIN EVENT DAY 2B a UTG 830 K ZDENEK ZIZKA"),
            (30.0, "BREK SCHUTTEN Eliminated PAIR OF KINGS")]
check("ocr rendering collapses NEAR-duplicates, which is how OCR repeats",
      [text for _, text in collapse_ocr(_overlay)],
      ["PARADSE SUPER MAIN EVENT DAY 2B a UTG 830 K ZDENEK ZIZKA",
       "BREK SCHUTTEN Eliminated PAIR OF KINGS"])
check("and the fullest reading of a collapsed run is the one kept",
      collapse_ocr([(0.0, "GGPOKER PARADISE"),
                    (5.0, "GGPOKER PARADISE SUPER MAIN EVENT")])[0][1],
      "GGPOKER PARADISE SUPER MAIN EVENT")
check("a line with no real tokens is dropped rather than compared",
      collapse_ocr([(0.0, "- 9 a |"), (1.0, "REAL CONTENT HERE")]),
      [(1.0, "REAL CONTENT HERE")])


class _CountingAnalyzer(HttpAnalyzer):
    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def _complete(self, system, user, schema):
        self.calls.append(user)
        return _json.dumps({"ok": len(self.calls)})


_small = _CountingAnalyzer(AnalysisConfig(model="m", context_window=200000))
_small._run_directive(Directive(name="d", instruction="do", schema={}),
                      [("TRANSCRIPT", "short text")])
check("a transcript that fits the window is ONE call", len(_small.calls), 1)

_big = _CountingAnalyzer(AnalysisConfig(model="m", context_window=1000,
                                        max_output_tokens=100))
_big._run_directive(Directive(name="d", instruction="do", schema={}),
                    [("TRANSCRIPT", "\n".join("line %d" % i * 40
                                              for i in range(200)))])
check("an oversized transcript maps over chunks then merges in ONE more "
      "constrained call", len(_big.calls) >= 3)
check("the merge call carries the part answers, not the raw transcript",
      "PART ANSWERS" in _big.calls[-1])


class _SpanAnalyzer(HttpAnalyzer):
    def __init__(self, config):
        super().__init__(config)
        self.prompts = []
        self._guard = _thr_mod.Lock()

    def _complete(self, system, user, schema):
        # Look prompts up by span range, never by arrival order: spans run
        # concurrently.
        with self._guard:
            self.prompts.append(user)
        return _json.dumps({"reading": "read"})

    def by_span(self, marker):
        return next(p for p in self.prompts if marker in p)


_words = tuple(Word(float(i), float(i) + 0.5, "w%d" % i, None)
               for i in range(0, 40))
_spanner = _SpanAnalyzer(AnalysisConfig(model="m", context_window=200000))
_out = _spanner.read_spans(
    Transcription(words=_words, model="", elapsed_s=0.0),
    [{"idx": 5, "start": 0.0, "end": 10.0},
     {"idx": 6, "start": 100.0, "end": 110.0},     # nothing said here
     {"idx": 7, "start": 20.0, "end": 30.0}],
    ocr=[(1.0, "ON SCREEN EARLY"), (25.0, "ON SCREEN LATE")])
check("read_spans answers one span per span that HAS speech",
      [i.idx for i in _out.items], [5, 7])
check("a span with nothing said in it is skipped, not answered",
      len(_spanner.prompts), 2)
_first = _spanner.by_span('"span": "0-10s"')
_third = _spanner.by_span('"span": "20-30s"')
check("each call carries only its OWN span's words",
      ("w0" in _first and "w25" not in _first,
       "w25" in _third and "w0" not in _third),
      (True, True))
check("and only its own span's on-screen text",
      ("ON SCREEN EARLY" in _first, "ON SCREEN LATE" in _first),
      (True, False))
check("the recorded modalities name what the span actually had",
      [tuple(i.used) for i in _out.items],
      [("segments", "text"), ("segments", "text")])
_no_ocr = _SpanAnalyzer(AnalysisConfig(model="m", context_window=200000))
_bare = _no_ocr.read_spans(
    Transcription(words=_words, model="", elapsed_s=0.0),
    [{"idx": 0, "start": 0.0, "end": 10.0}])
check("a span read without on-screen text does not claim it",
      tuple(_bare.items[0].used), ("segments",))

check("who is on screen is ordered by how long they were there",
      render_seen([(0, 10, "Elias"), (5, 30, "Hana"),
                   (12, 14, "Elias"), (0, 1, "Dov")]),
      "Hana (25s), Elias (12s), Dov (1s)")

_vis = _SpanAnalyzer(AnalysisConfig(model="m", context_window=200000))
_vout = _vis.read_spans(
    Transcription(words=_words, model="", elapsed_s=0.0),
    [{"idx": 0, "start": 0.0, "end": 10.0},
     {"idx": 1, "start": 20.0, "end": 30.0}],
    seen=[(0.0, 8.0, "Elias"), (22.0, 28.0, "Hana")])
_p0 = _vis.by_span('"span": "0-10s"')
_p1 = _vis.by_span('"span": "20-30s"')
check("each span is told only who was on screen IN it",
      ("Elias" in _p0 and "Hana" not in _p0,
       "Hana" in _p1 and "Elias" not in _p1),
      (True, True))
check("and a span with someone visible records the face modality",
      [tuple(i.used) for i in _vout.items],
      [("segments", "face"), ("segments", "face")])

class _FlakyAnalyzer(HttpAnalyzer):
    """Fails a named span, not the nth call: spans run concurrently, so call
    order is not stable."""

    def __init__(self, config, fail_spans):
        super().__init__(config)
        self.fail_spans = fail_spans
        self._guard = _thr_mod.Lock()
        self.n = 0

    def _complete(self, system, user, schema):
        with self._guard:
            self.n += 1
        for marker in self.fail_spans:
            if marker in user:
                raise RuntimeError("analyzer endpoint answered 503")
        return _json.dumps({"reading": "read"})


_flaky = _FlakyAnalyzer(AnalysisConfig(model="m", context_window=200000),
                        fail_spans={'"span": "10-20s"'})
_partial = _flaky.read_spans(
    Transcription(words=_words, model="", elapsed_s=0.0),
    [{"idx": 0, "start": 0.0, "end": 10.0},
     {"idx": 1, "start": 10.0, "end": 20.0},
     {"idx": 2, "start": 20.0, "end": 30.0}])
check("one span's failure does not discard the spans already read",
      [i.idx for i in _partial.items], [0, 2])
check("and the span that would not read is reported, with a reason",
      (len(_partial.failed), _partial.failed[0][0],
       "503" in _partial.failed[0][1]),
      (1, 1, True))
_empty = _FlakyAnalyzer(AnalysisConfig(model="m", context_window=200000),
                        fail_spans=set())
_empty._complete = lambda s, u, sc: _json.dumps({"reading": "   "})
_none = _empty.read_spans(
    Transcription(words=_words, model="", elapsed_s=0.0),
    [{"idx": 0, "start": 0.0, "end": 10.0}])
check("an empty reading counts as unread, not as a reading",
      (len(_none.items), len(_none.failed)), (0, 1))

# `RemoteDisconnected` is neither an HTTP status nor a dead endpoint, so it
# needs its own retry path.
class _DropsThenAnswers(HttpAnalyzer):
    def __init__(self, config, drops):
        super().__init__(config)
        self.drops, self.calls = drops, 0

    def _open(self, req, timeout):
        self.calls += 1
        if self.calls <= self.drops:
            raise _http_client.RemoteDisconnected("closed without response")
        class _R:
            def read(self_inner): return _json.dumps(
                {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}).encode()
            def __enter__(self_inner): return self_inner
            def __exit__(self_inner, *a): return False
        return _R()


_drop = _DropsThenAnswers(AnalysisConfig(model="m", max_retries=3), drops=2)
_drop._sleep_patch = True
import unittest.mock as _mock  # noqa: E402
with _mock.patch("urllib.request.urlopen", _drop._open), \
     _mock.patch("time.sleep", lambda s: None):
    _got = _drop._post("http://x/y", {}, {})
check("a dropped connection is retried, not fatal on the first blip",
      (_drop.calls, isinstance(_got, dict)), (3, True))

_always = _DropsThenAnswers(AnalysisConfig(model="m", max_retries=3), drops=99)
with _mock.patch("urllib.request.urlopen", _always._open), \
     _mock.patch("time.sleep", lambda s: None):
    try:
        _always._post("http://x/y", {}, {})
        _drop_err = "accepted"
    except RuntimeError as e:
        _drop_err = str(e)
check("and it gives up after the configured attempts, saying so",
      (_always.calls, "dropped the connection" in _drop_err), (3, True))
check("backoff survives an error with no Retry-After to read",
      HttpAnalyzer._backoff(None, 2), 4.0)


class _ConcurrentAnalyzer(HttpAnalyzer):
    def __init__(self, config, delays):
        super().__init__(config)
        self.delays = delays
        self.live, self.peak, self.started = 0, 0, 0
        self.order = []
        self._guard = _thr_mod.Lock()

    def _complete(self, system, user, schema):
        # the sequence number must be taken under the lock, or concurrent
        # callers read the same value and the check itself is racy
        with self._guard:
            n = self.started
            self.started += 1
            self.live += 1
            self.peak = max(self.peak, self.live)
        # later calls finish FIRST, so completion order reverses input order
        _time_mod.sleep(self.delays[min(n, len(self.delays) - 1)])
        with self._guard:
            self.live -= 1
            self.order.append(n)
        return _json.dumps({"reading": "reading text"})


_spans4 = [{"idx": i, "start": i * 10.0, "end": i * 10.0 + 10.0}
           for i in range(4)]
_conc = _ConcurrentAnalyzer(
    AnalysisConfig(model="m", context_window=200000, concurrency=4),
    delays=[0.30, 0.20, 0.10, 0.01])
_res = _conc.read_spans(
    Transcription(words=_words, model="", elapsed_s=0.0), _spans4)
check("reading spans concurrently actually overlaps them",
      _conc.peak > 1, True)
check("and the answer is ordered by SPAN, not by who finished first",
      [i.idx for i in _res.items], [0, 1, 2, 3])

_serial = _ConcurrentAnalyzer(
    AnalysisConfig(model="m", context_window=200000, concurrency=1),
    delays=[0.01])
_sres = _serial.read_spans(
    Transcription(words=_words, model="", elapsed_s=0.0), _spans4)
check("concurrency=1 runs one at a time and answers the same shape",
      (_serial.peak, [i.idx for i in _sres.items]), (1, [0, 1, 2, 3]))


from promythium_engine.capabilities.analysis import MAX_ACTIVITIES, activity_schema, activity_system  # noqa: E402

_TAG_LABELS = [{"name": "argument", "definition": "A back-and-forth disagreement."},
               {"name": "serious", "definition": "A sincere discussion of something heavy."},
               {"name": "game", "definition": "A game played on the show."},
               {"name": "news", "definition": "A current event."},
               {"name": "music", "definition": "Singing."}]


class _TagAnalyzer(HttpAnalyzer):
    def __init__(self, config, answer, fail_on=()):
        super().__init__(config)
        self.answer, self.fail_on, self.calls = answer, fail_on, []
        self._guard = _thr_mod.Lock()

    def _complete(self, system, user, schema):
        with self._guard:
            self.calls.append((system, user, schema))
        for marker in self.fail_on:
            if marker in user:
                raise RuntimeError("analyzer endpoint answered 503")
        return _json.dumps(self.answer)


_tagger = _TagAnalyzer(AnalysisConfig(model="m", concurrency=3), {"activities": [
    {"activity": "music", "evidence": "they sing"},
    {"activity": "prank", "evidence": "not a label asked for"},
    {"activity": "argument", "evidence": "they argue"},
    {"activity": "music", "evidence": "a second time"},
    {"activity": "serious", "evidence": "grief"},
    {"activity": "game", "evidence": "a quiz"},
    {"activity": "news", "evidence": "a fifth label"}]}, fail_on=("BOOM",))
_tagged = _tagger.section_activities(
    [{"idx": 0, "text": "They sing and argue.", "ref": "r0"},
     {"idx": 1, "text": "BOOM goes the endpoint", "ref": "r1"},
     {"idx": 2, "text": "   ", "ref": "r2"}], _TAG_LABELS)
_tsys, _tuser, _tsch = next(c for c in _tagger.calls if "They sing" in c[1])
check("section_activities: the system prompt carries every label with its definition",
      [f"- {lab['name']}: {lab['definition']}" in _tsys for lab in _TAG_LABELS], [True] * 5)
check("section_activities: ...inside the measured frame, with the evidence rule after the labels",
      (_tsys.startswith("You label a stretch of a recorded show by WHAT IS HAPPENING"),
       _tsys.index("- music: Singing.") < _tsys.index("copied EXACTLY from the summary")),
      (True, True))
check("section_activities: the item is sent as the summary it is",
      _tuser, "Summary:\nThey sing and argue.")
check("section_activities: the answer's label is an enum of exactly the labels asked for, four at most",
      (_tsch["properties"]["activities"]["items"]["properties"]["activity"]["enum"],
       _tsch["properties"]["activities"].get("maxItems")),
      (["argument", "serious", "game", "news", "music"], 4))
check("section_activities: a label not asked for is dropped, a repeat counts once, and four is the most",
      [(t.activity, t.evidence) for t in _tagged.items[0].activities],
      [("music", "they sing"), ("argument", "they argue"), ("serious", "grief"), ("game", "a quiz")])
check("section_activities: the caller's keys come back untouched",
      [(i.idx, i.ref) for i in _tagged.items], [(0, "r0")])
check("section_activities: an item whose call failed, and one with nothing to label, are reported with why",
      sorted((i, "503" in why or why) for i, why in _tagged.failed),
      [(1, True), (2, "nothing to label")])
check("section_activities: blank text is never sent to the endpoint",
      sum(1 for c in _tagger.calls if c[1].strip() == "Summary:"), 0)
check("section_activities: MAX_ACTIVITIES is what the schema says",
      activity_schema(["a"])["properties"]["activities"].get("maxItems"), MAX_ACTIVITIES)
check("section_activities: a caller's own instruction replaces the frame and keeps the labels",
      activity_system(_TAG_LABELS[:1], "Label this.").split("\n")[:2],
      ["Label this.", "- argument: A back-and-forth disagreement."])
_tag_none = _TagAnalyzer(AnalysisConfig(model="m"), {"activities": []}).section_activities(
    [{"idx": 4, "text": "Nothing much happens."}], _TAG_LABELS)
check("section_activities: an item no label fits is an answer with no labels, not a failure",
      ([(i.idx, i.activities) for i in _tag_none.items], _tag_none.failed), ([(4, ())], ()))

# An account answer (402 balance, 429 daily cap) stops the pass: every later
# item would get the same answer, each a paid request. Concurrency 1, so
# "later" is an order.
class _BrokeAnalyzer(_TagAnalyzer):
    def __init__(self, config, answer, code):
        super().__init__(config, answer)
        self.code = code

    def _complete(self, system, user, schema):
        with self._guard:
            self.calls.append((system, user, schema))
        if "SECOND" in user:
            raise RuntimeError(
                "analyzer endpoint https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-3.8-flash:generateContent answered {self.code}: "
                f'{{"error": {{"code": {self.code}, "message": "Your prepayment c')
        return _json.dumps(self.answer)


for _code in (402, 429):
    _broke = _BrokeAnalyzer(AnalysisConfig(model="m", concurrency=1), {"activities": []}, _code)
    _bout = _broke.section_activities(
        [{"idx": 0, "text": "FIRST"}, {"idx": 1, "text": "SECOND"}, {"idx": 2, "text": "THIRD"}],
        _TAG_LABELS)
    check(f"section_activities: after a {_code} nothing more is sent, and each item says why",
          ([c[1] for c in _broke.calls], [i.idx for i in _bout.items],
           [(i, f"answered {_code}" in why, why.startswith("not sent: ")) for i, why in _bout.failed]),
          (["Summary:\nFIRST", "Summary:\nSECOND"], [0], [(1, True, False), (2, True, True)]))
_ok_after = _TagAnalyzer(AnalysisConfig(model="m", concurrency=1), {"activities": []},
                         fail_on=("SECOND",))
_oout = _ok_after.section_activities(
    [{"idx": 0, "text": "FIRST"}, {"idx": 1, "text": "SECOND"}, {"idx": 2, "text": "THIRD"}],
    _TAG_LABELS)
check("section_activities: an ordinary failure (503) stops nothing",
      (len(_ok_after.calls), [i.idx for i in _oout.items]), (3, [0, 2]))


from promythium_engine.capabilities.analysis import (SUMMARY_FRAME, parse_summary,  # noqa: E402
                                              summary_request, summary_schema,
                                              summary_system, summary_user)

_RC_ITEMS = [
    {"idx": 0, "ref": "50", "start": 0.0, "end": 754.0, "chapter": "Intro",
     "speakers": ["Elias", "Dov"], "text": "Elias opens (t=5). Dov and Elias argue about the rent (t=120)."},
    {"idx": 1, "ref": "51", "start": 754.0, "end": 1500.0, "chapter": None, "speakers": [],
     "text": "A caller tells a sad story about grief (t=800)."},
    {"idx": 2, "ref": "52", "start": 1500.0, "end": 1600.0, "text": "   "}]
_rc_sys, _rc_user, _rc_schema = summary_request(
    _RC_ITEMS[:2], "Summarise this episode.", {"title": "Ep 9", "date": "2026-04-17"}, 3, 6)
check("content_summary: the caller's instruction comes first, then the frame with the point bounds",
      (_rc_sys.startswith("Summarise this episode.\n\n"),
       _rc_sys.endswith(SUMMARY_FRAME.format(lo=3, hi=6)), "between 3 and 6" in _rc_sys),
      (True, True, True))
check("content_summary: the readings are numbered from 1, with clock and (t=N) times, chapter and who spoke",
      _rc_user.split("\n"),
      ["Title: Ep 9", "Published: 2026-04-17", "",
       "READING 1, 0:00:00 to 0:12:34 (t=0 to t=754)", "Chapter: Intro", "Spoke: Elias, Dov",
       "Elias opens (t=5). Dov and Elias argue about the rent (t=120).", "",
       "READING 2, 0:12:34 to 0:25:00 (t=754 to t=1500)",
       "A caller tells a sad story about grief (t=800)."])
check("content_summary: the schema asks for a line and between min and max points, each naming a reading",
      (_rc_schema["required"], _rc_schema["properties"]["points"]["minItems"],
       _rc_schema["properties"]["points"]["maxItems"],
       _rc_schema["properties"]["points"]["items"]["required"]),
      (["line", "points"], 3, 6, ["text", "reading", "evidence"]))
check("content_summary: bounds from configuration are held sane (strings, inverted, zero)",
      [(s["properties"]["points"]["minItems"], s["properties"]["points"]["maxItems"])
       for s in (summary_schema("2", "4"), summary_schema(5, 2), summary_schema(0, 0))],
      [(2, 4), (2, 5), (1, 1)])
check("content_summary: summary_system and summary_user are what summary_request returns",
      (summary_system("Summarise this episode.", 3, 6), summary_user(_RC_ITEMS[:2], {"title": "Ep 9", "date": "2026-04-17"})),
      (_rc_sys, _rc_user))


class _SummaryAnalyzer(HttpAnalyzer):
    def __init__(self, config, answer=None, raise_with=None):
        super().__init__(config)
        self.answer, self.raise_with, self.calls = answer, raise_with, []

    def _complete(self, system, user, schema):
        self.calls.append((system, user, schema))
        if self.raise_with:
            raise RuntimeError(self.raise_with)
        return _json.dumps(self.answer)


_rc_answer = {"line": "Dov and Elias fight over rent, and a caller grieves.", "points": [
    {"text": "They argue.", "reading": 1, "evidence": "argue about the rent"},
    {"text": "A caller.", "reading": 2, "evidence": "a sad story"},
    {"text": "Invented.", "reading": 7, "evidence": "no such reading"},
    {"text": "Four.", "reading": 1, "evidence": "Elias opens"}]}
_rca = _SummaryAnalyzer(AnalysisConfig(model="m"), _rc_answer)
_rco = _rca.content_summary(_RC_ITEMS, "Summarise this episode.", {"title": "Ep 9"}, 2, 3)
check("content_summary: ONE call, and a blank reading is never sent",
      (len(_rca.calls), "READING 3" in _rca.calls[0][1]), (1, False))
check("content_summary: each point carries the caller's keys for the reading its number names",
      [(p.text, p.idx, p.ref) for p in _rco.points],
      [("They argue.", 0, "50"), ("A caller.", 1, "51"), ("Invented.", -1, None)])
check("content_summary: a number naming no reading is kept with no ref, so the caller counts it; max_points is the most",
      (len(_rco.points), _rco.line, _rco.failed, _rco.model),
      (3, "Dov and Elias fight over rent, and a caller grieves.", (), "m"))
check("content_summary: parse_summary is what the call returns",
      parse_summary(_rc_answer, [i for i in _RC_ITEMS if i["text"].strip()], 3), (_rco.line, _rco.points))
_rc_noline = _SummaryAnalyzer(AnalysisConfig(model="m"), {"line": " ", "points": []}).content_summary(
    _RC_ITEMS, "Summary.")
check("content_summary: an answer with no line is a failure, not an empty summary",
      _rc_noline.failed, ("the answer has no line",))
_rc_empty = _SummaryAnalyzer(AnalysisConfig(model="m"), _rc_answer)
check("content_summary: nothing to summarise is said, and nothing is sent",
      (_rc_empty.content_summary([_RC_ITEMS[2]], "Summary.").failed, len(_rc_empty.calls)),
      (("nothing to summary",), 0))
# An account answer is one request: no repair call re-sends the prompt.
for _code in (402, 429):
    _rc_broke = _SummaryAnalyzer(AnalysisConfig(model="m"), raise_with=(
        "analyzer endpoint https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.8-flash:generateContent answered {_code}: "
        f'{{"error": {{"code": {_code}, "message": "Your prepayment c'))
    _rc_bout = _rc_broke.content_summary(_RC_ITEMS, "Summary.")
    check(f"content_summary: a {_code} is reported with the endpoint's words, after one request",
          (len(_rc_broke.calls), _rc_bout.points, len(_rc_bout.failed),
           f"answered {_code}" in _rc_bout.failed[0], _rc_bout.failed[0].startswith("RuntimeError: ")),
          (1, (), 1, True, True))


class _Endpoint(http.server.BaseHTTPRequestHandler):
    seen = []
    replies = []

    def do_POST(self):
        body = _json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Endpoint.seen.append((self.path, {k.lower(): v for k, v
                                           in self.headers.items()}, body))
        reply = _Endpoint.replies.pop(0)
        out = _json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
_threading.Thread(target=_srv.serve_forever, daemon=True).start()
_port = _srv.server_address[1]

_Endpoint.replies = [{"message": {"content": '{"summary": "s", "one_liner": "o"}'}}]
_ollama = OllamaAnalyzer(AnalysisConfig(
    model="qwen3:14b", base_url=f"http://127.0.0.1:{_port}",
    context_window=32768, max_output_tokens=512, seed=7))
_out = _ollama._ask("summarize", [("TRANSCRIPT", "hello there")],
                    BUILT_IN[0].schema)
_path, _hdrs, _body = _Endpoint.seen[-1]
check("ollama driver: native API with num_ctx -- the silent-truncation guard",
      (_path, _body["model"], _body["options"]),
      ("/api/chat", "qwen3:14b",
       {"temperature": 0.0, "seed": 7, "num_ctx": 32768, "num_predict": 512}))
check("ollama driver: schema rides the format field, parse succeeds",
      (_body["format"] == BUILT_IN[0].schema, _out),
      (True, {"summary": "s", "one_liner": "o"}))

os.environ["TEST_ANALYSIS_KEY"] = "sk-test"
_Endpoint.replies = [
    {"choices": [{"message": {"content": "not json at all"}}]},
    {"choices": [{"message": {"content": '{"ok": true}'}}]}]
_oa = OpenAICompatAnalyzer(AnalysisConfig(
    backend="openai", model="m", base_url=f"http://127.0.0.1:{_port}/v1",
    api_key_env="TEST_ANALYSIS_KEY"))
_out = _oa._ask("do", [("TRANSCRIPT", "x")], {"type": "object"})
_path, _hdrs, _body = _Endpoint.seen[-1]
check("openai driver: /chat/completions with response_format and the key "
      "from the NAMED env var",
      (_path, _body["response_format"]["type"],
       _hdrs.get("authorization")),
      ("/v1/chat/completions", "json_schema", "Bearer sk-test"))
check("invalid JSON gets exactly one constrained retry, then parses",
      (_out, len([s for s in _Endpoint.seen if s[0].endswith("completions")])),
      ({"ok": True}, 2))

from promythium_engine.capabilities.analysis import (GeminiAnalyzer,  # noqa: E402
                                              gemini_schema, gemini_text)

# The responseSchema dialect silently ignores unknown keywords: a `minimum`
# left in place reads as enforced and enforces nothing.
check("gemini schema translation: keeps the proto's own fields, drops what "
      "this dialect would silently ignore, rewrites oneOf to what the model "
      "actually does with it",
      gemini_schema({"type": "object", "$schema": "http://json-schema.org",
                     "additionalProperties": False,
                     "$defs": {"x": {"type": "string"}},
                     "properties": {
                         "subjects": {"type": "array", "items": {
                             "type": "object",
                             "properties": {
                                 "kind": {"type": "string",
                                          "enum": ["person"],
                                          "title": "kind of thing"},
                                 "note": {"type": "string",
                                          "minLength": 2,
                                          "pattern": "^[a-z]+$"},
                                 "n": {"type": "integer",
                                       "minimum": 0,
                                       "exclusiveMinimum": 0}},
                             "required": ["kind"],
                             "propertyOrdering": ["kind", "note"]}}},
                     "oneOf": [{"type": "object"}],
                     "required": ["subjects"]}),
      {"type": "object",
       "properties": {"subjects": {"type": "array", "items": {
           "type": "object",
           "properties": {"kind": {"type": "string", "enum": ["person"],
                                   "title": "kind of thing"},
                          "note": {"type": "string", "minLength": 2,
                                   "pattern": "^[a-z]+$"},
                          "n": {"type": "integer"}},
           "required": ["kind"],
           "propertyOrdering": ["kind", "note"]}}},
       "anyOf": [{"type": "object"}],
       "required": ["subjects"]})

check("gemini: a refused prompt names the reason AND the lever -- real "
      "transcripts trip the default filters",
      _raises(lambda: gemini_text({"promptFeedback": {"blockReason": "SAFETY"}}),
              "safety_threshold"))
check("gemini: a thinking model that ate its own output budget says so, "
      "and says the fix is less thinking rather than a bigger ceiling",
      _raises(lambda: gemini_text(
          {"candidates": [{"finishReason": "MAX_TOKENS",
                           "content": {"parts": []}}],
           "usageMetadata": {"thoughtsTokenCount": 2048}}),
              "2048 tokens thinking"))
# A reply cut off at the cap is half-written JSON, usually not empty. Passed
# through, it fails to parse and `_ask` re-sends the whole prompt for a repair.
check("gemini: a reply truncated at the cap is refused even though bytes came back",
      _raises(lambda: gemini_text(
          {"candidates": [{"finishReason": "MAX_TOKENS",
                           "content": {"parts": [{"text": '{"reading": "half a sen'}]}}]}),
              "ran out of output budget"))
check("gemini: ...and it says what was thrown away, so the cost is visible",
      _raises(lambda: gemini_text(
          {"candidates": [{"finishReason": "MAX_TOKENS",
                           "content": {"parts": [{"text": "x" * 1185}]}}]}),
              "1185 characters came back and were discarded"))
check("gemini: a terminal finishReason says a retry will not help",
      _raises(lambda: gemini_text(
          {"candidates": [{"finishReason": "RECITATION",
                           "content": {"parts": []}}]}),
              "will not pass on a retry"))
check("gemini: multi-part text is joined",
      gemini_text({"candidates": [{"content": {
          "parts": [{"text": '{"a":'}, {"text": ' 1}'}]}}]}),
      '{"a": 1}')

os.environ.pop("GEMINI_KEY_UNSET", None)
try:
    GeminiAnalyzer(AnalysisConfig(backend="gemini", model="m",
                                  api_key_env="GEMINI_KEY_UNSET")
                   )._complete("s", "u", {})
    check("gemini: a missing key names the env var, not a 400", "sent", "raises")
except RuntimeError as err:
    check("gemini: a missing key names the env var, not a 400",
          "GEMINI_KEY_UNSET" in str(err))

os.environ["TEST_GEMINI_KEY"] = "AIza-test"
_Endpoint.seen.clear()
_Endpoint.replies = [{"candidates": [{"content": {
    "parts": [{"text": '{"summary": "s", "one_liner": "o"}'}]}}]}]
_gem = GeminiAnalyzer(AnalysisConfig(
    backend="gemini", model="gemini-flash-test",
    base_url=f"http://127.0.0.1:{_port}/v1beta",
    api_key_env="TEST_GEMINI_KEY", max_output_tokens=777, temperature=0.0,
    seed=11, thinking="low", safety_threshold="BLOCK_ONLY_HIGH"))
_out = _gem._ask("summarize", [("TRANSCRIPT", "hello")], BUILT_IN[0].schema)
_path, _hdrs, _body = _Endpoint.seen[-1]
check("gemini: model id in the PATH as :generateContent, key in the header "
      "(never the query string, which lands in logs)",
      (_path, _hdrs.get("x-goog-api-key"), "key" in _path),
      ("/v1beta/models/gemini-flash-test:generateContent", "AIza-test", False))
check("gemini: system instruction and user turn in their own fields",
      (_body["systemInstruction"]["parts"][0]["text"].startswith("You analyze"),
       _body["contents"][0]["role"],
       _body["contents"][0]["parts"][0]["text"].startswith("summarize")),
      (True, "user", True))
check("gemini: generationConfig carries json mime, translated schema, seed, "
      "a STRING thinking value as a Gemini-3 thinkingLevel, and no temperature "
      "outside Gemini 2.x (#1525)",
      (_body["generationConfig"]["responseMimeType"],
       _body["generationConfig"]["maxOutputTokens"],
       _body["generationConfig"].get("temperature"),
       _body["generationConfig"]["seed"],
       _body["generationConfig"]["thinkingConfig"],
       _body["generationConfig"]["responseSchema"]
       == gemini_schema(BUILT_IN[0].schema)),
      ("application/json", 777, None, 11, {"thinkingLevel": "low"}, True))
check("gemini: safetySettings covers every harm category with one threshold",
      sorted((r["category"], r["threshold"]) for r in _body["safetySettings"]),
      [("HARM_CATEGORY_DANGEROUS_CONTENT", "BLOCK_ONLY_HIGH"),
       ("HARM_CATEGORY_HARASSMENT", "BLOCK_ONLY_HIGH"),
       ("HARM_CATEGORY_HATE_SPEECH", "BLOCK_ONLY_HIGH"),
       ("HARM_CATEGORY_SEXUALLY_EXPLICIT", "BLOCK_ONLY_HIGH")])

_Endpoint.replies = [{"candidates": [{"content": {"parts": [{"text": '{"activities": []}'}]}}]}]
_gem.section_activities([{"idx": 0, "text": "They argue."}], _TAG_LABELS[:1])
_path, _hdrs, _body = _Endpoint.seen[-1]
check("gemini: a section_activities request carries the same safetySettings",
      (_path.endswith(":generateContent"),
       sorted((r["category"], r["threshold"]) for r in _body.get("safetySettings") or ())),
      (True, [("HARM_CATEGORY_DANGEROUS_CONTENT", "BLOCK_ONLY_HIGH"),
              ("HARM_CATEGORY_HARASSMENT", "BLOCK_ONLY_HIGH"),
              ("HARM_CATEGORY_HATE_SPEECH", "BLOCK_ONLY_HIGH"),
              ("HARM_CATEGORY_SEXUALLY_EXPLICIT", "BLOCK_ONLY_HIGH")]))

_Endpoint.replies = [{"candidates": [{"content": {"parts": [{"text": _json.dumps(_rc_answer)}]}}]}]
_rc_entry = {"external_id": "vid9", "context": {"title": "Ep 9", "date": "2026-04-17"},
             "items": _RC_ITEMS[:2]}
_rc_conf = {"instruction": "Summarise this episode.", "min_points": 3, "max_points": 6, "min_kept": 2}
_rc_gem = _gem.content_summary(_rc_entry["items"], _rc_conf["instruction"], _rc_entry["context"], 3, 6)
_path, _hdrs, _body = _Endpoint.seen[-1]
check("gemini: a content_summary request carries the same safetySettings, and its answer is parsed",
      (_path.endswith(":generateContent"),
       sorted((r["category"], r["threshold"]) for r in _body.get("safetySettings") or ()),
       [p.ref for p in _rc_gem.points]),
      (True, [("HARM_CATEGORY_DANGEROUS_CONTENT", "BLOCK_ONLY_HIGH"),
              ("HARM_CATEGORY_HARASSMENT", "BLOCK_ONLY_HIGH"),
              ("HARM_CATEGORY_HATE_SPEECH", "BLOCK_ONLY_HIGH"),
              ("HARM_CATEGORY_SEXUALLY_EXPLICIT", "BLOCK_ONLY_HIGH")], ["50", "51", None, "50"]))

# The two thinking settings this API answers with a 400, refused up front.
_g25 = GeminiAnalyzer(AnalysisConfig(
    backend="gemini", model="gemini-2.5-flash", thinking="low",
    api_key_env="TEST_GEMINI_KEY"))
check("a thinkingLevel aimed at a 2.5 model is refused, naming the rule",
      _raises(lambda: _g25._complete("s", "u", {}), "thinkingBudget instead"))
_g3 = GeminiAnalyzer(AnalysisConfig(
    backend="gemini", model="gemini-3.7-flash", thinking=0,
    api_key_env="TEST_GEMINI_KEY"))
check("a thinkingBudget aimed at a 3.x model is refused, naming the levels",
      _raises(lambda: _g3._complete("s", "u", {}), "minimal, low"))
_g_off = GeminiAnalyzer(AnalysisConfig(
    backend="gemini", model="gemini-2.5-flash", thinking=0,
    api_key_env="TEST_GEMINI_KEY"))
check("an int budget on 2.5 becomes thinkingBudget",
      _g_off._thinking(), {"thinkingBudget": 0})
check("unset thinking sends no thinkingConfig at all -- the portable default",
      GeminiAnalyzer(AnalysisConfig(backend="gemini", model="gemini-3.7-flash",
                                    api_key_env="TEST_GEMINI_KEY"))._thinking(),
      None)
check("gemini: the parsed directive answer comes back", _out,
      {"summary": "s", "one_liner": "o"})

_Endpoint.replies = [{"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}]
_gem_default = GeminiAnalyzer(AnalysisConfig(
    backend="gemini", model="m", api_key_env="TEST_GEMINI_KEY"))
check("each backend supplies its own default endpoint, so switching backend "
      "is one line",
      (_gem_default.base_url,
       OllamaAnalyzer(AnalysisConfig(model="m")).base_url,
       OpenAICompatAnalyzer(AnalysisConfig(backend="openai",
                                           model="m")).base_url),
      ("https://generativelanguage.googleapis.com/v1beta",
       "http://127.0.0.1:11434", "http://127.0.0.1:8000/v1"))
_srv.shutdown()

class _Flaky(http.server.BaseHTTPRequestHandler):
    codes = []
    hits = 0

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        _Flaky.hits += 1
        code = _Flaky.codes.pop(0)
        if code == 200:
            out = _json.dumps({"message": {"content": "{}"}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        self.send_response(code)
        self.send_header("Retry-After", "0")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


_fsrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Flaky)
_threading.Thread(target=_fsrv.serve_forever, daemon=True).start()
_fport = _fsrv.server_address[1]

_Flaky.codes = [429, 503, 200]
_Flaky.hits = 0
_retry = OllamaAnalyzer(AnalysisConfig(
    model="m", base_url=f"http://127.0.0.1:{_fport}", max_retries=3))
check("a rate limit is waited out, not fatal (Retry-After honoured)",
      (_retry._complete("s", "u", {}), _Flaky.hits), ("{}", 3))

_Flaky.codes = [400, 200]
_Flaky.hits = 0
check("a 400 is NOT retried -- a schema the endpoint rejects is rejected "
      "identically forever",
      (_raises(lambda: _retry._complete("s", "u", {}), "400"), _Flaky.hits),
      (True, 1))
_fsrv.shutdown()


class _FakeAnalyzer:
    def __init__(self):
        self.asked = None

    def analyze(self, transcription, diarization=None, ocr=None, context=None):
        self.asked = (transcription is not None, diarization is not None,
                      context)
        return Analysis(results=(), model="fake", context_used=bool(context),
                        elapsed_s=0.1)


from promythium_engine import Analysis  # noqa: E402

_real_has_video = media_mod.has_video
media_mod.has_video = lambda p, ffprobe=None: False
try:
    ev = []
    Engine(overrides={"transcriber": _CapFake(_t), "diarizer": _CapFake(_d)}
           ).extract("/a.opus",
                     progress=lambda s, st: ev.append(f"{s}:{st}"))
    check("unconfigured analysis is shed from the DEFAULT plan",
          [e for e in ev if e.startswith("analysis")], [])

    _cfgd = EngineConfig.from_mapping({"analysis": {"model": "m"}})
    fake = _FakeAnalyzer()
    ev = []
    r = Engine(_cfgd, overrides={"transcriber": _CapFake(_t),
                                 "diarizer": _CapFake(_d),
                                 "analyzer": fake}).extract(
        "/a.opus", context={"speakers": {"SPEAKER_00": "Elias"}},
        progress=lambda s, st: ev.append(f"{s}:{st}"))
    check("analysis waits for its SOFT dependency when diarization is planned",
          ev.index("analysis:running") > ev.index("diarization:done"), True)
    check("analysis received transcript, diarization and the caller context",
          fake.asked, (True, True, {"speakers": {"SPEAKER_00": "Elias"}}))
    check("the analysis result rides the bundle", r.analysis.model, "fake")

    fake = _FakeAnalyzer()
    Engine(_cfgd, overrides={"transcriber": _CapFake(_t),
                             "analyzer": fake}).extract(
        "/a.opus", capabilities=("analysis",))
    check("an explicit transcript-only analysis never drags diarization in",
          fake.asked, (True, False, None))

    # port 9 (discard) refuses connections, never a live local ollama
    _dead = EngineConfig.from_mapping(
        {"analysis": {"model": "m", "base_url": "http://127.0.0.1:9"}})
    r = Engine(_dead, overrides={"transcriber": _CapFake(_t),
                                 "diarizer": _CapFake(_d)}).extract(
        "/a.opus", capabilities=("analysis",))
    check("a configured-but-unreachable analyzer fails as ITS error only",
          ("analysis" in r.errors and "endpoint" in r.errors["analysis"],
           r.transcription is not None),
          (True, True))

    # While work A sits in its analysis call, work B's transcription must take
    # the GPU lane. The barrier times out if the network lane held it.
    _bar3 = _threading.Barrier(2, timeout=10)
    _in_analysis = _threading.Event()

    class _MeetAnalyzer:
        def analyze(self, transcription, diarization=None, ocr=None,
                    context=None):
            _in_analysis.set()
            _bar3.wait()
            return Analysis(results=(), model="fake", context_used=False,
                            elapsed_s=0.1)

    class _PathAsr:
        def transcribe(self, path):
            if path == "/b.opus":
                _bar3.wait()
            return _t

    _shared = Engine(EngineConfig.from_mapping(
        {"analysis": {"model": "m"}, "runtime": {"devices": ["cuda:0"]}}),
        overrides={"transcriber": _PathAsr(), "analyzer": _MeetAnalyzer()})
    _first = {}
    _t1 = _threading.Thread(target=lambda: _first.update(r=_shared.extract(
        "/a.opus", capabilities=("analysis", "transcription"))))
    _t1.start()
    check("work A reached its analysis call", _in_analysis.wait(10), True)
    r2 = _shared.extract("/b.opus", capabilities=("transcription",))
    _t1.join(timeout=15)
    check("the network lane never blocks a GPU lane: work B transcribes "
          "while work A waits on its analysis endpoint",
          (_first["r"].errors, r2.errors,
           _first["r"].analysis is not None, r2.transcription is not None),
          ({}, {}, True, True))
finally:
    media_mod.has_video = _real_has_video

check("analysis results serialize to plain JSON for the HTTP surface",
      as_jsonable(Analysis(results=(), model="m", context_used=False,
                           elapsed_s=0.5)),
      {"results": [], "model": "m", "context_used": False, "elapsed_s": 0.5})


with tempfile.TemporaryDirectory() as _tmp:
    _fake = Path(_tmp) / "fake-ffmpeg"
    _fake.write_text(
        "#!/bin/sh\n"
        "if [ \"$FAKE_FFMPEG_FAIL\" = 1 ]; then\n"
        "  echo 'decode exploded' >&2; exit 3\n"
        "fi\n"
        "cat \"$FAKE_FFMPEG_DATA\"\n")
    _fake.chmod(0o755)
    _data = Path(_tmp) / "payload.f32"
    _samples = np.linspace(-1.0, 1.0, 4096).astype(np.float32)
    _data.write_bytes(_samples.tobytes())
    os.environ["FAKE_FFMPEG_DATA"] = str(_data)
    os.environ.pop("FAKE_FFMPEG_FAIL", None)

    _wav = media_mod.load_f32("/media/x.opus", 16000, ffmpeg=str(_fake))
    check("load_f32 streams the exact bytes ffmpeg emitted",
          (np.array_equal(_wav, _samples), _wav.dtype == np.float32),
          (True, True))
    check("and the array is WRITABLE -- torch.from_numpy refuses read-only "
          "memory, which is what dropping the old .copy() would have caused",
          _wav.flags.writeable, True)

    os.environ["FAKE_FFMPEG_FAIL"] = "1"
    import subprocess as _subprocess
    try:
        media_mod.load_f32("/media/x.opus", 16000, ffmpeg=str(_fake))
        check("a failing decode raises with ffmpeg's own words", "ok", "raises")
    except _subprocess.CalledProcessError as err:
        check("a failing decode raises with ffmpeg's own words",
              (err.returncode, b"decode exploded" in err.stderr), (3, True))
    os.environ.pop("FAKE_FFMPEG_FAIL", None)

    _short = media_mod.load_f32("/media/x.opus", 16000, dur=1.0,
                                max_bytes=10**9, ffmpeg=str(_fake))
    check("the decode guard still passes small requests through",
          len(_short), 4096)
    try:
        media_mod.load_f32("/media/x.opus", 16000, dur=99999.0, max_bytes=1000,
                           ffmpeg=str(_fake))
        check("the decode guard still refuses by name", "ok", "raises")
    except MemoryError as err:
        check("the decode guard still refuses by name",
              "max_decode_bytes" in str(err))
# iter_frames decodes ahead: frames are ~96KB so the 64KB OS pipe cannot hide
# readahead the queue did not do, and the producer must finish while the
# consumer holds only the first batch.
with tempfile.TemporaryDirectory() as _tmp:
    _done = Path(_tmp) / "DONE"
    _ffprobe = Path(_tmp) / "fake-ffprobe"
    _ffprobe.write_text("#!/bin/sh\necho 160x200\n")
    _ffprobe.chmod(0o755)
    _ffmpeg = Path(_tmp) / "fake-ffmpeg"
    _ffmpeg.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, os\n"
        "out = sys.stdout.buffer\n"
        "for i in range(96):\n"
        "    out.write(bytes([i]) * 96000)\n"
        "    out.flush()\n"
        f"open({str(_done)!r}, 'w').close()\n")
    _ffmpeg.chmod(0o755)

    _gen = media_mod.iter_frames("/v.mp4", fps=1.0, max_height=1080, batch=32,
                                 ffmpeg=str(_ffmpeg), ffprobe=str(_ffprobe))
    _ts0, _frames0 = next(_gen)
    _deadline = _t2.time() + 10
    while not _done.exists() and _t2.time() < _deadline:
        _t2.sleep(0.02)
    check("the decoder runs AHEAD of a stalled consumer -- it finished all 96 "
          "frames while only batch one was taken (the audited failure was "
          "zero frames of readahead here)",
          _done.exists(), True)

    _all = [(_ts0, _frames0)] + list(_gen)
    _values = [int(f[0, 0, 0]) for _, fs in _all for f in fs]
    _stamps = [t for ts, _ in _all for t in ts]
    check("readahead preserves every frame, in order, with its timestamp",
          (_values, _stamps[:3], len(_stamps)),
          (list(range(96)), [0.0, 1.0, 2.0], 96))

    _done.unlink()
    _gen = media_mod.iter_frames("/v.mp4", fps=1.0, max_height=1080, batch=32,
                                 ffmpeg=str(_ffmpeg), ffprobe=str(_ffprobe))
    next(_gen)
    _gen.close()
    check("an early-leaving consumer closes the generator cleanly", True)

_bar2 = _threading.Barrier(2, timeout=10)
_real_has_video = media_mod.has_video
_real_keyframes2 = media_mod.extract_keyframes
media_mod.has_video = lambda p, ffprobe=None: True


def _meet_keyframes(path, dest, interval_s=5.0, max_height=1080, quality=3,
                    ffmpeg="ffmpeg"):
    Path(dest).mkdir(parents=True, exist_ok=True)
    _bar2.wait()
    return []


media_mod.extract_keyframes = _meet_keyframes
try:
    with tempfile.TemporaryDirectory() as tmp:
        class _MeetAsr:
            def transcribe(self, path):
                _bar2.wait()
                return _t
        r = Engine(EngineConfig.from_mapping(
            {"runtime": {"devices": ["cuda:0"]}}),
            overrides={"transcriber": _MeetAsr()}).extract(
            "/v.mp4", capabilities=("transcription", "keyframes"),
            scratch=tmp)
        check("ffmpeg-bound work overlaps GPU work even on one GPU",
              (r.errors, r.transcription is not None,
               r.keyframes is not None),
              ({}, True, True))
finally:
    media_mod.has_video = _real_has_video
    media_mod.extract_keyframes = _real_keyframes2


def _events(engine, path, **kw):
    seen = []
    engine.extract(path, progress=lambda s, st: seen.append(f"{s}:{st}"), **kw)
    return seen


_real_has_video = media_mod.has_video
media_mod.has_video = lambda p, ffprobe=None: False
try:
    e = Engine(overrides={"transcriber": _CapFake(_t), "diarizer": _CapFake(_d)})
    check("the capabilities list is executed in the order given",
          _events(e, "/a.opus", capabilities=("diarization", "transcription")),
          ["diarization:running", "diarization:done",
           "transcription:running", "transcription:done"])

    e = Engine(EngineConfig.from_mapping(
        {"extraction": {"order": ["diarization"]}}),
        overrides={"transcriber": _CapFake(_t), "diarizer": _CapFake(_d)})
    check("extraction.order reorders the default without selecting",
          _events(e, "/a.opus"),
          ["diarization:running", "diarization:done",
           "transcription:running", "transcription:done"])
    check("order never selects: everything stays extractable",
          e.extraction_order(),
          ("diarization", "transcription", "keyframes", "faces",
           "face_vectors", "frame_vectors", "ocr", "analysis",
           "pages", "document_text"))
finally:
    media_mod.has_video = _real_has_video

check("a comma-separated order (the env form) normalizes and validates",
      EngineConfig.from_mapping(
          {"extraction": {"order": "ocr, transcription"}}).extraction.order,
      ("ocr", "transcription"))
try:
    EngineConfig.from_mapping({"extraction": {"order": "orc"}})
    check("a typo'd order refuses at construction", "accepted", "raises")
except ValueError as err:
    check("a typo'd order refuses at construction", "orc" in str(err))

_real_has_video = media_mod.has_video
_real_keyframes = media_mod.extract_keyframes
media_mod.has_video = lambda p, ffprobe=None: True
try:
    with tempfile.TemporaryDirectory() as tmp:
        def _fake_keyframes(path, dest, interval_s=5.0, max_height=1080,
                            quality=3, ffmpeg="ffmpeg"):
            dest = Path(dest)
            dest.mkdir(parents=True, exist_ok=True)
            for i in (1, 2):
                cv2.imwrite(str(dest / f"{i:06d}.jpg"), _crop)
            return sorted(dest.glob("*.jpg"))
        media_mod.extract_keyframes = _fake_keyframes

        class _OcrFake:
            def read(self, paths):
                return OcrResult(pages=tuple(OcrPage(("two", "words"))
                                             for _ in list(paths)),
                                 model="m", elapsed_s=0.1)

        e = Engine(overrides={"ocr_reader": _OcrFake()})
        check("a dependency is hoisted to where it is first needed, once",
              _events(e, "/v.mp4", capabilities=("ocr", "keyframes"),
                      scratch=tmp),
              ["keyframes:running", "keyframes:done", "ocr:running", "ocr:done"])
finally:
    media_mod.has_video = _real_has_video
    media_mod.extract_keyframes = _real_keyframes

_real_has_video = media_mod.has_video
media_mod.has_video = lambda p, ffprobe=None: True
try:
    try:
        Engine().extract("/media/ep.mp4", capabilities=("ocr",))
        check("vision without a scratch refuses up front", "ran", "raises")
    except ValueError as err:
        check("vision without a scratch refuses up front",
              "scratch" in str(err))
    try:
        Engine().extract("/media/ep.mp4", capabilities=("transcriptions",))
        check("an unknown capability name refuses up front", "ran", "raises")
    except ValueError as err:
        check("an unknown capability name refuses up front",
              "transcriptions" in str(err))
finally:
    media_mod.has_video = _real_has_video


media_mod.has_video = lambda p, ffprobe=None: False
try:
    handed = []
    r = Engine(overrides={"transcriber": _CapFake(_t), "diarizer": _CapFake(_d)}
               ).extract("/a.opus",
                         on_result=lambda name, out: handed.append((name, out)))
    check("every capability is handed over as it lands",
          [n for n, _ in handed], ["transcription", "diarization"])
    check("what is handed over IS the result, not a copy of the status",
          (handed[0][1] is r.transcription, handed[1][1] is r.diarization),
          (True, True))

    # Deliveries are serialised: capabilities finish on different lane threads
    # and a host may write to a single-writer database.
    import threading as _threading
    import time as _clock

    # A barrier, not two fast fakes: without it the check passes with the
    # lock removed, because the deliveries rarely race.
    _gate = _threading.Barrier(2)

    class _Synced(_CapFake):
        def _go(self):
            _gate.wait(5)
            return super()._go()

    overlaps = []
    inside = []
    _guard = _threading.Lock()

    def _slow(name, out):
        with _guard:
            overlaps.append(len(inside))
            inside.append(name)
        _clock.sleep(0.05)
        with _guard:
            inside.remove(name)

    # _two_lanes, not ["cpu", "cpu"]: same-named lanes serialise and the
    # barrier would deadlock.
    r = Engine(_two_lanes,
               overrides={"transcriber": _Synced(_t), "diarizer": _Synced(_d)}
               ).extract("/a.opus", on_result=_slow)
    # r.errors is asserted too: a raising callback is recorded, not surfaced.
    check("deliveries never overlap, even across lanes",
          (overlaps, r.errors), ([0, 0], {}))

    def _angry(name, out):
        raise RuntimeError("disk full")

    r = Engine(overrides={"transcriber": _CapFake(_t), "diarizer": _CapFake(_d)}
               ).extract("/a.opus", on_result=_angry)
    check("a callback that raises is recorded, not fatal",
          (sorted(r.errors), r.transcription is not None),
          (["diarization:on_result", "transcription:on_result"], True))
    check("and the capability itself still counts as timed",
          sorted(r.timings), ["diarization", "transcription"])
finally:
    media_mod.has_video = _real_has_video


import dataclasses  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from promythium_engine.server.app import create_app  # noqa: E402
from promythium_engine.server.jobs import Job as _Job  # noqa: E402


class _ServerEngine(Engine):
    def extract(self, path, capabilities=None, scratch=None, progress=None,
                context=None, on_result=None):
        if progress:
            progress("transcription", "done")
        if on_result:
            on_result("transcription", _t)
            # the parts file has to exist while the job runs, not just after
            _seen_parts.append(
                sorted(pth.name for pth in
                       (Path(scratch) / "parts").glob("*.json")))
        return promythium_engine.ExtractionResult(
            media=path, transcription=_t, timings={"transcription": 0.1})


_seen_parts = []

with tempfile.TemporaryDirectory() as _tgtmp:
    _tg_client = TestClient(create_app(_ServerEngine(), scratch_root=Path(_tgtmp) / "tg"),
                            raise_server_exceptions=False)
    check("section_activities route: an engine with no analysis model refuses, it does not answer empty",
          _tg_client.post("/api/section_activities", json={
              "items": [{"idx": 0, "text": "x"}],
              "labels": [{"name": "a", "definition": "b"}]}).status_code, 409)
    check("content_summary route: an engine with no analysis model refuses, it does not answer empty",
          _tg_client.post("/api/content_summary", json={
              "items": _RC_ITEMS[:2], "instruction": "Summary."}).status_code, 409)
    _rc_client = TestClient(create_app(
        _ServerEngine(EngineConfig(analysis=AnalysisConfig(model="m")),
                      overrides={"analyzer": _SummaryAnalyzer(AnalysisConfig(model="m"), _rc_answer)}),
        scratch_root=Path(_tgtmp) / "rc"), raise_server_exceptions=False)
    check("content_summary route: no instruction is refused: what a summary says is the caller's",
          _rc_client.post("/api/content_summary", json={
              "items": _RC_ITEMS[:2], "instruction": "  "}).status_code, 422)
    check("content_summary route: no reading with text is refused",
          _rc_client.post("/api/content_summary", json={
              "items": [_RC_ITEMS[2]], "instruction": "Summary."}).status_code, 422)
    _rc_route = _rc_client.post("/api/content_summary", json={
        "items": _RC_ITEMS[:2], "instruction": "Summary.", "context": {"title": "Ep 9"},
        "min_points": 2, "max_points": 3})
    check("content_summary route: the summary comes back as plain data, the points with the caller's refs",
          (_rc_route.status_code, _rc_route.json().get("line"),
           [p["ref"] for p in _rc_route.json().get("points") or []]),
          (200, _rc_answer["line"], ["50", "51", None]))
    check("moment_traits route: an engine with no analysis model refuses",
          _tg_client.post("/api/moment_traits", json={
              "items": [{"idx": 0, "text": "x"}],
              "traits": [{"slug": "d", "name": "D", "definition": "x"}]}).status_code, 409)

    from promythium_engine.types import MomentTraits

    class _TraitAnalyzer:
        seen = []
        media = []

        def moment_traits(self, items, traits, instruction=None, medium=None):
            _TraitAnalyzer.seen = [list(i["frames"]) for i in items]
            _TraitAnalyzer.media.append(medium)
            return MomentTraits(items=(), model="m", elapsed_s=0.0)

    _jpg = Path(_tgtmp) / "f.jpg"
    _jpg.write_bytes(b"x")
    (Path(_tgtmp) / "secret.txt").write_text("not a frame")
    _mt_client = TestClient(create_app(
        _ServerEngine(EngineConfig(analysis=AnalysisConfig(model="m")),
                      overrides={"analyzer": _TraitAnalyzer()}),
        scratch_root=Path(_tgtmp) / "mt"), raise_server_exceptions=False)
    check("moment_traits route: no trait with a definition is refused",
          _mt_client.post("/api/moment_traits", json={
              "items": [{"idx": 0, "text": "x"}],
              "traits": [{"slug": "d", "name": "D", "definition": " "}]}).status_code, 422)
    _mt = _mt_client.post("/api/moment_traits", json={
        "items": [{"idx": 0, "text": "x", "frames": [str(_jpg), str(Path(_tgtmp) / "secret.txt"),
                                                     str(Path(_tgtmp) / "gone.jpg")]}],
        "traits": [{"slug": "d", "name": "D", "definition": "x"}]})
    check("moment_traits route: only existing JPEG paths reach the analyzer",
          (_mt.status_code, _TraitAnalyzer.seen), (200, [[str(_jpg)]]))
    _TraitAnalyzer.media.clear()
    _doc = _mt_client.post("/api/moment_traits", json={
        "items": [{"idx": 0, "text": "[p=1] x"}], "medium": "document",
        "traits": [{"slug": "d", "name": "D", "definition": "x"}]})
    _odd = _mt_client.post("/api/moment_traits", json={
        "items": [{"idx": 0, "text": "x"}], "medium": "painting",
        "traits": [{"slug": "d", "name": "D", "definition": "x"}]})
    check("moment_traits route: what the items are reaches the analyzer; an unknown medium is refused",
          (_doc.status_code, _TraitAnalyzer.media, _odd.status_code), (200, ["document"], 422))

    from promythium_engine.capabilities.analysis import (AUDIO_TRAIT_INSTRUCTION, DOCUMENT_TRAIT_INSTRUCTION,
                                                         MOMENT_TRAIT_INSTRUCTION, moment_trait_system)
    _tr = [{"slug": "d", "name": "D", "definition": "x"}]
    check("the frame follows the medium: a video's stretches by default, a document's pages, the caller's own above both",
          (moment_trait_system(_tr).startswith(MOMENT_TRAIT_INSTRUCTION),
           moment_trait_system(_tr, medium="document").startswith(DOCUMENT_TRAIT_INSTRUCTION),
           moment_trait_system(_tr, "Mine.", "document").startswith("Mine."),
           _raises(lambda: moment_trait_system(_tr, medium="painting"), "unknown medium")),
          (True, True, True, True))
    check("a recording's stretches are judged on their words, and told there is no picture",
          (moment_trait_system(_tr, medium="audio").startswith(AUDIO_TRAIT_INSTRUCTION),
           "frame" in AUDIO_TRAIT_INSTRUCTION.lower(), "no picture" in AUDIO_TRAIT_INSTRUCTION),
          (True, False, True))


with tempfile.TemporaryDirectory() as tmp:
    media_file = Path(tmp) / "ep.opus"
    media_file.write_bytes(b"x")
    app = create_app(_ServerEngine(), scratch_root=Path(tmp) / "ws",
                     token="secret")
    client = TestClient(app)
    AUTH = {"X-Engine-Token": "secret"}

    check("healthz answers", client.get("/healthz").json(), {"ok": True})
    caps = client.get("/api/capabilities", headers=AUTH).json()
    check("capabilities reports the extractable vocabulary",
          caps["extractable"],
          ["transcription", "diarization", "keyframes", "faces",
           "face_vectors", "frame_vectors", "ocr", "analysis",
           "pages", "document_text"])

    check("capabilities advertises jobs in flight", caps["concurrency"], 1)

    # A default that looked like a revision would answer the question wrongly.
    check("an unstamped engine says so rather than inventing a revision",
          caps["revision"], "unknown")
    _stamped = os.environ.get("PROMYTHIUM_ENGINE_REVISION")
    os.environ["PROMYTHIUM_ENGINE_REVISION"] = "abc1234"
    try:
        check("and a stamped one reports what it was built from",
              TestClient(create_app(engine=_ServerEngine(), scratch_root=Path(tmp) / "rev",
                                    token="secret")
                         ).get("/api/capabilities", headers=AUTH).json()["revision"],
              "abc1234")
        os.environ["PROMYTHIUM_ENGINE_REVISION"] = ""
        check("an empty stamp is unknown, not empty",
              TestClient(create_app(engine=_ServerEngine(), scratch_root=Path(tmp) / "rev",
                                    token="secret")
                         ).get("/api/capabilities", headers=AUTH).json()["revision"],
              "unknown")
    finally:
        if _stamped is None:
            os.environ.pop("PROMYTHIUM_ENGINE_REVISION", None)
        else:
            os.environ["PROMYTHIUM_ENGINE_REVISION"] = _stamped

    # A cold engine answers without resolving lanes: `_devices()` imports torch
    # and takes a CUDA context.
    check("a cold engine reports no lane count", caps["lanes"], None)
    _warm = _ServerEngine()
    _warm._devices()
    check("and a count, not a device list, once resolved",
          isinstance(_warm.describe()["lanes"], int), True)
    check("which is at least one", _warm.describe()["lanes"] >= 1, True)
    _busy = TestClient(create_app(_ServerEngine(), concurrency=3,
                                  scratch_root=Path(tmp) / "ws3",
                                  token="secret"))
    check("a busier engine advertises more",
          _busy.get("/api/capabilities", headers=AUTH).json()["concurrency"], 3)

    check("a mutating route without the token is refused",
          client.post("/api/extract", json={"path": str(media_file)}).status_code,
          401)

    check("reads are refused without the token too",
          [client.get(p).status_code for p in
           ("/api/capabilities", "/api/jobs", "/api/jobs/x", "/api/jobs/x/result")],
          [401, 401, 401, 401])
    check("healthz stays open -- a container healthcheck carries no secret",
          client.get("/healthz").status_code, 200)
    _ungated = sorted(
        r.path for r in app.routes
        if getattr(r, "path", "").startswith("/api")
        and not any(getattr(d.dependency, "__name__", "") == "require_token"
                    for d in getattr(r, "dependencies", []))) 
    check("every /api route carries the token dependency", _ungated, [])
    # structural: gzip is not observable on a small body
    check("responses are compressed",
          "GZipMiddleware" in [m.cls.__name__ for m in app.user_middleware], True)
    check("a job for a file that does not exist is refused, not queued",
          client.post("/api/extract", json={"path": str(media_file) + ".nope"},
                      headers={"X-Engine-Token": "secret"}).status_code,
          422)

    resp = client.post("/api/extract", json={"path": str(media_file)},
                       headers={"X-Engine-Token": "secret"})
    check("a valid job is accepted asynchronously", resp.status_code, 202)
    job_id = resp.json()["job_id"]

    import time as _time
    for _ in range(100):
        status = client.get(f"/api/jobs/{job_id}", headers=AUTH).json()
        if status["status"] in ("done", "failed"):
            break
        _time.sleep(0.05)
    check("the job finishes and reports per-capability progress",
          (status["status"], status["progress"]),
          ("done", {"transcription": "done"}))
    result = client.get(f"/api/jobs/{job_id}/result", headers=AUTH).json()
    check("the result is plain JSON, model identity included",
          result["result"]["transcription"]["model"], "m")
    check("the scratch holds the atomically-published result.json",
          (Path(tmp) / "ws" / job_id / "result.json").exists(), True)
    check("no half-written staging file survives",
          list((Path(tmp) / "ws" / job_id).glob(".*.tmp")), [])

    check("a capability is spilled to parts/ while the job is still running",
          _seen_parts, [["transcription.json"]])
    check("and the parts are cleared once the whole bundle supersedes them",
          (Path(tmp) / "ws" / job_id / "parts").exists(), False)

    status = client.get(f"/api/jobs/{job_id}", headers=AUTH).json()
    check("the summary names where the result went, not the result",
          ("result_path" in status, "result" in status), (True, False))
    check("the Job row has no field to hold a bundle in",
          "result" in {f.name for f in dataclasses.fields(_Job)}, False)

    app2 = create_app(_ServerEngine(), scratch_root=Path(tmp) / "ws2",
                      keep_finished=1)
    c2 = TestClient(app2)
    # three, not two: _trim runs on submit
    ids = []
    for _ in range(3):
        ids.append(c2.post("/api/extract",
                           json={"path": str(media_file)}).json()["job_id"])
        for _ in range(100):
            if c2.get(f"/api/jobs/{ids[-1]}").status_code == 404:
                break            # already evicted by the next submission
            if c2.get(f"/api/jobs/{ids[-1]}").json()["status"] == "done":
                break
            _time.sleep(0.05)
    check("the first job is evicted from a one-deep history",
          c2.get(f"/api/jobs/{ids[0]}").status_code, 404)
    check("but its result is still fetchable from the scratch",
          c2.get(f"/api/jobs/{ids[0]}/result").json()
          ["result"]["transcription"]["model"], "m")

    # No check for the JOB_ID guard, deliberately: every id it rejects is
    # already a 404 without it, so such a check could not fail.
    check("an unknown but well-formed id is a 404, not a 500",
          client.get(f"/api/jobs/{'0' * 32}/result", headers=AUTH).status_code, 404)

class _Hook(http.server.BaseHTTPRequestHandler):
    seen = []
    status = 200

    def do_POST(self):
        _Hook.seen.append(_json.loads(
            self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(_Hook.status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


_hook_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hook)
_threading.Thread(target=_hook_srv.serve_forever, daemon=True).start()
_hook_port = _hook_srv.server_address[1]

with tempfile.TemporaryDirectory() as tmp:
    media_file = Path(tmp) / "ep.opus"
    media_file.write_bytes(b"x")
    app = create_app(_ServerEngine(), scratch_root=Path(tmp) / "ws")
    client = TestClient(app)

    check("a callback_url that is not http(s) is refused at submit",
          client.post("/api/extract",
                      json={"path": str(media_file),
                            "callback_url": "file:///etc/passwd"}).status_code,
          422)

    job_id = client.post("/api/extract", json={
        "path": str(media_file),
        "callback_url": f"http://127.0.0.1:{_hook_port}/done",
    }).json()["job_id"]
    for _ in range(100):
        if _Hook.seen:
            break
        _time.sleep(0.05)
    check("the callback fires once the job is finished",
          [(p["id"] == job_id, p["status"]) for p in _Hook.seen],
          [(True, "done")])
    check("it carries where the result IS, not the result",
          ("result_path" in _Hook.seen[0], "result" in _Hook.seen[0]),
          (True, False))
    check("the callback_url is never echoed by the job summary",
          "callback_url" in client.get(f"/api/jobs/{job_id}").json(), False)
    for _ in range(100):
        if "callback_status" in client.get(f"/api/jobs/{job_id}").json():
            break
        _time.sleep(0.05)
    check("and the delivery outcome is recorded",
          client.get(f"/api/jobs/{job_id}").json()["callback_status"], "200")

    dead = client.post("/api/extract", json={
        "path": str(media_file),
        "callback_url": "http://127.0.0.1:1/nowhere",
    }).json()["job_id"]
    for _ in range(200):
        st = client.get(f"/api/jobs/{dead}").json()
        if st["status"] == "done" and "callback_status" in st:
            break
        _time.sleep(0.05)
    check("an unreachable callback leaves the job done and says why",
          (st["status"], st["callback_status"].split(":")[0]),
          ("done", "URLError"))

_hook_srv.shutdown()


# Round-tripped over a fully populated result: a field the decoder dropped
# would otherwise compare equal when both sides are None.
_full = promythium_engine.ExtractionResult(
    media="/a.mp4",
    transcription=Transcription(
        words=(Word(0.5, 1.25, "hey", 0.91), Word(1.3, 1.6, "dov", 0.88)),
        model="large-v3", elapsed_s=1.5),
    diarization=Diarization(
        turns=(SpeechTurn(0.0, 2.0, "SPEAKER_00", np.arange(4, dtype=np.float32)),
               SpeechTurn(2.0, 4.0, "SPEAKER_01", None)),
        pipeline="pyannote/x", embedder="ecapa", elapsed_s=2.5),
    face_tracking=FaceTracking(
        tracks=(FaceTrack(
            start=1.0, end=3.0, face_box=(1, 2, 3, 4), body_box=(5, 6, 7, 8),
            trajectory=((1.0, 1, 2, 3, 4), (2.0, 5, 6, 7, 8)),
            score_median=0.77, frames=9,
            crops=(TrackCrop(quality=0.6, time=1.5,
                             image=np.zeros((2, 2, 3), np.uint8)),)),),
        frame_width=1920, frame_height=1080, frames_seen=12, sample_fps=1.0,
        model="scrfd", elapsed_s=3.5),
    face_vectors=FaceVectors(
        vectors=np.arange(6, dtype=np.float32).reshape(2, 3),
        labels=(0, 1), model="arcface", elapsed_s=4.5, tracks=(0, 1)),
    keyframes=KeyframeSample(directory="/ws/frames", files=("000001.jpg",),
                             interval_s=5.0, elapsed_s=5.5),
    frame_vectors=ImageVectors(vectors=np.arange(4, dtype=np.float32).reshape(1, 4),
                              model="siglip2", elapsed_s=6.5),
    ocr=OcrResult(pages=(OcrPage(words=("PUT", "THAT", "ON", "SCREEN")),),
                  model="doctr", elapsed_s=7.5),
    analysis=Analysis(results=(DirectiveResult(name="summary", data={"a": [1, 2]},
                                              model="gemma", elapsed_s=8.5),),
                      model="gemma", context_used=True, elapsed_s=9.5),
    pages=promythium_engine.types.PageSample(
        directory="/ws/pages", files=("000001.jpg",), sizes=((612.0, 792.0),),
        elapsed_s=10.5),
    document_text=promythium_engine.types.DocumentText(
        text="Hello there", passages=(promythium_engine.types.Passage(
            start=0, end=11, page=1, boxes=((0.1, 0.2, 0.3, 0.25),)),),
        pages=(promythium_engine.types.TextPage(
            n=1, start=0, end=11, width=612.0, height=792.0, ocr=True),),
        model="text layer", elapsed_s=11.5),
    timings={"transcription": 1.5}, errors={"ocr": "boom"})

def _thin(obj, path="ExtractionResult"):
    out = []
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if v is None or (isinstance(v, (tuple, dict, str)) and not v):
            out.append(f"{path}.{f.name}")
        elif dataclasses.is_dataclass(v):
            out.extend(_thin(v, f"{path}.{f.name}"))
        elif isinstance(v, tuple) and v and dataclasses.is_dataclass(v[0]):
            out.extend(_thin(v[0], f"{path}.{f.name}[0]"))
    return out


check("the round-trip fixture leaves no field empty",
      [p for p in _thin(_full)
       # the one deliberate hole: a turn too short to embed has no vector
       if p != "ExtractionResult.diarization.turns[0].vector"], [])


def _same(a, b, path="result"):
    """Field-by-field, because == on a dataclass holding an ndarray raises."""
    bad = []
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not (isinstance(y, np.ndarray) and np.array_equal(x, y)
                    and y.dtype == np.float32):
                bad.append(f"{path}.{f.name}")
        elif dataclasses.is_dataclass(x) and x is not None:
            bad.extend(_same(x, y, f"{path}.{f.name}"))
        elif isinstance(x, tuple) and x and dataclasses.is_dataclass(x[0]):
            if len(x) != len(y):
                bad.append(f"{path}.{f.name} length")
            else:
                for i, (xi, yi) in enumerate(zip(x, y)):
                    bad.extend(_same(xi, yi, f"{path}.{f.name}[{i}]"))
        elif x != y:
            bad.append(f"{path}.{f.name}: {x!r} != {y!r}")
    return bad


_wire = _json.loads(_json.dumps(as_jsonable(_full)))
_back = promythium_engine.from_jsonable(_wire)
check("a result survives the trip through JSON",
      _same(_full, _back,), ["result.face_tracking.tracks[0].crops[0].image"])
check("crop pixels come back None, because they were never sent",
      _back.face_tracking.tracks[0].crops[0].image, None)
check("a vector that was None stays None",
      _back.diarization.turns[1].vector, None)
check("tuples come back as tuples, not lists",
      (type(_back.transcription.words), type(_back.face_tracking.tracks[0].face_box)),
      (tuple, tuple))
check("a payload missing a required field refuses",
      _raises(lambda: promythium_engine.from_jsonable(
          {k: v for k, v in _wire.items() if k != "media"}), "media is missing"),
      True)

# EngineClient against the real app on a real socket: a TestClient shim would
# skip the wire, which is what the class is for.
import socket  # noqa: E402

import uvicorn  # noqa: E402

from promythium_engine import EngineClient, EngineError  # noqa: E402


class _WireEngine(Engine):
    """The payload carries words and a vector, so the decode is exercised."""

    def extract(self, path, capabilities=None, scratch=None, progress=None,
                context=None, on_result=None):
        if progress:
            progress("transcription", "done")
        return promythium_engine.ExtractionResult(
            media=path,
            transcription=Transcription(
                words=(Word(0.5, 1.25, "hey", 0.91),), model="m",
                elapsed_s=0.1),
            diarization=Diarization(
                turns=(SpeechTurn(0.0, 2.0, "SPEAKER_00",
                                  np.arange(4, dtype=np.float32)),),
                pipeline="p", embedder="e", elapsed_s=0.2),
            timings={"transcription": 0.1})


with tempfile.TemporaryDirectory() as tmp:
    media_file = Path(tmp) / "ep.opus"
    media_file.write_bytes(b"x")
    _srv_app = create_app(_WireEngine(), scratch_root=Path(tmp) / "ws",
                          token="s3cret")
    _sock = socket.socket()
    _sock.bind(("127.0.0.1", 0))
    _port = _sock.getsockname()[1]
    _server = uvicorn.Server(uvicorn.Config(_srv_app, log_level="error"))
    _th = _threading.Thread(
        target=lambda: _server.run(sockets=[_sock]), daemon=True)
    _th.start()
    for _ in range(200):
        if _server.started:
            break
        _time.sleep(0.05)
    check("the engine server came up on a socket", _server.started, True)

    _base = f"http://127.0.0.1:{_port}"
    client = EngineClient(_base, token="s3cret", poll_s=0.05)

    check("capabilities over the wire",
          client.capabilities()["extractable"][0], "transcription")

    _seen = []
    _out = client.extract(str(media_file), capabilities=("transcription",),
                          progress=lambda s, st: _seen.append(f"{s}:{st}"))
    check("extract submits, polls, fetches and DECODES",
          (type(_out).__name__, _out.transcription.words[0].token,
           list(_out.diarization.turns[0].vector),
           _out.diarization.turns[0].vector.dtype),
          ("ExtractionResult", "hey", [0.0, 1.0, 2.0, 3.0],
           np.dtype("float32")))
    check("progress crossed the wire as (stage, state) pairs",
          "transcription:done" in _seen, True)

    check("embed_texts computes remotely",
          client.embed_texts(["a", "b"]).vectors.shape[0], 2)
    check("encode_query returns a float32 vector",
          client.encode_query("a tweet on screen").dtype, np.dtype("float32"))

    _wrong = EngineClient(_base, token="nope", poll_s=0.05, max_retries=1)
    check("a bad token is refused with its status",
          _raises(lambda: _wrong.capabilities(), "401"), True)
    check("and a missing file is refused at submit, not silently queued",
          _raises(lambda: client.submit(str(media_file) + ".nope"), "422"), True)

    _server.should_exit = True
    _th.join(timeout=10)


check("as_jsonable counts crop pixels instead of shipping them",
      as_jsonable(TrackCrop(quality=1.0, time=2.0,
                            image=np.zeros((2, 2, 3), np.uint8))),
      {"quality": 1.0, "time": 2.0})


# A recorder rather than the engine app: what is under test is what leaves on
# the wire.
import http.server  # noqa: E402

_seen_headers = []
_seen_bodies = []


class _Recorder(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        _seen_bodies.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0))))
        body = b'{"items": [], "model": "m", "elapsed_s": 0.0}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        _seen_headers.append(self.headers)
        body = b'{"extractable": ["transcription"]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_a):
        pass


_rec = http.server.HTTPServer(("127.0.0.1", 0), _Recorder)
_threading.Thread(target=_rec.serve_forever, daemon=True).start()
_rec_base = f"http://127.0.0.1:{_rec.server_address[1]}"

EngineClient(_rec_base, token="t", access_id="cid", access_secret="csec",
             access_headers=("X-Gate-Id", "X-Gate-Secret")).capabilities()
_h = _seen_headers[-1]
check("the access id goes on the wire, in the header the gate reads",
      _h.get("X-Gate-Id"), "cid")
check("the access secret goes on the wire",
      _h.get("X-Gate-Secret"), "csec")
try:
    EngineClient(_rec_base, access_id="cid", access_secret="csec")
    _unnamed = None
except ValueError as e:
    _unnamed = str(e)
check("an access token with no header names to send it in is refused",
      "access_headers" in (_unnamed or ""), True)
check("and the engine token still goes with it",
      _h.get("X-Engine-Token"), "t")

# urllib's default User-Agent is banned outright by Cloudflare's Browser
# Integrity Check (403, error 1010). Asserted as a shape, since the version
# comes from the environment.
check("the client names itself, and says which build it is",
      ((_h.get("User-Agent") or "").startswith("promythium-engine-client/"),
       (_h.get("User-Agent") or "").split("/")[-1] == engine_client.VERSION,
       bool(engine_client.VERSION)),
      (True, True, True))
check("and never leaves it to urllib",
      "urllib" in (_h.get("User-Agent") or "").lower(), False)

EngineClient(_rec_base, token="t").moment_traits([{"idx": 0, "text": "x"}], [{"slug": "d", "name": "D", "definition": "x"}],
                                                medium="document")
EngineClient(_rec_base, token="t").moment_traits([{"idx": 0, "text": "x"}], [{"slug": "d", "name": "D", "definition": "x"}])
check("the client says what the items are when told, and nothing when not",
      [b.get("medium", "absent") for b in _seen_bodies[-2:]], ["document", "absent"])

_seen_headers.clear()
EngineClient(_rec_base, token="t").capabilities()
check("no access headers on an engine that has no service token",
      [k for k in _seen_headers[-1] if k.lower().startswith("x-gate")], [])


# A hostile engine chooses the size of what it sends; an unbounded read is a
# remote OOM.
class _Flood(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        chunk = b"A" * (1 << 20)
        total = 40 << 20                                  # 40 MB
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(total))
        self.end_headers()
        sent = 0
        try:
            while sent < total:
                self.wfile.write(chunk)
                sent += len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass                                          # the cap hung up: intended

    def log_message(self, *_a):
        pass


_flood = http.server.HTTPServer(("127.0.0.1", 0), _Flood)
_threading.Thread(target=_flood.serve_forever, daemon=True).start()
_flood_base = f"http://127.0.0.1:{_flood.server_address[1]}"

_capped = EngineClient(_flood_base, token="t", max_retries=1,
                       max_response_bytes=1 << 20)        # 1 MB cap vs 40 MB flood
try:
    _capped.embed_texts(["hi"])
    _flood_verdict = "accepted"
except EngineError:
    _flood_verdict = "refused"
except Exception as _e:                                    # noqa: BLE001
    _flood_verdict = type(_e).__name__
check("a response over the cap is refused, not buffered", _flood_verdict, "refused")

class _AtLimit(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        body = b'{"model": "m", "vectors": [[0.5]]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_a):
        pass


_ok = http.server.HTTPServer(("127.0.0.1", 0), _AtLimit)
_threading.Thread(target=_ok.serve_forever, daemon=True).start()
_small = EngineClient(f"http://127.0.0.1:{_ok.server_address[1]}", token="t",
                      max_retries=1, max_response_bytes=1 << 20)
check("a response under the cap passes",
      float(_small.embed_texts(["hi"]).vectors[0][0]), 0.5)


def _built(**kw):
    """Half-wired Access is a 403 that reads like a bad engine token, so it is
    refused at construction."""
    try:
        EngineClient(_rec_base, **kw)
        return "built"
    except ValueError:
        return "refused"


check("an access id with no secret is refused",
      _built(access_id="cid"), "refused")
check("a secret with no id is refused",
      _built(access_secret="csec"), "refused")
check("the pair is accepted",
      _built(access_id="cid", access_secret="csec", access_headers=("X-Gate-Id", "X-Gate-Secret")), "built")

import os as _os  # noqa: E402

from promythium_engine.server.app import reap  # noqa: E402

_JOB_A = "a" * 32
_JOB_B = "b" * 32


def _ws(*, age_s, with_result=True, name=_JOB_A, extra=None):
    """A scratch holding one job directory of a given age."""
    root = Path(tempfile.mkdtemp())
    job = root / name
    job.mkdir()
    if with_result:
        target = job / "result.json"
        target.write_text('{"media": "x"}')
    else:
        (job / "parts").mkdir()
        target = job
    stamp = _time.time() - age_s
    _os.utime(target, (stamp, stamp))
    if extra:
        (root / extra).mkdir()
        _os.utime(root / extra, (stamp, stamp))
    return root, job


_root, _job = _ws(age_s=3600)
check("an expired result is reclaimed", reap(_root, ttl_s=60), 1)
check("and its directory is gone", _job.exists(), False)

_root, _job = _ws(age_s=5)
check("a fresh result is left alone", reap(_root, ttl_s=60), 0)
check("and is still fetchable", (_job / "result.json").is_file(), True)

_root, _job = _ws(age_s=10 ** 7)
check("ttl 0 reclaims nothing", reap(_root, ttl_s=0), 0)
check("however ancient", _job.exists(), True)

_root, _job = _ws(age_s=10 ** 7, with_result=False)
check("a job with no result is never reaped", reap(_root, ttl_s=60), 0)
check("its scratch survives", _job.exists(), True)

# The sibling needs an aged result.json of its own, or the result rule spares
# it and the shape guard goes untested.
_root, _job = _ws(age_s=10 ** 7)
_other = _root / "models"
_other.mkdir()
(_other / "result.json").write_text("{}")
_os.utime(_other / "result.json", (_time.time() - 10 ** 7,) * 2)
check("only job directories are candidates", reap(_root, ttl_s=60), 1)
check("a sibling that is not a job id survives", _other.exists(), True)
check("with its own file intact", (_other / "result.json").is_file(), True)

# The wiring, not just the sweep: the checks above never build an app with a ttl.
_before = {t.name for t in _threading.enumerate()}
with tempfile.TemporaryDirectory() as _tmp:
    create_app(_ServerEngine(), scratch_root=Path(_tmp) / "ws1",
               token="secret", result_ttl_s=1.0)
    check("a ttl starts a reaper",
          any("reaper" in t.name and t.is_alive()
              for t in _threading.enumerate()), True)
with tempfile.TemporaryDirectory() as _tmp:
    _n = len([t for t in _threading.enumerate() if "reaper" in t.name])
    create_app(_ServerEngine(), scratch_root=Path(_tmp) / "ws2",
               token="secret")
    check("no ttl starts none",
          len([t for t in _threading.enumerate() if "reaper" in t.name]), _n)

# An unreadable path stands in, deterministically, for a result that vanishes
# between exists() and the read.
with tempfile.TemporaryDirectory() as _tmp:
    _r = Path(_tmp) / "ws"
    (_r / _JOB_B / "result.json").mkdir(parents=True)   # exists, cannot be read
    _c = TestClient(create_app(_ServerEngine(), scratch_root=_r,
                               token="secret"))
    check("a result that cannot be read is a 404, not a 500",
          _c.get(f"/api/jobs/{_JOB_B}/result", headers=AUTH).status_code, 404)

# served straight off the filesystem, so a fabricated result needs no job
for _evict, _second in ((True, 404), (False, 200)):
    with tempfile.TemporaryDirectory() as _tmp:
        _r = Path(_tmp) / "ws"
        (_r / _JOB_B).mkdir(parents=True)
        (_r / _JOB_B / "result.json").write_text('{"media": "x"}')
        _c = TestClient(create_app(_ServerEngine(), scratch_root=_r,
                                   token="secret", evict_on_collect=_evict))
        _first = _c.get(f"/api/jobs/{_JOB_B}/result", headers=AUTH)
        check(f"evict_on_collect={_evict}: the result is served",
              _first.status_code, 200)
        check(f"evict_on_collect={_evict}: fetching again",
              _c.get(f"/api/jobs/{_JOB_B}/result", headers=AUTH).status_code,
              _second)

# One model load at a time: the constructors are replaced by counters slow
# enough for a second thread to arrive.
import threading as _threading  # noqa: E402


def _races(make_embedder, module_names, threads=8):
    """-> how many times the library constructor was called. One is right."""
    calls: dict = {}
    lock = _threading.Lock()

    def counter(which):
        # per constructor: counted together, a correct load (model plus
        # processor) reads 2, like two threads each loading once
        def construct(*a, **k):
            with lock:
                calls[which] = calls.get(which, 0) + 1
            time.sleep(0.05)        # wide enough for the others to arrive
            return types.SimpleNamespace(
                eval=lambda: types.SimpleNamespace(to=lambda *a, **k: None,
                                                   cuda=lambda: None),
                to=lambda *a, **k: None, cuda=lambda: None)
        return construct

    saved = {n: sys.modules.get(n) for n in module_names}
    try:
        for n, attrs in module_names.items():
            mod = types.ModuleType(n)
            for attr in attrs:
                setattr(mod, attr,
                        types.SimpleNamespace(from_pretrained=counter(attr)))
            if n == "torch":
                mod.cuda = types.SimpleNamespace(is_available=lambda: False)
            sys.modules[n] = mod
        emb = make_embedder()
        errs = []

        def go():
            try:
                emb._load()
            except Exception as exc:          # noqa: BLE001
                errs.append(repr(exc))

        ts = [_threading.Thread(target=go) for _ in range(threads)]
        for t in ts: t.start()
        for t in ts: t.join()
        return dict(calls), errs
    finally:
        for n, was in saved.items():
            if was is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = was


from promythium_engine.capabilities.visual import SiglipEmbedder as _Siglip  # noqa: E402

_n, _errs = _races(lambda: _Siglip(),
                   {"torch": (), "transformers": ("AutoModel", "AutoProcessor")})
check("visual: eight threads load the model once, not eight times",
      (_n, _errs), ({"AutoModel": 1, "AutoProcessor": 1}, []))


# Documents.
# Real pypdfium2 over PDFs written here byte by byte, so a box is checked
# against where the text was put, in points.
from promythium_engine import documents as docs_mod  # noqa: E402
from promythium_engine.types import DocumentText as _DocText  # noqa: E402
from promythium_engine.types import as_jsonable as _jsonable  # noqa: E402
from promythium_engine.types import decode as _decode_as  # noqa: E402


def _pdf(pages, rotate=0):
    """pages: per page, (x, y, size, text) in points, origin bottom-left, on
    612x792. None is a scan: a picture over the page and no text layer."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 "
            "/ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1 >>\n"
            "stream\n\x80\nendstream"]
    kids = []
    for lines in pages:
        stream = ("q 612 0 0 792 0 0 cm /Im1 Do Q\n" if lines is None else
                  "".join(f"BT /F1 {sz} Tf {x} {y} Td ({t}) Tj ET\n"
                          for x, y, sz, t in lines))
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}endstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Rotate {rotate} /Resources << /Font << /F1 3 0 R >> "
                    f"/XObject << /Im1 4 0 R >> >> "
                    f"/Contents {len(objs)} 0 R >>")
        kids.append(len(objs))
    objs[1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] "
               f"/Count {len(kids)} >>")
    out, offs = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += (f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
            + "".join(f"{o:010d} 00000 n \n" for o in offs)
            + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
              f"startxref\n{xref}\n%%EOF\n")
    return out.encode("latin-1")


_TWO_PAGES = [[(72, 700, 12, "First line"), (72, 686, 12, "a run on"),
               (72, 600, 12, "A new passage")],
              [(100, 400, 20, "Page two")]]


class _LinesFake:
    """OCR that answers each page it is shown with three lines, a gap
    before the third."""
    def __init__(self):
        self.seen = []

    def read(self, paths):
        raise AssertionError("a document is read by read_lines, never read")

    def read_lines(self, paths):
        paths = [Path(p) for p in paths]
        self.seen.extend(paths)
        return [[("scanned words", (0.1, 0.2, 0.5, 0.25)),
                 ("more of them", (0.1, 0.26, 0.4, 0.31)),
                 ("after a gap", (0.1, 0.4, 0.4, 0.45))] for _ in paths]


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    pdf = tmp / "two.pdf"
    pdf.write_bytes(_pdf(_TWO_PAGES))
    check("a whole PDF says its page count", docs_mod.verify_pdf(pdf), 2)
    # cut while a later part (an update, a big picture) was still arriving:
    # pdfium opens this and counts both pages
    cut = tmp / "cut.pdf"
    cut.write_bytes(pdf.read_bytes() + b"9 0 obj\n<< /Length 50000 >>\nstream\n"
                    + b"x" * 3000)
    check("a PDF cut short is refused, though pdfium would open what is left",
          docs_mod.verify_pdf(cut), None)
    junk = tmp / "junk.pdf"
    junk.write_bytes(b"%PDF-1.4\nnot a pdf at all\n%%EOF\n")
    check("bytes that only look like a PDF are refused", docs_mod.verify_pdf(junk), None)

    r = Engine().extract(str(pdf), capabilities=("document_text",))
    d = r.document_text
    check("the text layer: lines kept, passages and pages a blank line apart",
          d.text, "First line\na run on\n\nA new passage\n\nPage two")
    check("each passage's offsets point at its own words",
          [(d.text[p.start:p.end], p.page) for p in d.passages],
          [("First line\na run on", 1), ("A new passage", 1), ("Page two", 2)])
    check("each page is a range of the text, in points, read from its own layer",
          [(pg.n, d.text[pg.start:pg.end][:5], pg.width, pg.height, pg.ocr)
           for pg in d.pages],
          [(1, "First", 612.0, 792.0, False), (2, "Page ", 612.0, 792.0, False)])
    x0, y0, x1, y1 = d.passages[1].boxes[0]
    # 12pt Helvetica set at (72, 600): capitals rise under 9pt above the
    # baseline and the p and g of "passage" drop under 3pt below it
    base = 1 - 600 / 792
    check("a box is where the text was set, as fractions of the page, y down",
          (round(x0, 2), base - 9 / 792 < y0 < base < y1 < base + 3 / 792,
           x1 < 0.4), (0.12, True, True))
    check("one box per line of a passage", len(d.passages[0].boxes), 2)
    check("no OCR on a page with text of its own, however short", d.model, "text layer")
    blank = tmp / "blank.pdf"
    blank.write_bytes(_pdf([[(72, 700, 12, "Some words")], []]))
    check("no OCR on an empty page with no picture: there is nothing to read",
          Engine(overrides={"ocr_reader": _LinesFake()}).extract(
              str(blank), capabilities=("document_text",)).document_text.pages[1].ocr,
          False)
    check("a result decodes back to the same text and positions",
          _decode_as(_jsonable(d), _DocText), d)

    rot = tmp / "rot.pdf"
    rot.write_bytes(_pdf([[(72, 700, 40, "HI")]], rotate=90))
    import pypdfium2 as _pdfium  # noqa: E402
    _rotdoc = _pdfium.PdfDocument(str(rot))
    _ink = _rotdoc[0].render(scale=0.5).to_numpy()
    _rotdoc.close()
    _ys, _xs = np.where(_ink[..., :3].min(axis=2) < 128)
    _H, _W = _ink.shape[:2]
    _rb = Engine().extract(str(rot), capabilities=("document_text",)
                           ).document_text.passages[0].boxes[0]
    check("a turned page's box lies over its ink as the page is shown",
          (_rb[0] <= _xs.min() / _W + 0.01, _rb[2] >= _xs.max() / _W - 0.01,
           _rb[1] <= _ys.min() / _H + 0.01, _rb[3] >= _ys.max() / _H - 0.01,
           _rb[2] - _rb[0] < 0.1),
          (True, True, True, True, True))

    out = tmp / "job"
    r = Engine(EngineConfig.from_mapping({"documents": {"max_height": 400}})
               ).extract(str(pdf), capabilities=("pages",), scratch=out)
    check("pages: one picture per page, named by its number",
          (r.pages.files, sorted(p.name for p in (out / "pages").iterdir())),
          (("000001.jpg", "000002.jpg"), ["000001.jpg", "000002.jpg"]))
    _img = cv2.imread(str(out / "pages" / "000001.jpg"))
    check("a page picture is max_height tall, the page's own shape",
          (_img.shape[0], abs(_img.shape[1] / _img.shape[0] - 612 / 792) < 0.01,
           r.pages.sizes[0]),
          (400, True, (612.0, 792.0)))
    check("pages without a scratch refuses up front",
          _raises(lambda: Engine().extract(str(pdf), capabilities=("pages",)),
                  "scratch"))

    scan = tmp / "scan.pdf"
    scan.write_bytes(_pdf([[(72, 700, 12, "Typed text on the first page")], None]))
    fake = _LinesFake()
    e = Engine(overrides={"ocr_reader": fake})
    r = e.extract(str(scan), capabilities=("pages", "document_text"),
                  scratch=tmp / "scanjob")
    d = r.document_text
    check("a page with no text of its own is read by OCR, and only that page",
          ([p.name for p in fake.seen], [pg.ocr for pg in d.pages]),
          (["000002.jpg"], [False, True]))
    check("OCR reads the picture pages already made, not a second render",
          fake.seen[0].parent, tmp / "scanjob" / "pages")
    check("OCR lines become passages by the gaps between them, boxes kept",
          [(d.text[p.start:p.end], p.page, p.boxes) for p in d.passages][1:],
          [("scanned words\nmore of them", 2,
            ((0.1, 0.2, 0.5, 0.25), (0.1, 0.26, 0.4, 0.31))),
           ("after a gap", 2, ((0.1, 0.4, 0.4, 0.45),))])
    check("the result says OCR was used", "+" in d.model, True)
    fake2 = _LinesFake()
    r = Engine(overrides={"ocr_reader": fake2}).extract(
        str(scan), capabilities=("document_text",))
    check("without pages in the plan, the scanned page alone is rendered for OCR",
          ([p.name for p in fake2.seen], r.document_text.pages[1].ocr),
          (["000002.jpg"], True))
    off = Engine(EngineConfig.from_mapping({"documents": {"ocr": False}}),
                 overrides={"ocr_reader": _LinesFake()}).extract(
        str(scan), capabilities=("document_text",)).document_text
    check("with OCR off a scanned page stays empty, and says it was not read",
          (off.pages[1].ocr, off.text[off.pages[1].start:off.pages[1].end]),
          (False, ""))

    txt = tmp / "notes.md"
    txt.write_bytes("﻿# Title\r\n\r\nOne line\r\nand another\r\n\r\n\r\nLast\r\n".encode())
    d = Engine().extract(str(txt), capabilities=("document_text",)).document_text
    check("a text file: line ends made plain, a byte-order mark dropped",
          d.text, "# Title\n\nOne line\nand another\n\n\nLast\n")
    check("a text file's passages split on blank lines, with no page",
          [(d.text[p.start:p.end], p.page, p.boxes) for p in d.passages],
          [("# Title", None, ()), ("One line\nand another", None, ()),
           ("Last", None, ())])
    check("a text file has no pages", d.pages, ())
    bad = tmp / "latin.txt"
    bad.write_bytes("caf\xe9".encode("latin-1"))
    r = Engine().extract(str(bad), capabilities=("document_text",))
    check("a text file that is not UTF-8 is refused, not guessed at",
          (r.document_text, "UnicodeDecodeError" in r.errors.get("document_text", "")),
          (None, True))
    r = Engine().extract(str(txt), capabilities=("pages",), scratch=tmp / "t")
    check("pages over a text file is that capability's error, by name",
          "neither a PDF nor a picture" in r.errors.get("pages", ""), True)

    seen_plan = []
    e = Engine(overrides={"ocr_reader": _LinesFake()})
    e.extract(str(pdf), scratch=tmp / "plan",
              progress=lambda name, state: seen_plan.append(name))
    check("a PDF with no capabilities named gets pages and its text, nothing else",
          sorted(set(seen_plan)), ["document_text", "pages"])
    seen_plan.clear()
    e.extract(str(txt), progress=lambda name, state: seen_plan.append(name))
    check("a text file with no capabilities named gets its text alone",
          sorted(set(seen_plan)), ["document_text"])

    # images (#23): a picture is a document of one pictured page
    _pic = np.full((300, 200, 3), 255, np.uint8)
    _pic[20:60, 10:190] = 0
    wide = tmp / "wide.jpg"
    cv2.imwrite(str(wide), _pic)
    # the same picture stored sideways: an EXIF orientation of 6 (shown turned a
    # quarter clockwise), written by hand since CI has no PIL
    _tiff = (b"II*\x00" + (8).to_bytes(4, "little") + (1).to_bytes(2, "little")
             + (0x0112).to_bytes(2, "little") + (3).to_bytes(2, "little") + (1).to_bytes(4, "little")
             + (6).to_bytes(2, "little") + b"\x00\x00" + (0).to_bytes(4, "little"))
    _app1 = b"Exif\x00\x00" + _tiff
    turned = tmp / "turned.jpg"
    _raw = wide.read_bytes()
    turned.write_bytes(_raw[:2] + b"\xff\xe1" + (len(_app1) + 2).to_bytes(2, "big") + _app1 + _raw[2:])
    png = tmp / "named-wrong.jpg"
    png.write_bytes(cv2.imencode(".png", _pic)[1].tobytes())
    webp = tmp / "pic.webp"
    cv2.imwrite(str(webp), _pic)
    cut_jpg = tmp / "cut.jpg"
    cut_jpg.write_bytes(wide.read_bytes()[:-400])
    fake_jpg = tmp / "fake.jpg"
    fake_jpg.write_bytes(b"\xff\xd8\xff\xe0 not a picture \xff\xd9")
    check("a picture is known by its bytes, not its name",
          [docs_mod.is_image(x) for x in (wide, png, webp, txt, pdf)], [True, True, True, False, False])
    check("whole, by its bytes alone: a cut picture is not, nor is a PDF",
          [docs_mod.whole_image(x) for x in (wide, png, webp, cut_jpg, pdf)], [True, True, True, False, False])
    check("a whole picture says its size as shown, upright; a cut one or one that only looks like one is refused",
          [docs_mod.verify_image(x) for x in (wide, turned, png, webp, cut_jpg, fake_jpg)],
          [(200, 300), (300, 200), (200, 300), (200, 300), None, None])
    out = tmp / "imgjob"
    r = Engine(EngineConfig.from_mapping({"documents": {"max_height": 100}})
               ).extract(str(turned), capabilities=("pages",), scratch=out)
    _shown = cv2.imread(str(out / "pages" / "000001.jpg"))
    check("pages on a picture: one page, upright, max_height tall, its size in pixels",
          (r.pages.files, _shown.shape[:2], r.pages.sizes), (("000001.jpg",), (100, 150), ((300.0, 200.0),)))
    check("...turned as its orientation says: the black band near the top now runs down near the right",
          (bool(_shown[5:95, 123:137].mean() < 128), bool(_shown[:, :15].mean() > 128)), (True, True))
    r = Engine(EngineConfig.from_mapping({"documents": {"max_height": 2200}})
               ).extract(str(wide), capabilities=("pages",), scratch=tmp / "small")
    check("a small picture is never enlarged", cv2.imread(str(tmp / "small" / "pages" / "000001.jpg")).shape[:2], (300, 200))
    fake = _LinesFake()
    r = Engine(overrides={"ocr_reader": fake}).extract(str(wide), capabilities=("pages", "document_text"),
                                                         scratch=tmp / "imgtext")
    d = r.document_text
    check("a picture's text is read by OCR from the page already made, as passages with their boxes",
          ([p.name for p in fake.seen], fake.seen[0].parent, [(d.text[p.start:p.end], p.page) for p in d.passages],
           [(pg.n, pg.width, pg.height, pg.ocr) for pg in d.pages], "+" in d.model),
          (["000001.jpg"], tmp / "imgtext" / "pages", [("scanned words\nmore of them", 1), ("after a gap", 1)],
           [(1, 200.0, 300.0, True)], True))
    r = Engine(overrides={"ocr_reader": _LinesFake()}).extract(
        str(wide), capabilities=("document_text",), scratch=tmp / "jobs" / "textonly")
    check("a picture's text asked for alone, in a scratch directory nobody made yet",
          (len(r.document_text.passages) if r.document_text else None, dict(r.errors)), (2, {}))
    off = Engine(EngineConfig.from_mapping({"documents": {"ocr": False}}),
                 overrides={"ocr_reader": _LinesFake()}).extract(str(wide), capabilities=("document_text",)).document_text
    check("with OCR off a picture has no passages, and says nothing read it", (off.passages, off.model), ((), "none"))
    seen_plan.clear()
    Engine(overrides={"ocr_reader": _LinesFake()}).extract(str(wide), scratch=tmp / "imgplan",
                                                           progress=lambda name, state: seen_plan.append(name))
    check("a picture with no capabilities named gets its page and its text, nothing else",
          sorted(set(seen_plan)), ["document_text", "pages"])

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
