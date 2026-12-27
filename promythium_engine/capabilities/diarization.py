"""Who spoke when, plus one voice embedding per turn.

Turns carry per-media labels (SPEAKER_00...) that are NOT consistent across
media: linking them into identities is the host's job.

pyannote 4.x points:
  - v4 demands torchcodec to read files; passing a waveform dict sidesteps it
    and reuses one decode for both diarization and embedding
  - `exclusive_speaker_diarization` has no overlapping turns, which is what
    the word->speaker lookup assumes
"""
import os
import time

import numpy as np

from .. import media
from ..config import DiarizationConfig, MediaConfig
from ..types import Diarization, SpeechTurn

SR = 16000


def _embed_turn(enc, device, wav, start_s, end_s, cap):
    """Embed the middle `cap` seconds of a turn. L2-normalised float32."""
    import torch
    dur = end_s - start_s
    if dur > cap:
        start_s += (dur - cap) / 2
        dur = cap
    chunk = wav[int(start_s * SR):int((start_s + dur) * SR)]
    if len(chunk) < int(0.5 * SR):
        return None
    t = torch.from_numpy(chunk).unsqueeze(0).to(device)
    with torch.inference_mode():
        emb = enc.encode_batch(t).squeeze().cpu().numpy().astype(np.float32)
    return emb / (np.linalg.norm(emb) + 1e-9)


class PyannoteDiarizer:
    def __init__(self, config: DiarizationConfig | None = None,
                 media_config: MediaConfig | None = None):
        self.config = config or DiarizationConfig()
        self.media = media_config or MediaConfig()
        self._pipe = None
        self._embedder = None

    def _token(self) -> str:
        c = self.config
        token = c.hf_token or os.environ.get(c.hf_token_env)
        if not token:
            raise RuntimeError(
                f"no {c.hf_token_env}. Put it in .env or export it.")
        return token

    def _pipeline(self):
        if self._pipe is None:
            from pyannote.audio import Pipeline
            c = self.config
            token = self._token()
            try:                                    # pyannote >= 4.0
                pipe = Pipeline.from_pretrained(c.pipeline, token=token)
            except TypeError:                       # pyannote 3.x
                pipe = Pipeline.from_pretrained(c.pipeline, use_auth_token=token)
            if pipe is None:
                raise RuntimeError(
                    f"{c.pipeline} returned None -- accept the model terms on "
                    f"HuggingFace and check the token")
            if c.clustering_threshold is not None:
                tuned = pipe.parameters(instantiated=True)
                tuned["clustering"]["threshold"] = float(c.clustering_threshold)
                pipe.instantiate(tuned)
            try:
                import torch
                if c.device:
                    pipe.to(torch.device(c.device))
                elif torch.cuda.is_available():
                    pipe.to(torch.device("cuda"))
            except Exception:
                pass
            self._pipe = pipe
        return self._pipe

    def _ecapa(self):
        if self._embedder is None:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:
                from speechbrain.pretrained import EncoderClassifier
            import torch
            c = self.config
            # "cuda:0", not "cuda": speechbrain splits the string on ":"
            device = c.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            if device == "cuda":
                device = "cuda:0"
            enc = EncoderClassifier.from_hparams(
                source=c.embedder, savedir=c.embedder_cache,
                run_opts={"device": device})
            self._embedder = (enc, device)
        return self._embedder

    def diarize(self, path: str) -> Diarization:
        import torch
        pipe = self._pipeline()
        enc, device = self._ecapa()
        c = self.config

        # pyannote's fix_reproducibility() turns both TF32 flags off,
        # process-wide, on every pipeline call and never restores them, which
        # slows every later conv model to strict fp32. Restore them at the END
        # so the ECAPA loop still runs flags-off and voice vectors stay
        # byte-identical.
        tf32 = (torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32)
        try:
            return self._diarize(path, pipe, enc, device, c, torch)
        finally:
            (torch.backends.cuda.matmul.allow_tf32,
             torch.backends.cudnn.allow_tf32) = tf32

    def _diarize(self, path, pipe, enc, device, c, torch) -> Diarization:
        t0 = time.time()
        # Guarded: the one capability that holds a whole decoded media in RAM;
        # failing with a reason beats an OOM kill.
        wav = media.load_f32(path, SR, max_bytes=self.media.max_decode_bytes,
                             ffmpeg=self.media.ffmpeg, ffprobe=self.media.ffprobe)
        ann = pipe({"waveform": torch.from_numpy(wav).unsqueeze(0),
                    "sample_rate": SR})
        ann = getattr(ann, "exclusive_speaker_diarization", ann)

        turns = []
        for seg, _, label in ann.itertracks(yield_label=True):
            emb = None
            if seg.duration >= c.min_turn_s:
                emb = _embed_turn(enc, device, wav, seg.start, seg.end,
                                  c.embed_max_s)
            turns.append(SpeechTurn(start=seg.start, end=seg.end,
                                    label=label, vector=emb))
        return Diarization(turns=tuple(turns), pipeline=c.pipeline,
                           embedder=c.embedder, elapsed_s=time.time() - t0)
