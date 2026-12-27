"""ASR with word-level timestamps, via faster-whisper.

Word timing is the load-bearing output: attribution cuts segments at speaker
boundaries with it.
"""
import time

from ..config import TranscriptionConfig
from ..types import Transcription, Word


class FasterWhisperTranscriber:
    def __init__(self, config: TranscriptionConfig | None = None):
        self.config = config or TranscriptionConfig()
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            c = self.config
            # CTranslate2 rejects "cuda:1": an indexed device splits into
            # (device, device_index).
            device, _, index = c.device.partition(":")
            if index:
                model = WhisperModel(c.model, device=device,
                                     device_index=int(index),
                                     compute_type=c.compute_type)
            else:
                model = WhisperModel(c.model, device=c.device,
                                     compute_type=c.compute_type)
            try:
                from faster_whisper import BatchedInferencePipeline
                self._model = (BatchedInferencePipeline(model=model), True)
            except ImportError:
                self._model = (model, False)
        return self._model

    def transcribe(self, path: str) -> Transcription:
        model, batched = self._load()
        c = self.config
        kw = dict(language=c.language, word_timestamps=True,
                  vad_filter=c.vad_filter, beam_size=c.beam_size)
        if batched:
            kw["batch_size"] = c.batch_size

        t0 = time.time()
        segments, _ = model.transcribe(path, **kw)
        words = []
        for seg in segments:
            for w in (seg.words or []):
                token = w.word.strip()
                if token:
                    words.append(Word(w.start, w.end, token, w.probability))
        return Transcription(words=tuple(words), model=c.model,
                             elapsed_s=time.time() - t0)
