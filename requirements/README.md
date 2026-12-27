# Dependencies

In layers, so an engine that only transcribes does not install PyTorch.

| file | for | needs PyTorch |
|---|---|---|
| `core.txt` | the package itself | no |
| `transcribe.txt` | `transcription` | no |
| `torch-gpu.txt` | PyTorch, CUDA 12.8. **Install it first** | |
| `audio-ml.txt` | `diarization`, and text vectors | yes |
| `vision.txt` | faces, frame vectors, `ocr`, documents | yes |
| `documents.txt` | reading PDFs | no |
| `web.txt` | the HTTP server | no |
| `engine.txt` | all of the above. `torch-gpu.txt` still goes first, from its own index | yes |
| `imaging.txt` | pictures without PyTorch, for the tests | no |
| `lock.txt` | every package of one measured environment, exact | yes |

`analysis` and the other language-model calls need no layer: they speak HTTP.

## PyTorch first, from its own index

```bash
./venv/bin/python -m pip install -r requirements/torch-gpu.txt \
  --index-url https://download.pytorch.org/whl/cu128
./venv/bin/python -m pip install -r requirements/engine.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

The newest cards (RTX 50 series) need CUDA 12.8 or later. An older build
installs without complaint and fails at the first use with "no kernel image is
available", and pip left to choose may pick one. Check before going on:

```bash
./venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

It should print `2.11.0+cu128 True`.

Do not add `onnxruntime-gpu`: its builds lack the kernels for those cards and
fall back to the CPU without saying so.

## Use `python -m pip`

Name the interpreter, `./venv/bin/python -m pip`, never a bare `pip`, which may
belong to another Python on `PATH`.

## Outside pip

`ffmpeg` and `ffprobe` on `PATH`: every decode goes through them.
