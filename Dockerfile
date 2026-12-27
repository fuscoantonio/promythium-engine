# The extraction engine as a standalone service: media in over a mounted
# volume, data out over HTTP. Not built in CI: the CUDA torch stack is too
# large for a hosted runner, so build it where it will run.
#
# `--gpus all` grants visibility, not exclusivity: two containers can both
# take device 0 and run the card out of memory.
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements/ ./requirements/
# engine.txt takes the torch index as an EXTRA index: it needs PyPI for
# everything else, and the `+cu128` torchvision pin exists only on the torch index.
RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir -r requirements/torch-gpu.txt \
      --index-url https://download.pytorch.org/whl/cu128 \
 && python -m pip install --no-cache-dir -r requirements/engine.txt \
      --extra-index-url https://download.pytorch.org/whl/cu128

# Only the engine package. If this COPY ever needs a second directory, the
# boundary has leaked.
COPY promythium_engine/ ./promythium_engine/

# Built by hand, so nothing else records which code it is. `unknown` is the
# honest default for a build that was not told.
ARG ENGINE_REVISION=unknown
ENV PROMYTHIUM_ENGINE_REVISION=${ENGINE_REVISION}

RUN useradd --system --uid 10001 --create-home app \
 && mkdir -p /app/scratch /app/data/models && chown -R app /app/scratch /app/data
USER app

ENV HF_HOME=/app/data/models/hf

EXPOSE 8600
ENV HOST=127.0.0.1 PORT=8600
CMD ["python", "-m", "promythium_engine.server"]
