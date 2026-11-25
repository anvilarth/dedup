# Image with the weights baked in: the container starts without network access.
#   docker build -t image-dedup .                                   # CPU
#   docker build --build-arg TORCH=cu132 -t image-dedup:cuda .      # CUDA 13.2, NVIDIA driver >= 580
#   docker run --rm --gpus all -v "$PWD/data:/data" image-dedup:cuda query ...
#   docker run --rm -v "$PWD/data:/data" image-dedup build /data/gallery.json /data/gallery.dedup
#   docker run --rm -v "$PWD/data:/data" image-dedup query /data/gallery.dedup /data/q.jpg
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
# PyTorch wheel index: cpu, or a CUDA build such as cu132. CUDA wheels bring their own runtime
# libraries; the host needs only the NVIDIA driver and the container toolkit.
ARG TORCH=cpu

# ImageMagick decodes formats Pillow cannot open (HEIC through libheif).
RUN apt-get update \
 && apt-get install -y --no-install-recommends imagemagick libheif1 \
 && rm -rf /var/lib/apt/lists/*

ENV DEDUP_WEIGHTS=/opt/dedup/weights \
    HF_HOME=/opt/dedup/hf \
    HF_HUB_OFFLINE=0 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /src
# Dependencies first, so a code change does not reinstall torch.
COPY pyproject.toml README.md LICENSE ./
RUN uv pip install torch --index-url "https://download.pytorch.org/whl/${TORCH}" \
 && mkdir -p src/dedup && touch src/dedup/__init__.py \
 && uv pip install . \
 && uv pip uninstall image-dedup && rm -rf src build ./*.egg-info

COPY src ./src
RUN uv pip install --no-deps . && rm -rf /src \
 && dedup download \
 && chmod -R a+rX /opt/dedup

ENV HF_HUB_OFFLINE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN useradd --create-home --uid 1000 dedup
USER dedup
WORKDIR /data
ENTRYPOINT ["dedup"]
CMD ["help"]
