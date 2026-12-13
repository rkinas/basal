# basal-serve on an NVIDIA GPU (Linux x86_64, driver for CUDA 12.8 or newer): Python 3.12, torch 2.11.0 and
# torchvision 0.26.0 from the PyTorch CUDA 12.8 index, FlashAttention 3, flash-linear-attention 0.5.2 and basal
# (fp8, media) from its release archive. Building and running it: docs/INSTALL.md, "NVIDIA GPU in a container".
#
#   docker build -t basal-serve .
#   docker run --gpus all -p 8000:8000 -v basal-cache:/home/basal/.cache basal-serve \
#       --model Remek/basal-3.0-mini --mode fast --llama-graph on --template-prefix off

FROM ghcr.io/astral-sh/uv:0.10.9@sha256:10902f58a1606787602f303954cea099626a4adb02acbac4c69920fe9d278f82 AS uv

FROM nvidia/cuda:12.8.1-base-ubuntu24.04@sha256:133c78a0575303be34164d0b90137a042172bdf60696af01a3c424ab402d86e2

LABEL org.opencontainers.image.title="basal-serve" \
      org.opencontainers.image.description="basal-serve: calibrated typed decisions on an NVIDIA GPU" \
      org.opencontainers.image.source="https://github.com/rkinas/basal" \
      org.opencontainers.image.licenses="Apache-2.0"

# a C compiler and the C library's headers: Triton (torch.compile in --mode fast, flash-linear-attention) builds the
# launcher of its kernels when it first runs them
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates gcc g++ libc6-dev \
 && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv

# Python under /opt (uv's default, root's home, is closed to the server's user); bytecode compiled at install, so a
# start does not compile torch's modules again in a directory it cannot write
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/basal \
    PATH=/opt/basal/bin:$PATH

# torch first, from the CUDA 12.8 index (a plain install of basal would take PyPI's newest torch, which may need a
# newer driver), with the torchvision of the same build (--media on); FlashAttention 3 (Hopper: --attn auto) from the
# same index
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 /opt/basal \
 && uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 \
 && uv pip install flash_attn_3==3.0.1 --extra-index-url https://download.pytorch.org/whl/cu128

# the release, under the distribution name its own archive has: basal up to 2.x, basal-engine from 3.0.0 (uv refuses a
# name the archive does not have). From 3.0.0 basal-engine requires basal-sdk at its own version: BASAL_SDK installs
# it from the same archive (clients/python), so the image never waits for basal-sdk on PyPI (empty up to 2.x, which
# has no basal-sdk). The release script moves the tag with the install lines of the docs, and the names with it at
# 3.0.0 (tests/test_versions.py). Their dependencies install at uv.lock's versions, the ones CI tests:
# docker/constraints.txt, from the build context (scripts/docker_constraints.py writes it; torch, torchvision, triton
# and the CUDA libraries are the image's own, above)
ARG BASAL="basal-engine[fp8,media] @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.6.tar.gz"
ARG BASAL_SDK="basal-sdk @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.6.tar.gz#subdirectory=clients/python"
# Candidate CI passes two source archives through the read-only build context, beside docker/constraints.txt.
RUN --mount=type=bind,target=/run/basal-input \
    --mount=type=cache,target=/root/.cache/uv \
    uv pip install --constraints /run/basal-input/docker/constraints.txt \
        flash-linear-attention==0.5.2 ${BASAL_SDK:+"$BASAL_SDK"} "$BASAL" \
 && python -c "import torch, torchvision; v = torch.__version__, torchvision.__version__; \
assert v == ('2.11.0+cu128', '0.26.0+cu128'), f'torch and torchvision were replaced: {v}'"

# the server's user, basal (uid 1000, the usual owner of a host directory mounted in its place; Ubuntu's own uid 1000
# goes), by number so that a cluster can check it is not root
RUN (userdel --remove ubuntu 2>/dev/null || true) \
 && useradd --create-home --uid 1000 --user-group --shell /bin/bash basal \
 && mkdir -p /home/basal/.cache/huggingface \
 && chown -R basal:basal /home/basal/.cache
USER 1000:1000
WORKDIR /home/basal

# one volume for everything a start downloads or compiles: the models (HF_HOME), torch.compile's and basal's caches
# (~/.cache/basal: compiled code, prepared kernels, fla configs) and Triton's kernels. HOME is set, so a start with
# --user and a host directory of that user mounted there uses the same paths
ENV HOME=/home/basal \
    HF_HOME=/home/basal/.cache/huggingface \
    TRITON_CACHE_DIR=/home/basal/.cache/triton
VOLUME ["/home/basal/.cache"]
EXPOSE 8000

# GET /health answers 503 until the model is loaded (and while an engine call is stalled, --stall-s), 200 when it
# serves; it needs no API key. The start period covers a first download and compile. --stall-exit on: a stalled
# server fails its requests and exits (status 70), so that the container's restart policy starts it again. The check
# skips HTTP_PROXY (given for the model download): a proxy cannot reach the container's own 127.0.0.1
HEALTHCHECK --interval=15s --timeout=5s --start-period=30m --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:8000/health', timeout=4)"]

ENTRYPOINT ["basal-serve", "--host", "0.0.0.0", "--port", "8000", "--prepared", "auto", "--stall-exit", "on"]
CMD ["--model", "Remek/basal-3.0-mini", "--mode", "fast", "--llama-graph", "on", "--template-prefix", "off"]
