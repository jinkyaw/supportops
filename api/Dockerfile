# SupportOps API image.
# Build:  docker build -t supportops-api .        (run from supportops/api/)
# Run:    docker run -p 8080:8080 -e ANTHROPIC_API_KEY=... supportops-api
#
# Flow:  base image -> add uv -> install deps (cached layer) -> copy code
#        -> install project -> drop root -> start uvicorn on 8080
# Docs:  uv "Using uv in Docker"; FastAPI "FastAPI in Containers - Docker".

# Base image = the starting filesystem (Debian + Python 3.12).
# slim: ~150 MB vs ~1 GB full; no compilers needed because every dependency
# ships prebuilt wheels. Fewer packages = smaller attack surface, faster deploys.
FROM python:3.12-slim

# Copy the uv binaries out of uv's official image instead of `pip install uv`.
# Pinned to 0.12 (same minor as local uv 0.12.9 and uv_build in pyproject)
# so a new uv release can't silently change how the image builds.
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

# UV_COMPILE_BYTECODE=1: compile .py -> .pyc at build time, so the container
#   starts faster (no compiling on the first request).
# UV_LINK_MODE=copy: copy files into the venv instead of hard-linking from the
#   cache; the cache is a build-only mount (below), so links would break.
# PYTHONUNBUFFERED=1: print/log lines go straight to stdout, so `fly logs`
#   shows them immediately instead of after a buffer fills (or never, on a crash).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# All following commands run in /app (created if missing). Like `cd /app`.
WORKDIR /app

# Layer 1: dependencies only, WITHOUT our code.
# Docker caches each step; this step re-runs only when uv.lock or
# pyproject.toml change. Editing app code then skips the slow install.
#   --mount=type=cache: keep uv's download cache between builds (not in the image).
#   --mount=type=bind:  make the two files visible for this step only.
#   --locked:           fail if uv.lock is out of date with pyproject.toml
#                       (reproducible: the image gets exactly the tested versions).
#   --no-install-project: deps only; our package comes in layer 2.
#   --no-dev:           skip pytest/ruff; production doesn't need them.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

# Layer 2: our code. .dockerignore keeps .env, .venv, tests and caches out,
# so secrets never enter the image and the local venv doesn't overwrite this one.
COPY . /app

# Install our own package (supportops_api) into the venv. Fast: deps are done.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# Put the venv's bin/ first on PATH, so `uvicorn` below is the venv's copy.
ENV PATH="/app/.venv/bin:$PATH"

# Don't run as root: if someone exploits the app, they get an unprivileged
# user, not root inside the container. --no-create-home: it needs no home dir.
RUN useradd --system --no-create-home app
USER app

# Documentation only: tells readers (and Fly) the app listens on 8080.
# It doesn't open anything by itself.
EXPOSE 8080

# Start command (exec form, a JSON list: uvicorn becomes PID 1 and receives
# SIGTERM directly, so Fly's stop = graceful shutdown).
#   --factory: main.py has no module-level `app`; uvicorn calls create_app().
#   --host 0.0.0.0: listen on all interfaces; 127.0.0.1 is unreachable from
#     outside the container.
#   --port 8080: Fly's default internal_port.
# The API key is NOT here: the platform injects it as an env var at runtime
# (fly secrets / ECS + SSM), and Settings reads it.
CMD ["uvicorn", "--factory", "supportops_api.main:create_app", "--host", "0.0.0.0", "--port", "8080"]
