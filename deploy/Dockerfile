# Hugging Face Spaces (Docker SDK) image for the web app. Built from the folder `wta bundle` makes,
# not from the repo root: that folder also holds the gallery and the scene model.
FROM python:3.12-slim

# libgl1/libglib2.0-0: insightface pulls in opencv-python (not just the headless build)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 \
    WTA_DATA=/home/user/app/data WTA_DEVICE=cpu
WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --chown=user src ./src
RUN uv sync --frozen --no-dev
# bake the InsightFace models (~280 MB) into the image instead of downloading them on every start
RUN uv run --no-sync python -c "from wta.faces import FaceEngine; FaceEngine()" \
    && rm -f /home/user/.insightface/models/*.zip
COPY --chown=user data ./data

EXPOSE 7860
CMD ["uv", "run", "--no-sync", "wta", "serve", "--host", "0.0.0.0", "--port", "7860"]
