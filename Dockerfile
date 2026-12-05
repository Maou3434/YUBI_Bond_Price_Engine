# Official python:3.11.9-slim (Debian Bookworm) multi-arch manifest list (linux/amd64, linux/arm64)
FROM python:3.11.9-slim@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv==0.11.22

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data ./data
COPY tests ./tests

RUN uv sync --frozen

EXPOSE 8000

CMD ["sh", "-c", "uv run --frozen pytest -q && uv run --frozen bond-engine run"]
