FROM python:3.11-slim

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
