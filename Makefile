.PHONY: sync test run bench ui docker-build docker-run docker-ui

sync:
	uv sync --frozen

test:
	uv run --frozen pytest -v

run:
	uv run --frozen pytest -q && uv run --frozen bond-engine run

bench:
	uv run --frozen bond-engine bench --n-bonds 20000

ui:
	uv run --frozen bond-engine serve --host 127.0.0.1 --port 8000

docker-build:
	docker build -t yubi-bond-engine .

docker-run: docker-build
	docker run --rm yubi-bond-engine

docker-ui: docker-build
	docker run --rm -p 8000:8000 yubi-bond-engine uv run --frozen bond-engine serve --host 0.0.0.0 --port 8000
