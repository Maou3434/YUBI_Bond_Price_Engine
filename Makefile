.PHONY: sync test run bench docker-build docker-run

sync:
	uv sync --frozen

test:
	uv run --frozen pytest -v

run:
	uv run --frozen pytest -q && uv run --frozen bond-engine run

bench:
	uv run --frozen bond-engine bench --n-bonds 20000

docker-build:
	docker build -t yubi-bond-engine .

docker-run: docker-build
	docker run --rm yubi-bond-engine
