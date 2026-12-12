.PHONY: install run test lint docker-build docker-up docker-down

install:
	pip install -r requirements-dev.txt

run:
	uvicorn app.main:app --reload

test:
	pytest -q

lint:
	ruff check .

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down
