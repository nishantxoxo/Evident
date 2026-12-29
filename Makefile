.PHONY: infra-up infra-down backend-dev frontend-dev test

infra-up:
	docker compose up -d postgres redis minio

infra-down:
	docker compose down

backend-dev:
	cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

frontend-dev:
	cd apps/web && npm run dev

test:
	cd backend && pytest -q
