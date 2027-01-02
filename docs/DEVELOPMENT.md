# Development

[← Back to README](../README.md)

## Setup

For working on the code, run only the database in Docker and the rest on the host. This needs [uv](https://docs.astral.sh/uv/), Python 3.12 and Node.js.

```bash
cp .env.example .env
docker compose up -d db

# Backend (http://127.0.0.1:8000)
cd backend
uv sync --extra dev
export ANTHROPIC_API_KEY=...
uv run fastapi dev

# Frontend, in a second terminal (http://127.0.0.1:5173, /api is proxied to the backend)
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

## Tests

Tests use fake models, so nothing is downloaded and the Anthropic API is not called. The tests that touch documents need the database and skip themselves when it is unreachable:

```bash
docker compose up -d db
make backend-test
```

## Layout

```
backend/
  app/    FastAPI service: routers, schemas, dependencies
  rag/    the RAG library (config, pipeline, stages), with no HTTP code
  tests/
frontend/ React app and the nginx config
db/       Postgres schema (init.sql)
docs/     guides and images
docker-compose.yml
```

## API

`GET /health`, `POST /documents`, `GET /documents`, `DELETE /documents/{doc_id}`, `POST /query`.
