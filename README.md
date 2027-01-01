<p align="center">
  <img src="docs/banner-dark.png" alt="MiniRAG: chat with your documents, with sources" width="100%">
</p>

# MiniRAG

[![CI](https://github.com/spolivin/mini-rag/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/spolivin/mini-rag/actions/workflows/ci.yml)

MiniRAG is a small Retrieval-Augmented Generation (RAG) application for chatting with your own documents. Upload PDF, TXT or Markdown files, ask questions in natural language, and get a short answer together with the passages it was based on.

It runs locally with Docker Compose: nothing is deployed anywhere, so you can clone the repository and try it on your own machine.

The UI has two panels: your documents on the left (upload, delete, tick the ones to search) and the chat on the right. Each answer has a collapsible list of its source chunks with relevance scores and, for PDFs, page numbers.

![MiniRAG UI: document list on the left, chat with an answer and its sources on the right](docs/mini-rag-ui.png)

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) with Compose and an [Anthropic API key](https://console.anthropic.com/) (used only to generate answers).

```bash
git clone https://github.com/spolivin/mini-rag.git
cd mini-rag

cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY

docker compose up -d --build
```

Then open <http://localhost:8080>.

- The first build downloads PyTorch and the dependencies (the API image is about 2.4 GB).
- The first start also downloads the two models (about 130 MB) into a Docker volume and takes about a minute. Later starts reuse them. The `web` service waits until the API reports healthy.
- Without `ANTHROPIC_API_KEY`, uploading, listing and deleting still work, but asking a question returns an error.
- `HF_TOKEN` in `.env` is optional. The models are public; the token only makes the Hugging Face downloads authenticated.

```bash
docker compose stop         # stop, keeping your documents
docker compose down         # remove containers, keeping your documents
docker compose down -v      # also delete the database and the model cache
```

Ports are bound to `127.0.0.1` (web 8080, API 8000, Postgres 5432) and can be changed in `.env`. The API's interactive docs are at <http://localhost:8000/docs>.

### Upgrading

If your database was created before sources showed page numbers, add the new column once, or uploads and queries will fail (change `rag` if you set a different user or database in `.env`):

```bash
docker compose up -d db
docker compose exec db psql -U rag -d rag -c "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page INTEGER;"
docker compose up -d --build
```

Documents uploaded earlier have no page numbers until you delete and upload them again.

## Using it

1. Upload a `.pdf`, `.txt` or `.md` file. The request returns once the document is fully indexed.
2. Optionally tick the documents to search. With none ticked, all documents are searched.
3. Ask a question. Enter sends, Shift+Enter adds a new line.

Sample questions for a paper such as "Attention Is All You Need": _How many layers do the encoder and decoder have?_, _Why are the dot products scaled by √d_k?_

## How it works

The project is a compact, end-to-end example of a RAG system, built to make each design choice visible rather than to be production-ready:

**document → chunks → embeddings → pgvector → re-ranker → LLM → answer**

1. **Split:** each document is cut into overlapping chunks (500 characters, 100 overlap) and cleaned of citation noise.
2. **Store:** chunks are embedded and saved in pgvector. A file already uploaded is not ingested twice.
3. **Retrieve:** the 30 chunks closest to your question are fetched, from all documents or the ones you tick.
4. **Re-rank:** a cross-encoder keeps the 5 best.
5. **Answer:** Claude replies from those chunks only.

The embedding and re-ranking models run on CPU inside the API container, so no GPU is needed.

| Part       | Technology                                                                                                        |
| ---------- | ----------------------------------------------------------------------------------------------------------------- |
| Backend    | Python 3.12, FastAPI, psycopg, sentence-transformers                                                              |
| Storage    | PostgreSQL 16 with pgvector (HNSW, cosine distance)                                                               |
| Embeddings | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)         |
| Re-ranker  | [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)             |
| LLM        | Anthropic API (`claude-haiku-5-5`)                                                                                |
| Frontend   | React, TypeScript, Vite, served by nginx                                                                          |

## Development setup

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

Tests use fake models, so nothing is downloaded and the Anthropic API is not called. The tests that touch documents need the database (`docker compose up -d db`) and skip themselves when it is unreachable:

```bash
docker compose up -d db
make backend-test
```

### Layout

```
backend/
  app/    FastAPI service: routers, schemas, dependencies
  rag/    the RAG library (config, pipeline, stages), with no HTTP code
  tests/
frontend/ React app and the nginx config
db/       Postgres schema (init.sql)
docker-compose.yml
```

API endpoints: `GET /health`, `POST /documents`, `GET /documents`, `DELETE /documents/{doc_id}`, `POST /query`.

## Before you use it

- **No authentication.** Anyone who can reach the app can upload, delete and query documents, and every question uses your Anthropic key. Keep it on localhost. Do not expose it to the internet without adding authentication, HTTPS, rate limiting and a spend limit on the key.
- **Your text is sent to Anthropic.** The retrieved chunks and your question go to the Claude API to produce the answer. Do not upload documents you are not allowed to share with it.

## Limitations

<details>
<summary>Technical limitations</summary>

- **One question at a time.** The chat has no memory: each question is answered on its own, so follow-ups like "and the second one?" will not work. History is kept in the browser only and lost on reload.
- **Short answers.** The system prompt asks for 4-5 sentences with no introductions.
- **PDF extraction is plain text.** There is no OCR, so scanned PDFs yield nothing. Tables, equations and multi-column layouts can come out garbled, which hurts retrieval and answers.
- **Fixed retrieval settings.** Chunk size, overlap, number of chunks and the models are defaults in `backend/rag/config/`, not controls in the UI (only the number of chunks can be set per request, through `top_k` in `POST /query`). The embedder is English-oriented, and changing it to a different dimension requires changing `db/init.sql`.
- **No relevance cutoff.** The re-ranker only sorts the chunks and keeps the 5 best, so weak chunks can still reach the LLM. The system prompt tells the model to say so when the answer is not in the context.
- **Document identity is its file name.** The ID is the lowercased file name without its extension plus the chunk settings, so two different files that match that way (such as `report.pdf` and `Report.md`) conflict (HTTP 409). Uploads are capped at 50 MB by nginx only.
- **Local resources.** Expect roughly 0.6 GB of RAM for the API at idle, more while ingesting large documents, and noticeable CPU use during ingestion and re-ranking.

</details>

## License

[MIT](./LICENSE)
