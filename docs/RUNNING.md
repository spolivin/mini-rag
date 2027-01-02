# Running the app

[← Back to README](../README.md)

## First start

- The first build downloads PyTorch and the dependencies (the API image is about 2.4 GB).
- The first start also downloads the two models (about 130 MB) into a Docker volume and takes about a minute. Later starts reuse them. The `web` service waits until the API reports healthy.

## Stopping and removing

```bash
docker compose stop         # stop, keeping your documents
docker compose down         # remove containers, keeping your documents
docker compose down -v      # also delete the database and the model cache
```

## Settings

Settings live in `.env`. After changing it, run `docker compose up -d` to apply the change.

- `ANTHROPIC_API_KEY` is used only to generate answers. Without it, uploading, listing and deleting still work, but asking a question returns an error.
- `HF_TOKEN` is optional. The models are public; the token only makes the Hugging Face downloads authenticated.
- Ports are bound to `127.0.0.1` (web 8080, API 8000, Postgres 5432) and can be changed.

The API's interactive docs are at <http://localhost:8000/docs>.

## Upgrading

After pulling a new version, run `docker compose up -d --build`.

Commit [`c838b90`](https://github.com/spolivin/mini-rag/commit/c838b90) improved how text is cleaned:

- Numeric citations with spaces inside the brackets (`[ 35, 2, 5]`) and ranges (`[1-3]`, `[4–6, 9]`) are now removed.
- Words split across two lines are rejoined: `knowl-` / `edge` becomes `knowledge`, and `English-` / `to-German` becomes `English-to-German`. Some compounds lose their hyphen (`position-` / `wise` becomes `positionwise`).

Text is cleaned only when a document is uploaded, so to apply this to a document you uploaded earlier, delete it and upload it again.

If your database was created before sources showed page numbers, add the new column once, or uploads and queries will fail (change `rag` if you set a different user or database in `.env`):

```bash
docker compose up -d db
docker compose exec db psql -U rag -d rag -c "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page INTEGER;"
docker compose up -d --build
```

Documents uploaded earlier have no page numbers until you delete and upload them again.
