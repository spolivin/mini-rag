# Limitations

[← Back to README](../README.md)

## Security

There is no authentication. Do not expose the app to the internet without adding authentication, HTTPS, rate limiting and a spend limit on the Anthropic key.

## Chat and answers

- **One question at a time.** The chat has no memory: each question is answered on its own, so follow-ups like "and the second one?" will not work. History is kept in the browser only and lost on reload.
- **Short answers.** The system prompt asks for 4-5 sentences with no introductions.
- **No relevance cutoff.** The re-ranker only sorts the chunks and keeps the 5 best, so weak chunks can still reach the LLM. The system prompt tells the model to say so when the answer is not in the context.

## Documents

- **PDF extraction is plain text.** There is no OCR, so scanned PDFs yield nothing. Tables, equations and multi-column layouts can come out garbled, which hurts retrieval and answers.
- **Document identity is its file name.** The ID is the lowercased file name without its extension plus the chunk settings, so two different files that match that way (such as `report.pdf` and `Report.md`) conflict (HTTP 409).
- **Upload size.** Uploads are capped at 50 MB by nginx only.

## Settings and resources

- **Fixed retrieval settings.** Chunk size, overlap, number of chunks and the models are defaults in `backend/rag/config/`, not controls in the UI (only the number of chunks can be set per request, through `top_k` in `POST /query`). The embedder is English-oriented, and changing it to a different dimension requires changing `db/init.sql`.
- **Local resources.** Expect roughly 0.6 GB of RAM for the API at idle, more while ingesting large documents, and noticeable CPU use during ingestion and re-ranking.
