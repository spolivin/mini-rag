# How it works

[← Back to README](../README.md)

MiniRAG is a compact, end-to-end example of a RAG system, built to make each design choice visible rather than to be production-ready.

**document → chunks → embeddings → pgvector → re-ranker → LLM → answer**

1. **Split:** each document is cut into overlapping chunks (500 characters, 100 overlap) and cleaned of citation noise.
2. **Store:** chunks are embedded and saved in pgvector. A file already uploaded is not ingested twice.
3. **Retrieve:** the 30 chunks closest to your question are fetched, from all documents or the ones you tick.
4. **Re-rank:** a cross-encoder keeps the 5 best.
5. **Answer:** Claude replies from those chunks only.

The embedding and re-ranking models run on CPU inside the API container, so no GPU is needed.

## Technology

| Part       | Technology                                                                                                |
| ---------- | --------------------------------------------------------------------------------------------------------- |
| Backend    | Python 3.12, FastAPI, psycopg, sentence-transformers                                                      |
| Storage    | PostgreSQL 16 with pgvector (HNSW, cosine distance)                                                       |
| Embeddings | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Re-ranker  | [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)     |
| LLM        | Anthropic API (`claude-haiku-5-5`)                                                                        |
| Frontend   | React, TypeScript, Vite, served by nginx                                                                  |
