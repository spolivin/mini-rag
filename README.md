<p align="center">
  <img src="docs/banner-dark.png" alt="MiniRAG: chat with your documents, with sources" width="100%">
</p>

# MiniRAG

[![CI](https://github.com/spolivin/mini-rag/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/spolivin/mini-rag/actions/workflows/ci.yml)

Chat with your own documents. Upload PDF, TXT or Markdown files, ask a question, and get a short answer with the passages it came from (and page numbers for PDFs).

MiniRAG is a small Retrieval-Augmented Generation (RAG) app that runs on your own machine with Docker.

![MiniRAG UI: document list on the left, chat with an answer and its sources on the right](docs/mini-rag-ui.png)

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) with Compose and an [Anthropic API key](https://console.anthropic.com/).

```bash
git clone https://github.com/spolivin/mini-rag.git
cd mini-rag

cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY

docker compose up -d --build
```

Then open <http://localhost:8080>. The first start takes a while, because it downloads the dependencies and models.

**Upgrading?** Rebuild with `docker compose up -d --build`, and check the [upgrade notes](docs/RUNNING.md#upgrading): some changes only apply after you delete a document and upload it again.

## Using it

1. **Upload** a `.pdf`, `.txt` or `.md` file and wait until it is indexed.
2. **Choose** which documents to search by ticking them. With none ticked, all are searched.
3. **Ask** a question. Enter sends, Shift+Enter adds a new line.

For a paper such as "Attention Is All You Need", try _How many layers do the encoder and decoder have?_ or _Why are the dot products scaled by √d_k?_

## Before you use it

- **No authentication.** Anyone who can reach the app can upload, delete and query documents, using your Anthropic key. Keep it on localhost.
- **Your text is sent to Anthropic.** Your question and the retrieved passages go to the Claude API. Only upload documents you are allowed to share with it.

## Learn more

| Guide                                  | What is in it                                           |
| -------------------------------------- | ------------------------------------------------------- |
| [Running the app](docs/RUNNING.md)     | Stopping, ports, settings in `.env`, upgrading          |
| [How it works](docs/HOW_IT_WORKS.md)   | The retrieval pipeline, models and technology           |
| [Development](docs/DEVELOPMENT.md)     | Running from source, tests, project layout, API         |
| [Limitations](docs/LIMITATIONS.md)     | What the app does not do, and what to do before exposing it |

## License

[MIT](./LICENSE)
