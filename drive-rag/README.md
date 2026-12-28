# Drive RAG

Ask questions about the documents in a Google Drive. Answers come only from those documents, and every answer names its sources.

```
POST /ask  {"query": "What is our refund policy?"}
->         {"answer": "...", "sources": ["refund_policy.docx"], "citations": [...]}
```

## Try it without Google (sample documents)

You need Python 3.9 or newer and [Ollama](https://ollama.com).

```bash
cd drive-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then set CONNECTOR=local in .env
ollama pull llama3.2:3b
python -m uvicorn api.main:app
```

Open http://localhost:8000, press **Sync now** and ask something. The API is documented at http://localhost:8000/docs. The first sync downloads the embedding model (about 90 MB).

## Connect Google Drive

1. In the [Google Cloud console](https://console.cloud.google.com), create a project and enable the **Google Drive API**.
2. Choose one way to sign in:

   **OAuth (your own Drive).** Set up the OAuth consent screen and add your own address as a test user. Create an OAuth client of type **Desktop app**, download the JSON and save it as `secrets/credentials.json`. Then run `python -m connectors.login` once. While the consent screen is in "Testing", Google ends the sign-in after 7 days, and you run the command again.

   **Service account (servers).** Create a service account and a JSON key, and save it in `secrets/`. Set `GOOGLE_SERVICE_ACCOUNT_FILE=secrets/<name>.json`. In Drive, share the folder with the account's e-mail address as Viewer.
3. In `.env`, set `CONNECTOR=gdrive` and `GDRIVE_FOLDER_ID` (the last part of the folder's address). Restart the server and sync.

The app asks for read-only access. `.env` and everything in `secrets/` are ignored by Git.

## Architecture

```
Google Drive ─► connectors/ ─► processing/ ─► embedding/ ─► search/
                list, download  parse, clean,   vectors in     SQLite + FAISS
                                chunk           batches        (or OpenSearch)
                └────────────── pipeline/sync.py ─────────────┘

question ─► api/ ─► search/ hybrid search ─► answering/ language model ─► answer + sources
```

| Folder | Job |
|---|---|
| `connectors/` | Google Drive (REST API, read-only) and a local folder with the same interface |
| `processing/` | PDF, Google Docs, Word, text and Markdown to clean blocks, then to chunks |
| `embedding/` | SentenceTransformers or Ollama, in batches |
| `search/` | Documents, chunks and metadata in SQLite, vectors in FAISS or OpenSearch, hybrid ranking |
| `answering/` | Prompt, language model client, citations |
| `pipeline/` | The incremental, asynchronous sync |
| `api/`, `web/` | FastAPI and a small page |

### How it works, and why

- **Chunks** follow the headings of a document, hold up to 150 words and end at a sentence. The next chunk repeats about 30 words. The size fits the embedding model, which reads at most 256 tokens. Table rows are stored with their column names, so a row still makes sense alone.
- **Metadata:** every chunk belongs to a document with `doc_id`, `file_name`, `source` (`gdrive`), type, change date and link, and has its page and section.
- **Hybrid search:** vectors find the same meaning in other words. BM25 finds exact words such as "P1" or a product code. Reciprocal rank fusion joins both rankings.
- **No guessing:** if the best similarity is below `MIN_SCORE`, the language model is not asked and the answer is "I couldn't find that in the documents." Tune it with your own documents.
- **Incremental sync:** a file is read again only if its checksum changed (for Google Docs: its change date). Files that were removed from Drive are removed here. In a changed file, only new text is embedded.
- **Async pipeline:** several downloads run at once and pass files through a short queue to processing. One broken file is reported and does not stop the rest. When Google says "too many requests", the app waits and tries again.
- **Caching:** embeddings are kept by content. Answers are kept until the next change in the documents.
- **SQLite is the source of truth.** The vector index is rebuilt from it at every start.

## API

| Request | What it does |
|---|---|
| `POST /sync-drive` | Starts a sync and returns a job at once. `?wait=true` waits for the end. |
| `GET /sync-drive/{job_id}` | Progress and result of a sync |
| `POST /ask` | Answers a question |
| `GET /documents` | Everything that is indexed |
| `GET /health` | Which model and stores are in use |

`/ask` with filters:

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{
  "query": "What are our company policies on compliance?",
  "filters": {"file_type": "pdf", "file_name": "policy", "modified_after": "2026-01-01T00:00:00Z"},
  "top_k": 5
}'
```

`file_type` is `pdf`, `doc` or `text`. If `API_KEY` is set, send it in the header `X-API-Key`.

## Sample queries and outputs

With the server running and the sample documents synced:

```bash
python -m scripts.run_samples
```

This asks seven questions, one of which the documents cannot answer, and writes the real replies to `docs/sample_outputs.md`.

## Settings

`.env.example` explains them. Common changes:

- **Another language model:** any OpenAI-compatible server works. Set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`.
- **Embeddings with Ollama** instead of PyTorch: see the three lines in `.env.example`.
- **Automatic sync:** `SYNC_EVERY_MINUTES=15`.

## Docker

```bash
docker compose up --build                        # FAISS
docker compose --profile opensearch up --build   # with VECTOR_STORE=opensearch in .env
```

Create `.env` first. The container reaches Ollama on your computer. If you use OAuth, sign in before you start it.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use a fake Drive, a fake OpenSearch and a simple embedder. They need no account, model or internet.

## Limits

- Scanned PDFs have no text to read and are reported as failed. Sheets and Slides are skipped.
- Everyone who can use the API can ask about every synced document. Drive's per-person permissions are not copied.
- One server process: sync jobs are kept in its memory.
- FAISS searches exactly and in memory, which suits thousands of documents. Beyond that, use OpenSearch.
- OpenSearch support was only tested against a fake server, and the Docker image has not been built yet.
