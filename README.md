# Local RAG assistant (fictional HR docs)

Minimal **local** retrieval-augmented assistant: seed documents (contrats + fiches de paie **fictifs**) are embedded into **Chroma** and answered by a local **Ollama** model via **LangChain**. No cloud LLM APIs.

All sample documents are labeled `DOCUMENT FICTIF / FICTIONAL DOCUMENT`. They contain no real PII and no real company secrets.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) for live answers (not needed for tests)

Tests mock embeddings and the LLM so CI can run without a GPU or Ollama.

## 1. Install Ollama and pull a small model

macOS / Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve
```

In another terminal:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Windows: install from [https://ollama.com/download](https://ollama.com/download), then run the same `ollama pull` commands.

Check the local API:

```bash
curl http://127.0.0.1:11434/api/tags
```

Default chat model is **llama3.2**. `mistral` also works (`ollama pull mistral` and set `OLLAMA_MODEL=mistral`).

### Optional: Ollama in Docker

```bash
docker compose up -d
docker compose exec ollama ollama pull llama3.2
docker compose exec ollama ollama pull nomic-embed-text
```

The compose file binds Ollama to `127.0.0.1:11434` only.

## 2. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

`.env` only holds local URLs and model names. Do not put API keys in it; this app never calls cloud LLM APIs.

## 3. Ingest documents

```bash
python -m rag_assistant ingest
```

This reads `data/docs/`, chunks the markdown, embeds with `nomic-embed-text` (or deterministic vectors if `RAG_USE_FAKE_EMBEDDINGS=true`), and stores the collection under `CHROMA_PATH` / `COLLECTION_PATH` (default `./data/chroma`).

## 4. Ask questions

CLI:

```bash
python -m rag_assistant ask "Quel est le salaire net de Camille Dupont en janvier 2026 ?"
python -m rag_assistant ask "What is Alex Martin's notice period?"
```

Small Streamlit UI (loopback only):

```bash
python -m rag_assistant ui
```

Open http://127.0.0.1:8501 — answers include source filenames and excerpts.

## Configuration

See `.env.example`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama HTTP API (http/https only, no credentials in the URL) |
| `OLLAMA_MODEL` | `llama3.2` | Chat model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHROMA_PATH` / `COLLECTION_PATH` | `./data/chroma` | On-disk Chroma collection |
| `COLLECTION_NAME` | `internal_docs` | Collection name |
| `DOCS_PATH` | `./data/docs` | Seed markdown/text files |
| `RAG_USE_FAKE_EMBEDDINGS` | `false` | Deterministic embeddings for tests |

## Tests (no GPU, no Ollama)

```bash
RAG_USE_FAKE_EMBEDDINGS=true pytest
```

Ingest and retrieval tests use hash-based embeddings and a scripted LLM. GitHub Actions runs the same suite.

## Layout

```
data/docs/          fictional contracts and payslips
src/rag_assistant/  ingest, retrieve, generate, CLI, Streamlit UI
tests/              mocked ingest/retrieve tests
```

## Security notes

- Local demo only. Do not expose Streamlit or Ollama on a public interface.
- Ingest allows only `.md` / `.txt` under `DOCS_PATH`, skips symlinks, and caps file size.
- Queries are length-limited; answers cite retrieved files rather than trusting the model alone.
- Sample “HR” text is dummy data. Do not drop real payslips or contracts into `data/docs` unless you intend them to live on this machine.
