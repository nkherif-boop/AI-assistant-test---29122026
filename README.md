# Local RAG assistant (fictional HR docs)

Minimal **local** retrieval-augmented assistant: seed documents (contrats + fiches de paie **fictifs**) are embedded into **Chroma** and answered by a local **Ollama** model via **LangChain**. No cloud LLM APIs.

All sample documents are labeled `DOCUMENT FICTIF / FICTIONAL DOCUMENT`. They contain no real PII and no real company secrets.

## Requirements

- **Python 3.11 or 3.12** (not 3.14 — `pydantic-core` fails to build/install on 3.14)
- [Ollama](https://ollama.com) for live answers (not needed for tests)

Tests mock embeddings and the LLM so CI can run without a GPU or Ollama. OpenTelemetry export is **off by default** and is not required for tests.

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
| `OTEL_ENABLED` | `false` | Enable Splunk / OpenTelemetry export |
| `OTEL_SERVICE_NAME` | `rag-assistant` | APM service name |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://127.0.0.1:4317` when enabled without a realm | OTLP collector (http/https, no credentials in the URL) |
| `SPLUNK_REALM` | unset | Direct ingest to Splunk Observability Cloud (e.g. `us0`) |
| `SPLUNK_ACCESS_TOKEN` | unset | Org token for direct ingest; **local `.env` only, never committed** |

## Splunk Agent Observability

Telemetry (traces, metrics, logs) is optional. With `OTEL_ENABLED=false` (the default) the app uses OpenTelemetry no-op providers: no export, no collector, no token.

When enabled, the Splunk Distribution of OpenTelemetry Python (`splunk-opentelemetry`) configures OTLP exporters. If that package is missing, the app falls back to vanilla OTLP gRPC exporters. Custom spans cover ingest, retrieve, the CLI/UI query path, Ollama chat, embeddings, and Chroma search.

**Do not send real payslips.** Seed docs are labeled FICTIF. Span attributes include a **truncated question**, **source filenames**, model names, latency, and token counts when Ollama provides them. Document bodies, prompts, and embeddings are **not** attached.

### Point at a local collector

```bash
# Optional collector (forwards to Splunk Observability Cloud)
export SPLUNK_ACCESS_TOKEN=...   # from your org; not stored in this repo
export SPLUNK_REALM=us0          # your realm
docker compose --profile observability up -d

cp .env.example .env
# in .env:
#   OTEL_ENABLED=true
#   OTEL_SERVICE_NAME=rag-assistant
#   OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317

python -m rag_assistant ingest
python -m rag_assistant ask "Quel est le salaire net de Camille Dupont en janvier 2026 ?"
```

Collector ports are bound to loopback only (`127.0.0.1:4317` gRPC, `127.0.0.1:4318` HTTP).

To inspect spans without a Splunk org, run any OTLP collector with a logging exporter on `127.0.0.1:4317` and keep `SPLUNK_REALM` unset.

### Point at Splunk Observability Cloud (no collector)

```bash
export OTEL_ENABLED=true
export OTEL_SERVICE_NAME=rag-assistant
export SPLUNK_REALM=us0
export SPLUNK_ACCESS_TOKEN=...   # required when a realm is set; never commit
python -m rag_assistant ask "What is Alex Martin's notice period?"
```

`SPLUNK_REALM` without `SPLUNK_ACCESS_TOKEN` fails at startup (no dummy token fallback).

You can also wrap the process with the Splunk agent instead of in-process init:

```bash
OTEL_ENABLED=true OTEL_SERVICE_NAME=rag-assistant \
  opentelemetry-instrument python -m rag_assistant ask "…"
```

Do not combine `opentelemetry-instrument` with the in-process `init_splunk_otel()` path.

### Traces to expect (Splunk APM)

| Span name | When | Notable attributes |
| --- | --- | --- |
| `rag.ingest` | `python -m rag_assistant ingest` | `rag.chunk_count`, `rag.source_count`, `rag.retrieved_sources` (filenames), `gen_ai.request.model` (embed model), `rag.latency_ms` |
| `rag.retrieve` | every question | `rag.question` (truncated), `rag.k`, `rag.retrieved_sources`, `rag.retrieved_count` |
| `rag.chroma.search` | vector search | `rag.k` |
| `rag.embeddings` / `rag.embeddings.query` | Ollama or fake embeddings | model name, `rag.embedding_count` — **not** the text |
| `rag.ask` | CLI / UI query | question, chat model, embed model, retrieved sources, `rag.answer_chars` |
| `rag.llm` | Ollama chat | `gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens` when present |
| `rag.cli.ask` / `rag.ui.ask` | entry from CLI or Streamlit | `rag.operation` |

Metrics: `rag.queries`, `rag.ingest.chunks`. Python logs are exported when the Splunk distro or vanilla OTLP log exporter is active (query **length** only, not payload).

## Tests (no GPU, no Ollama)

```bash
RAG_USE_FAKE_EMBEDDINGS=true pytest
```

Ingest and retrieval tests use hash-based embeddings and a scripted LLM. GitHub Actions runs the same suite.

## Layout

```
data/docs/          fictional contracts and payslips
src/rag_assistant/  ingest, retrieve, generate, CLI, Streamlit UI, observability
tests/              mocked ingest/retrieve/telemetry tests
```

## Security notes

- Local demo only. Do not expose Streamlit or Ollama on a public interface.
- Ingest allows only `.md` / `.txt` under `DOCS_PATH`, skips symlinks, and caps file size.
- Queries are length-limited; answers cite retrieved files rather than trusting the model alone.
- Sample “HR” text is dummy data. Do not drop real payslips or contracts into `data/docs` unless you intend them to live on this machine.
- Observability is opt-in. Tokens live in environment variables; `.env` is gitignored. Span attributes omit document contents and prompts.
