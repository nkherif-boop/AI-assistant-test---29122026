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
| `SPLUNK_AO_ENABLED` | `false` | Enable native Splunk Agent Observability (`splunk-ao`). Alias: `OTEL_ENABLED` |
| `SPLUNK_AO_PROJECT` | `rag-assistant` | AO project name |
| `SPLUNK_AO_AGENT_STREAM` | `rag-assistant-local` | AO agent stream |
| `OTEL_SERVICE_NAME` | `rag-assistant` | OTel service name in Splunk APM |
| `SPLUNK_AO_CONSOLE_URL` | unset | On-prem console URL (http/https, no credentials in the URL) |
| `SPLUNK_AO_API_KEY` | unset | On-prem API key; **local `.env` only** |
| `SPLUNK_AO_REALM` | unset | O11y Cloud realm (e.g. `us0`) |
| `SPLUNK_AO_O11Y_TOKEN` | unset | O11y ingest token; **local `.env` only** |

## Splunk Agent Observability

Instrumentation uses the **native Splunk Agent Observability Python SDK** [`splunk-ao`](https://pypi.org/project/splunk-ao/) (v0.10.0), not the generic Splunk OTel APM distro (`splunk-opentelemetry`) and not a hand-rolled OTLP exporter.

There is **no Ollama-specific auto-instrumentor** in the SDK. LangChain/ChatOllama is covered by `splunk_ao.handlers.langchain.SplunkAOCallback`. OpenAI-compatible wrappers (`splunk_ao.openai`) are unused here — this app talks to local Ollama.

With `SPLUNK_AO_ENABLED=false` (the default) the SDK is not initialized: no export, no token, tests stay green.

When enabled, init is:

```python
from splunk_ao import splunk_ao_context, otel

splunk_ao_context.init(project="rag-assistant", agent_stream="rag-assistant-local")
otel.add_splunk_ao_span_processor(tracer_provider, project="rag-assistant", agentstream="rag-assistant-local")
# ChatOllama(..., callbacks=[SplunkAOCallback()])  # redacted wrapper in this repo
```

**Do not send real payslips.** Seed docs are labeled FICTIF. Custom span attributes are a truncated question, source filenames, models, latency, and token counts. The LangChain callback redacts retrieved document bodies from prompts before export.

Do not mix on-prem vars (`SPLUNK_AO_API_KEY` + `SPLUNK_AO_CONSOLE_URL`) with O11y Cloud vars (`SPLUNK_AO_REALM` + `SPLUNK_AO_O11Y_TOKEN`). Missing credentials fail at startup (no dummy token).

### Splunk Observability Cloud (SaaS)

```bash
export SPLUNK_AO_ENABLED=true
export SPLUNK_AO_PROJECT=rag-assistant
export SPLUNK_AO_AGENT_STREAM=rag-assistant-local
export OTEL_SERVICE_NAME=rag-assistant
export SPLUNK_AO_REALM=us0
export SPLUNK_AO_O11Y_TOKEN=...   # never commit
python -m rag_assistant ask "What is Alex Martin's notice period?"
```

### On-prem / standalone Agent Observability

```bash
export SPLUNK_AO_ENABLED=true
export SPLUNK_AO_PROJECT=rag-assistant
export SPLUNK_AO_AGENT_STREAM=rag-assistant-local
export SPLUNK_AO_CONSOLE_URL=https://console.example.internal
export SPLUNK_AO_API_KEY=...   # never commit
python -m rag_assistant ingest
```

### Optional OTLP collector (SDK pipeline flag)

The SDK can forward traces through a collector with `SPLUNK_AO_USE_OTEL_PIPELINE=true` and `OTEL_EXPORTER_OTLP_ENDPOINT`. That still requires AO API credentials. Collector ports on `docker compose --profile observability` are loopback-only.

### Traces to expect (Agent Observability / APM)

| Span / event | When | Notable attributes |
| --- | --- | --- |
| `rag.ingest` | `python -m rag_assistant ingest` | chunk/source counts, filenames, embed model, `rag.latency_ms` |
| `rag.retrieve` | every question | truncated `rag.question`, `k`, retrieved filenames |
| `rag.chroma.search` | vector search | `rag.k` |
| `rag.embeddings` / `rag.embeddings.query` | embed | model name, count — **not** the text |
| `rag.ask` | CLI / UI query | question, models, retrieved sources |
| `rag.llm` + `SplunkAOCallback` chat/LLM nodes | Ollama via LangChain | model, token counts; prompt bodies redacted |
| `rag.cli.ask` / `rag.ui.ask` | entry | `rag.operation` |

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
- Observability is opt-in via `splunk-ao`. Tokens live in environment variables; `.env` is gitignored. Custom spans and the LangChain callback omit retrieved document bodies.
