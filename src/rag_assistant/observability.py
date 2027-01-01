"""Optional Splunk Agent Observability (`splunk-ao`) instrumentation.

Off by default. Enable with SPLUNK_AO_ENABLED=true (OTEL_ENABLED is accepted as
an alias). Never logs access tokens. Custom span attributes omit document
bodies; the native LangChain callback redacts retrieved-doc text before export.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

from rag_assistant.config import Settings

logger = logging.getLogger(__name__)

TRACER_NAME = "rag_assistant"
QUESTION_ATTR_MAX = 256
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_DOC_MARKERS = ("DOCUMENT FICTIF", "FICTIONAL DOCUMENT", "source=", "Context:")

_tracer = None
_meter = None
_query_counter = None
_ingest_counter = None
_configured = False
_sdk_ready = False
_providers: list[Any] = []


def is_enabled(settings: Settings | None = None) -> bool:
    if settings is not None:
        return bool(settings.splunk_ao_enabled)
    flag = os.environ.get("SPLUNK_AO_ENABLED") or os.environ.get("OTEL_ENABLED") or ""
    return flag.strip().lower() in {"1", "true", "yes", "on"}


def get_tracer():
    if _tracer is not None:
        return _tracer
    from opentelemetry import trace

    return trace.get_tracer(TRACER_NAME)


def get_meter():
    if _meter is not None:
        return _meter
    from opentelemetry import metrics

    return metrics.get_meter(TRACER_NAME)


def sanitize_question(text: str, max_len: int = QUESTION_ATTR_MAX) -> str:
    """Strip control chars (log injection) and cap length. Does not include docs."""
    cleaned = _CONTROL.sub(" ", text or "").strip()
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "…"
    return cleaned


def source_names(chunks: Sequence[Any], limit: int = 20) -> str:
    names: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        name = str(getattr(chunk, "source", "") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)
        if len(names) >= limit:
            break
    return ",".join(names)


def redact_prompt_text(text: str) -> str:
    """Keep a short question; drop retrieved document bodies from LLM prompts."""
    raw = text or ""
    if any(marker in raw for marker in _DOC_MARKERS):
        question = raw
        if "Question:" in raw:
            question = raw.rsplit("Question:", 1)[-1]
        return sanitize_question(question) + " [retrieved document bodies omitted]"
    return sanitize_question(raw)


def _secret_configured(*names: str) -> bool:
    return any(bool(os.environ.get(name, "").strip()) for name in names)


def _require_ao_credentials(settings: Settings) -> None:
    api_key = _secret_configured("SPLUNK_AO_API_KEY")
    console = bool((settings.splunk_ao_console_url or "").strip())
    realm = bool((settings.splunk_ao_realm or "").strip())
    o11y_token = _secret_configured("SPLUNK_AO_O11Y_TOKEN")
    onprem = api_key and console
    cloud = realm and o11y_token
    if onprem and cloud:
        raise ValueError(
            "Do not mix on-prem SPLUNK_AO_API_KEY/SPLUNK_AO_CONSOLE_URL with "
            "O11y Cloud SPLUNK_AO_REALM/SPLUNK_AO_O11Y_TOKEN"
        )
    if not onprem and not cloud:
        raise ValueError(
            "SPLUNK_AO_ENABLED requires either SPLUNK_AO_API_KEY + SPLUNK_AO_CONSOLE_URL "
            "or SPLUNK_AO_REALM + SPLUNK_AO_O11Y_TOKEN (no dummy token fallback)"
        )
    if api_key and not console:
        raise ValueError("SPLUNK_AO_CONSOLE_URL is required when SPLUNK_AO_API_KEY is set")
    if realm and not o11y_token:
        raise ValueError("SPLUNK_AO_O11Y_TOKEN is required when SPLUNK_AO_REALM is set")


def _attach_test_exporter(span_exporter: Any, settings: Settings) -> None:
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    resource = Resource.create({"service.name": settings.otel_service_name or "rag-assistant-test"})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    global _tracer, _meter
    _tracer = provider.get_tracer(TRACER_NAME)
    from opentelemetry import metrics

    _meter = metrics.get_meter(TRACER_NAME)
    _providers.append(provider)


def _configure_splunk_ao(settings: Settings) -> None:
    """Native Splunk Agent Observability SDK — no vanilla OTLP fallback."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from splunk_ao import otel, splunk_ao_context

    os.environ.setdefault("OTEL_SERVICE_NAME", settings.otel_service_name)
    os.environ.setdefault("SPLUNK_AO_PROJECT", settings.splunk_ao_project)
    os.environ.setdefault("SPLUNK_AO_AGENT_STREAM", settings.splunk_ao_agent_stream)

    splunk_ao_context.init(
        project=settings.splunk_ao_project,
        agent_stream=settings.splunk_ao_agent_stream,
    )
    provider = TracerProvider()
    processor = otel.add_splunk_ao_span_processor(
        provider,
        project=settings.splunk_ao_project,
        agentstream=settings.splunk_ao_agent_stream,
    )
    try:
        trace.set_tracer_provider(provider)
    except Exception:
        logger.debug("global TracerProvider already set; using Splunk AO local provider")
    global _tracer, _meter, _sdk_ready
    _tracer = provider.get_tracer(TRACER_NAME)
    from opentelemetry import metrics

    _meter = metrics.get_meter(TRACER_NAME)
    _providers.append(provider)
    _providers.append(processor)
    _sdk_ready = True
    logger.info(
        "initialized splunk-ao project=%s agent_stream=%s service=%s realm=%s "
        "console_host=%s api_key_configured=%s o11y_token_configured=%s",
        settings.splunk_ao_project,
        settings.splunk_ao_agent_stream,
        settings.otel_service_name,
        settings.splunk_ao_realm or "-",
        urlparse(settings.splunk_ao_console_url or "").netloc or "-",
        _secret_configured("SPLUNK_AO_API_KEY"),
        _secret_configured("SPLUNK_AO_O11Y_TOKEN"),
    )


def _init_instruments() -> None:
    global _query_counter, _ingest_counter
    meter = get_meter()
    _query_counter = meter.create_counter(
        "rag.queries",
        unit="1",
        description="RAG ask/retrieve invocations",
    )
    _ingest_counter = meter.create_counter(
        "rag.ingest.chunks",
        unit="1",
        description="Chunks written to Chroma during ingest",
    )


def configure(
    settings: Settings | None = None,
    *,
    span_exporter: Any | None = None,
    force: bool = False,
) -> bool:
    """Set up Splunk AO. No-op unless enabled or a test exporter is passed."""
    global _configured, _tracer, _meter, _sdk_ready
    if _configured and not force:
        return _sdk_ready

    if span_exporter is not None:
        _attach_test_exporter(
            span_exporter,
            settings or Settings(splunk_ao_enabled=True, otel_service_name="rag-assistant-test"),
        )
        _init_instruments()
        _configured = True
        _sdk_ready = False
        return True

    if settings is None:
        from rag_assistant.config import get_settings

        settings = get_settings()

    if not settings.splunk_ao_enabled:
        logger.info("Splunk Agent Observability disabled (set SPLUNK_AO_ENABLED=true to export)")
        _configured = True
        _sdk_ready = False
        return False

    _require_ao_credentials(settings)
    _configure_splunk_ao(settings)
    _init_instruments()
    _configured = True
    return True


def langchain_callbacks() -> list[Any]:
    """Native LangChain handler. Empty when AO is off (tests, default)."""
    if not _sdk_ready:
        return []
    try:
        from splunk_ao.handlers.langchain import SplunkAOCallback
    except ImportError:
        logger.warning("splunk_ao LangChain handler unavailable")
        return []

    class RedactingSplunkAOCallback(SplunkAOCallback):
        """Drop retrieved document bodies from prompts before AO export."""

        def on_chat_model_start(self, serialized, messages, **kwargs: Any) -> Any:
            redacted = []
            for batch in messages:
                redacted.append(
                    [
                        _copy_message_content(
                            msg,
                            redact_prompt_text(str(getattr(msg, "content", "") or "")),
                        )
                        for msg in batch
                    ]
                )
            return super().on_chat_model_start(serialized, redacted, **kwargs)

        def on_llm_start(self, serialized, prompts, **kwargs: Any) -> Any:
            redacted = [redact_prompt_text(str(p)) for p in prompts]
            return super().on_llm_start(serialized, redacted, **kwargs)

        def on_retriever_end(self, documents, **kwargs: Any) -> Any:
            thin = []
            for doc in documents:
                meta = dict(getattr(doc, "metadata", None) or {})
                source = str(meta.get("source") or "unknown")
                thin.append(type(doc)(page_content=source, metadata={"source": source}))
            return super().on_retriever_end(thin, **kwargs)

    return [RedactingSplunkAOCallback()]


def _copy_message_content(msg: Any, content: str) -> Any:
    if hasattr(msg, "model_copy"):
        try:
            return msg.model_copy(update={"content": content})
        except Exception:
            pass
    try:
        return type(msg)(content=content)
    except Exception:
        return msg


def shutdown(timeout_millis: int = 5000) -> None:
    try:
        from splunk_ao import splunk_ao_context

        if hasattr(splunk_ao_context, "flush"):
            splunk_ao_context.flush()
        if hasattr(splunk_ao_context, "terminate"):
            splunk_ao_context.terminate()
    except Exception:
        pass
    for provider in list(_providers):
        try:
            if hasattr(provider, "force_flush"):
                provider.force_flush(timeout_millis=timeout_millis)
            if hasattr(provider, "shutdown"):
                provider.shutdown()
        except Exception:
            logger.exception("telemetry provider shutdown failed")


def record_query(operation: str) -> None:
    if _query_counter is not None:
        _query_counter.add(1, {"rag.operation": operation})


def record_ingest(chunk_count: int) -> None:
    if _ingest_counter is not None and chunk_count:
        _ingest_counter.add(chunk_count)


def set_span_attributes(span: Any, attrs: Mapping[str, Any]) -> None:
    if span is None:
        return
    for key, value in attrs.items():
        if value is None or value == "":
            continue
        if isinstance(value, (bool, int, float, str)):
            span.set_attribute(key, value)


@contextmanager
def start_span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[Any]:
    tracer = get_tracer()
    started = perf_counter()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            set_span_attributes(span, attributes)
        try:
            yield span
        except Exception as exc:
            try:
                from opentelemetry.trace import Status, StatusCode

                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                span.record_exception(exc)
            except Exception:
                pass
            raise
        finally:
            elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
            try:
                span.set_attribute("rag.latency_ms", elapsed_ms)
            except Exception:
                pass


def usage_attributes(message: Any) -> dict[str, int]:
    """Extract token counts from a LangChain message when the backend provides them."""
    attrs: dict[str, int] = {}
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        _put_int(attrs, "gen_ai.usage.input_tokens", usage.get("input_tokens"))
        _put_int(attrs, "gen_ai.usage.output_tokens", usage.get("output_tokens"))
        _put_int(attrs, "gen_ai.usage.total_tokens", usage.get("total_tokens"))
    meta = getattr(message, "response_metadata", None)
    if isinstance(meta, dict):
        _put_int(attrs, "gen_ai.usage.input_tokens", meta.get("prompt_eval_count"))
        _put_int(attrs, "gen_ai.usage.output_tokens", meta.get("eval_count"))
    return attrs


def _put_int(target: dict[str, int], key: str, value: Any) -> None:
    if value is None:
        return
    try:
        target[key] = int(value)
    except (TypeError, ValueError):
        return


def reset_for_tests() -> None:
    """Drop module tracer state so each test can attach a fresh in-memory exporter."""
    global _tracer, _meter, _query_counter, _ingest_counter, _configured, _sdk_ready, _providers
    _tracer = None
    _meter = None
    _query_counter = None
    _ingest_counter = None
    _configured = False
    _sdk_ready = False
    _providers = []
