"""Optional OpenTelemetry export to Splunk Observability Cloud or a local collector.

Off by default. Enable with OTEL_ENABLED=true. Never logs or exports access tokens,
document bodies, or LLM prompts. Query text is truncated and stripped of control
characters before it is stored as a span attribute.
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

_tracer = None
_meter = None
_query_counter = None
_ingest_counter = None
_configured = False
_providers: list[Any] = []


def is_enabled(settings: Settings | None = None) -> bool:
    if settings is not None:
        return bool(settings.otel_enabled)
    flag = os.environ.get("OTEL_ENABLED", "").strip().lower()
    return flag in {"1", "true", "yes", "on"}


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


def _endpoint_host(url: str | None) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    return parsed.netloc or ""


def _access_token_configured() -> bool:
    return bool(os.environ.get("SPLUNK_ACCESS_TOKEN", "").strip())


def _require_direct_ingest_token(settings: Settings) -> None:
    realm = (settings.splunk_realm or "").strip()
    if realm and not _access_token_configured():
        raise ValueError(
            "SPLUNK_ACCESS_TOKEN is required when OTEL_ENABLED=true and SPLUNK_REALM is set"
        )


def _apply_env_defaults(settings: Settings) -> None:
    os.environ.setdefault("OTEL_SERVICE_NAME", settings.otel_service_name)
    endpoint = (settings.otel_exporter_otlp_endpoint or "").strip()
    realm = (settings.splunk_realm or "").strip()
    if endpoint:
        os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint)
    elif not realm:
        os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4317")


def _configure_splunk_distro() -> bool:
    try:
        from splunk_otel import init_splunk_otel
    except ImportError:
        logger.info("splunk-opentelemetry not installed; using vanilla OTLP exporters")
        return False
    init_splunk_otel()
    from opentelemetry import metrics, trace

    global _tracer, _meter
    _tracer = trace.get_tracer(TRACER_NAME)
    _meter = metrics.get_meter(TRACER_NAME)
    logger.info("initialized Splunk OpenTelemetry distro")
    return True


def _otlp_headers() -> dict[str, str]:
    token = os.environ.get("SPLUNK_ACCESS_TOKEN", "").strip()
    if not token:
        return {}
    return {"X-SF-TOKEN": token}


def _configure_vanilla_sdk(*, span_exporter: Any | None = None) -> None:
    from opentelemetry import metrics, trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    resource = Resource.create(
        {
            "service.name": os.environ.get("OTEL_SERVICE_NAME", "rag-assistant"),
        }
    )
    provider = TracerProvider(resource=resource)
    if span_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    else:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "http://127.0.0.1:4317"
        try:
            exporter = OTLPSpanExporter(endpoint=endpoint, headers=_otlp_headers())
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except Exception:
            logger.exception("failed to create OTLP span exporter; using console exporter")
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        try:
            trace.set_tracer_provider(provider)
        except Exception:
            logger.debug("global TracerProvider already set; using local provider")
    _providers.append(provider)

    global _tracer, _meter
    _tracer = provider.get_tracer(TRACER_NAME)

    try:
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        if span_exporter is None:
            from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter

            endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "http://127.0.0.1:4317"
            reader = PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=endpoint, headers=_otlp_headers())
            )
            meter_provider = MeterProvider(resource=resource, metric_readers=[reader])
            metrics.set_meter_provider(meter_provider)
            _providers.append(meter_provider)
            _meter = meter_provider.get_meter(TRACER_NAME)
        else:
            _meter = metrics.get_meter(TRACER_NAME)
    except Exception:
        logger.exception("metrics provider not configured")
        _meter = metrics.get_meter(TRACER_NAME)

    if span_exporter is None:
        _try_logging_export(resource)


def _try_logging_export(resource: Any) -> None:
    try:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "http://127.0.0.1:4317"
        log_provider = LoggerProvider(resource=resource)
        log_provider.add_log_record_processor(
            BatchLogRecordProcessor(OTLPLogExporter(endpoint=endpoint, headers=_otlp_headers()))
        )
        set_logger_provider(log_provider)
        handler = LoggingHandler(level=logging.INFO, logger_provider=log_provider)
        logging.getLogger().addHandler(handler)
        _providers.append(log_provider)
    except Exception:
        logger.info("OTLP log exporter not attached")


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
    """Set up tracers/metrics. No-op unless enabled or a test exporter is passed."""
    global _configured, _tracer, _meter
    if _configured and not force:
        return _tracer is not None and span_exporter is None

    if span_exporter is not None:
        _apply_env_defaults(settings or Settings(otel_enabled=True, otel_service_name="rag-assistant-test"))
        _configure_vanilla_sdk(span_exporter=span_exporter)
        _init_instruments()
        _configured = True
        return True

    if settings is None:
        from rag_assistant.config import get_settings

        settings = get_settings()

    if not settings.otel_enabled:
        logger.info("OpenTelemetry disabled (set OTEL_ENABLED=true to export to Splunk)")
        _configured = True
        return False

    _require_direct_ingest_token(settings)
    _apply_env_defaults(settings)
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    logger.info(
        "enabling OpenTelemetry service=%s endpoint_host=%s realm=%s token_configured=%s",
        settings.otel_service_name,
        _endpoint_host(endpoint),
        settings.splunk_realm or "-",
        _access_token_configured(),
    )
    if not _configure_splunk_distro():
        _configure_vanilla_sdk()
    _init_instruments()
    _configured = True
    return True


def shutdown(timeout_millis: int = 5000) -> None:
    for provider in list(_providers):
        try:
            if hasattr(provider, "force_flush"):
                provider.force_flush(timeout_millis=timeout_millis)
            if hasattr(provider, "shutdown"):
                provider.shutdown()
        except Exception:
            logger.exception("telemetry provider shutdown failed")
    try:
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        if provider not in _providers and hasattr(provider, "force_flush"):
            provider.force_flush(timeout_millis=timeout_millis)
    except Exception:
        pass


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
    global _tracer, _meter, _query_counter, _ingest_counter, _configured, _providers
    _tracer = None
    _meter = None
    _query_counter = None
    _ingest_counter = None
    _configured = False
    _providers = []
