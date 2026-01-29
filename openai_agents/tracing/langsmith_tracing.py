"""
LangSmith Tracing Module for Research Agent Pipeline
=====================================================
Provides LangSmith observability across the multi-agent research system.

Tracks:
- Agent executions (triage, clarifying, planner, search, writer, imagegen, pdfgen)
- Temporal workflow activities (knowledge graph, clarification processing)
- Neo4j memory operations (conversation CRUD, message persistence)
- Neo4j RAG operations (embedding generation, vector search, indexing)
- FastAPI endpoint requests (research lifecycle)

Environment Variables:
- LANGSMITH_API_KEY: LangSmith API key (required)
- LANGSMITH_TRACING: Enable/disable tracing (default: "true")
- LANGSMITH_PROJECT: Project name in LangSmith (default: "temporal-research-agents")
- LANGSMITH_ENDPOINT: LangSmith API endpoint (default: https://api.smith.langchain.com)
"""

import functools
import logging
import os
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# LangSmith configuration
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true").lower() == "true"
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "temporal-research-agents")
LANGSMITH_ENDPOINT = os.getenv(
    "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
)

# Global client instance
_langsmith_client = None
_tracing_enabled = False


def init_langsmith() -> bool:
    """
    Initialize LangSmith tracing. Call this at application startup
    (both worker and backend).

    Sets environment variables required by the langsmith SDK and
    verifies the connection.

    Returns:
        True if LangSmith was initialized successfully, False otherwise.
    """
    global _langsmith_client, _tracing_enabled

    if not LANGSMITH_API_KEY:
        logger.info("LangSmith tracing disabled - LANGSMITH_API_KEY not set")
        return False

    if not LANGSMITH_TRACING:
        logger.info("LangSmith tracing disabled - LANGSMITH_TRACING is not 'true'")
        return False

    try:
        # Set environment variables for the langsmith SDK
        os.environ["LANGSMITH_API_KEY"] = LANGSMITH_API_KEY
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT
        os.environ["LANGSMITH_ENDPOINT"] = LANGSMITH_ENDPOINT

        from langsmith import Client

        _langsmith_client = Client()
        _tracing_enabled = True
        logger.info(
            f"LangSmith tracing initialized - project: {LANGSMITH_PROJECT}, "
            f"endpoint: {LANGSMITH_ENDPOINT}"
        )
        return True
    except Exception as e:
        logger.error(f"Failed to initialize LangSmith: {e}")
        _tracing_enabled = False
        return False


def get_langsmith_client():
    """Get the global LangSmith client instance."""
    return _langsmith_client


def is_tracing_enabled() -> bool:
    """Check if LangSmith tracing is currently enabled."""
    return _tracing_enabled


def setup_otel_tracing():
    """
    Set up OpenTelemetry tracing with OTLP HTTP exporter to LangSmith.

    Configures a TracerProvider with a BatchSpanProcessor that exports
    spans to LangSmith's OTLP endpoint. Returns a Temporal TracingInterceptor
    that can be passed to Client.connect(interceptors=[...]).

    Returns:
        TracingInterceptor instance, or None if setup fails.
    """
    if not LANGSMITH_API_KEY:
        logger.info(
            "OpenTelemetry tracing disabled - LANGSMITH_API_KEY not set"
        )
        return None

    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from temporalio.contrib.opentelemetry import TracingInterceptor

        # LangSmith OTLP endpoint
        otlp_endpoint = f"{LANGSMITH_ENDPOINT}/otel/v1/traces"
        otlp_headers = {
            "x-api-key": LANGSMITH_API_KEY,
        }

        resource = Resource.create(
            {
                "service.name": LANGSMITH_PROJECT,
                "service.version": "1.0.0",
            }
        )

        provider = TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(
            endpoint=otlp_endpoint,
            headers=otlp_headers,
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))
        otel_trace.set_tracer_provider(provider)

        interceptor = TracingInterceptor()
        logger.info(
            f"OpenTelemetry tracing initialized - exporting to {otlp_endpoint}"
        )
        return interceptor

    except ImportError as e:
        logger.warning(f"OpenTelemetry packages not available: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to set up OpenTelemetry tracing: {e}")
        return None


def _safe_serialize(value: Any) -> Any:
    """Safely serialize a value for LangSmith metadata."""
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe_serialize(v) for v in value[:10]]  # Limit list size
    if isinstance(value, dict):
        return {k: _safe_serialize(v) for k, v in list(value.items())[:20]}
    return str(value)[:500]  # Truncate long strings


@asynccontextmanager
async def trace_agent_run(
    agent_name: str,
    run_type: str = "chain",
    inputs: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    tags: Optional[list] = None,
):
    """
    Async context manager for tracing agent runs in LangSmith.

    Usage:
        async with trace_agent_run("PlannerAgent", inputs={"query": q}) as run:
            result = await Runner.run(agent, input_str)
            run["outputs"] = {"plan": result}

    Args:
        agent_name: Name of the agent being traced
        run_type: LangSmith run type (chain, llm, tool, etc.)
        inputs: Input data for the trace
        metadata: Additional metadata to attach
        tags: Tags for filtering in LangSmith
    """
    if not _tracing_enabled:
        run_data = {"outputs": {}}
        yield run_data
        return

    try:
        from langsmith import traceable
        from langsmith.run_trees import RunTree

        run_tree = RunTree(
            name=agent_name,
            run_type=run_type,
            inputs=_safe_serialize(inputs) or {},
            extra={"metadata": _safe_serialize(metadata) or {}},
            tags=tags or [],
            project_name=LANGSMITH_PROJECT,
        )

        start_time = time.time()
        run_data = {"outputs": {}, "run_tree": run_tree}
        error = None

        try:
            yield run_data
        except Exception as e:
            error = e
            raise
        finally:
            elapsed = time.time() - start_time
            outputs = _safe_serialize(run_data.get("outputs", {}))
            if outputs:
                run_tree.end(outputs=outputs)
            else:
                run_tree.end(outputs={"elapsed_seconds": round(elapsed, 3)})
            if error:
                run_tree.end(error=str(error))
            run_tree.post()

    except ImportError:
        logger.warning("langsmith not installed, skipping trace")
        yield {"outputs": {}}
    except Exception as e:
        logger.debug(f"LangSmith trace error (non-fatal): {e}")
        yield {"outputs": {}}


@contextmanager
def trace_activity(
    activity_name: str,
    run_type: str = "tool",
    inputs: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    tags: Optional[list] = None,
):
    """
    Sync context manager for tracing Temporal activities.

    Usage:
        with trace_activity("generate_image", inputs={"prompt": p}) as run:
            result = do_work()
            run["outputs"] = {"path": result.path}

    Args:
        activity_name: Name of the activity
        run_type: LangSmith run type
        inputs: Input data
        metadata: Additional metadata
        tags: Tags for filtering
    """
    if not _tracing_enabled:
        yield {"outputs": {}}
        return

    try:
        from langsmith.run_trees import RunTree

        run_tree = RunTree(
            name=activity_name,
            run_type=run_type,
            inputs=_safe_serialize(inputs) or {},
            extra={"metadata": _safe_serialize(metadata) or {}},
            tags=tags or [],
            project_name=LANGSMITH_PROJECT,
        )

        start_time = time.time()
        run_data = {"outputs": {}, "run_tree": run_tree}
        error = None

        try:
            yield run_data
        except Exception as e:
            error = e
            raise
        finally:
            elapsed = time.time() - start_time
            outputs = _safe_serialize(run_data.get("outputs", {}))
            if outputs:
                run_tree.end(outputs=outputs)
            else:
                run_tree.end(outputs={"elapsed_seconds": round(elapsed, 3)})
            if error:
                run_tree.end(error=str(error))
            run_tree.post()

    except ImportError:
        logger.warning("langsmith not installed, skipping trace")
        yield {"outputs": {}}
    except Exception as e:
        logger.debug(f"LangSmith trace error (non-fatal): {e}")
        yield {"outputs": {}}


@asynccontextmanager
async def trace_neo4j_op(
    operation_name: str,
    inputs: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
):
    """
    Async context manager for tracing Neo4j memory operations.

    Tracks conversation CRUD, message persistence, and result storage
    following the same patterns as the Neo4j memory module.

    Args:
        operation_name: Name of the Neo4j operation (e.g., "create_conversation")
        inputs: Input parameters for the operation
        metadata: Additional context (workflow_id, message_type, etc.)
    """
    tags = ["neo4j", "memory"]
    async with trace_agent_run(
        agent_name=f"neo4j.memory.{operation_name}",
        run_type="tool",
        inputs=inputs,
        metadata=metadata,
        tags=tags,
    ) as run:
        yield run


@asynccontextmanager
async def trace_knowledge_graph_op(
    operation_name: str,
    inputs: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
):
    """
    Async context manager for tracing Neo4j RAG / knowledge graph operations.

    Tracks embedding generation, vector search, indexing, and similarity
    matching following the same patterns as the Neo4j RAG module.

    Args:
        operation_name: Name of the operation (e.g., "vector_search", "index_result")
        inputs: Input parameters
        metadata: Additional context (scores, dimensions, etc.)
    """
    tags = ["neo4j", "rag", "knowledge-graph"]
    async with trace_agent_run(
        agent_name=f"neo4j.rag.{operation_name}",
        run_type="tool",
        inputs=inputs,
        metadata=metadata,
        tags=tags,
    ) as run:
        yield run
