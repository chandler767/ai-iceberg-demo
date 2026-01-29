# LangSmith Integration for Temporal Research Agents

This document describes the LangSmith observability integration added to the Temporal Interactive Deep Research Demo. LangSmith provides tracing, monitoring, and debugging capabilities across all agent activities in the multi-agent research pipeline.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [What is Tracked](#what-is-tracked)
4. [Configuration](#configuration)
5. [Dependencies](#dependencies)
6. [Files Modified](#files-modified)
7. [Files Created](#files-created)
8. [Integration Details](#integration-details)
9. [Viewing Traces in LangSmith](#viewing-traces-in-langsmith)
10. [Design Decisions](#design-decisions)

---

## Overview

The Temporal Research Agents application orchestrates a multi-agent pipeline for deep research. This integration instruments the entire pipeline with LangSmith tracing so that every agent execution, workflow activity, and API interaction is captured as a trace and viewable in the LangSmith dashboard.

The integration tracks three layers of the application:

- **Agent Orchestration Layer** (research manager): Traces for each agent in the pipeline -- triage, clarifying, planner, search, writer, image generation, and PDF generation agents.
- **Temporal Activity Layer** (workflow activities): Traces for knowledge graph operations, clarification processing, image generation, and PDF generation activities.
- **API Layer** (FastAPI backend): Traces for research lifecycle endpoints -- starting research, submitting clarification answers, and fetching results.

All tracing is non-fatal. If LangSmith is unavailable, misconfigured, or the API key is missing, the application runs without interruption.

---

## Architecture

This integration uses **two complementary tracing mechanisms**:

1. **LangSmith RunTree API** (direct): Fine-grained agent-level traces posted directly to LangSmith's REST API. These capture agent decisions, inputs/outputs, and research pipeline orchestration.

2. **OpenTelemetry + OTLP Export**: Temporal's `TracingInterceptor` automatically creates OpenTelemetry spans for all workflow executions, activity calls, signals, queries, and updates. These spans are exported to LangSmith via OTLP (HTTP).

```
                              LangSmith Cloud
                             /              \
                     REST API              OTLP Endpoint
                    (RunTree)         (/otel/v1/traces)
                        |                    |
            +-----------+----------+    +----+----+
            |           |          |    |         |
     FastAPI Backend  Activities  Research   Temporal
     (API endpoints)  (Tools)    Manager    Interceptor
            |           |          |    |         |
  api.start_research  check_kg   triage  WorkflowRun
  api.submit_answer   generate   planner ActivityExec
  api.get_result      process    search  SignalSend
                                 writer  UpdateExec
                                 image   QueryHandle
                                 pdf
```

### How RunTree Tracing Works

The integration uses the `langsmith` Python SDK's `RunTree` API to create and post trace events. Each traced operation creates a `RunTree` instance with:

- **name**: A descriptive event name (e.g., `planner_agent_start`, `api.start_research`)
- **run_type**: The LangSmith run type (`chain` for orchestration/API, `tool` for activities)
- **inputs**: Captured input data (queries, parameters, configuration)
- **outputs**: Result data (report lengths, success/failure, scores, counts)
- **tags**: Categorization labels for filtering (e.g., `activity`, `api`, `temporal`)
- **project_name**: LangSmith project for grouping (defaults to `temporal-research-agents`)

### How OpenTelemetry Tracing Works

The Temporal SDK includes `temporalio.contrib.opentelemetry.TracingInterceptor`, which automatically creates OpenTelemetry spans for:

- **Workflow starts**: Span for each `start_workflow()` call
- **Activity executions**: Span for each `execute_activity()` call (including model activities from the OpenAI Agents Plugin)
- **Workflow updates**: Span for `execute_update()` calls (start_research, provide_single_clarification)
- **Workflow queries**: Span for `query()` calls (get_status)
- **Workflow signals**: Span for `signal()` calls (end_workflow_signal)

These spans are exported to LangSmith via the OTLP HTTP exporter, which sends them to `https://api.smith.langchain.com/otel/v1/traces` with the LangSmith API key as an authentication header.

The OpenTelemetry setup uses:
- **`TracerProvider`** with a `Resource` identifying the service as the LangSmith project name
- **`BatchSpanProcessor`** for efficient batched export of spans
- **`OTLPSpanExporter`** (HTTP) configured with the LangSmith OTLP endpoint and API key header
- **`TracingInterceptor`** attached to both the Temporal client (in the backend) and worker

### Temporal Sandbox Considerations

The Temporal workflow sandbox restricts I/O operations in workflow code. To handle this:

- **Activities** (run outside the sandbox): Use `RunTree` directly with full tracing.
- **Research Manager** (runs inside the sandbox but imports through `workflow.unsafe.imports_passed_through()`): Uses a `_ls_log` helper method that wraps `RunTree` in a try/except block. If the sandbox blocks the HTTP call, the trace is silently dropped without affecting workflow execution.
- **FastAPI Backend** (no sandbox): Uses `RunTree` directly via the `_ls_trace_endpoint` helper.

---

## What is Tracked

### Agent Pipeline Events

These traces capture every step of the multi-agent research pipeline:

| Event Name | Agent | What's Captured |
|---|---|---|
| `research_pipeline_start` | -- | Query, trace ID, flow type (direct/clarifications) |
| `research_pipeline_complete` | -- | Report length, summary, search count, KG context used, image generated |
| `triage_agent_start` | Triage Agent | Query, agent name, model (gpt-4o-mini) |
| `triage_agent_complete` | Triage Agent | Outcome (needs_clarifications/direct_research), questions count |
| `clarification_check_start` | -- | Query, trace ID |
| `clarification_check_kg_hit` | -- | Query, outcome (knowledge_graph_exact_match) |
| `clarification_check_complete` | -- | Outcome, report length, search count |
| `research_with_clarifications_start` | -- | Original + enriched query, questions/responses count |
| `research_with_clarifications_complete` | -- | Report length, summary, KG context, image status |
| `planner_agent_start` | PlannerAgent | Query, agent name, model (gpt-4o) |
| `planner_agent_complete` | PlannerAgent | Number of searches planned, search terms list |
| `web_search_batch_start` | -- | Total searches count, all search terms |
| `web_search_batch_complete` | -- | Successful/failed search counts |
| `search_agent_complete` | Search Agent | Search term, reason, result length, success |
| `search_agent_error` | Search Agent | Search term, error message |
| `writer_agent_start` | WriterAgent | Query, model (o3-mini), search results count, input length |
| `writer_agent_complete` | WriterAgent | Report length, summary length, follow-up questions count |
| `imagegen_agent_start` | ImageGenAgent | Query, agent name, model (gpt-4o-mini) |
| `imagegen_agent_complete` | ImageGenAgent | Success, image path, description, non-retryable flag |
| `imagegen_agent_error` | ImageGenAgent | Error message |
| `pdfgen_agent_start` | PDFGeneratorAgent | Agent name, model, markdown length |
| `pdfgen_agent_complete` | PDFGeneratorAgent | Success, PDF path |
| `pdfgen_agent_error` | PDFGeneratorAgent | Error message |

### Knowledge Graph Events

These track the knowledge graph checks that determine whether to reuse prior research:

| Event Name | What's Captured |
|---|---|
| `kg_exact_match_check_start` | Query, min_score (0.8) |
| `kg_exact_match_check_complete` | Found (bool), similarity score, result ID |
| `kg_exact_match_check_error` | Error message |
| `kg_context_search_start` | Query, min_score (0.5), limit |
| `kg_context_search_complete` | Context found (bool), context length |
| `kg_context_search_error` | Error message |
| `knowledge_graph_exact_match_hit` | Query, summary (when match is returned from pipeline) |

### Temporal Activity Events

These trace the Temporal activities that run outside the workflow sandbox:

| Event Name | Tags | What's Captured |
|---|---|---|
| `check_kg_exact_match` | activity, temporal | Query, min_score, found, score, result_id, elapsed_s |
| `search_kg_context` | activity, temporal | Query, min_score, limit, context_found, context_length, elapsed_s |
| `process_clarification` | activity, temporal | Question index, total questions, question text, answer text, attempt |
| `generate_image` | activity, image-generation | Prompt, size, format, success, image_path, bytes, error |
| `generate_pdf` | activity, pdf-generation | Title, markdown_length, success, pdf_path, error |

### API Endpoint Events

These trace the FastAPI request/response lifecycle:

| Event Name | Tags | What's Captured |
|---|---|---|
| `api.start_research` | api, fastapi | Query, workflow_id, status, has_clarifications, questions_count, elapsed_s |
| `api.submit_answer` | api, fastapi | Workflow_id, question_index, answer, workflow_status, questions_remaining, elapsed_s |
| `api.get_result` | api, fastapi | Workflow_id, has_result, report_length, elapsed_s |

### Health Check

The `/api/health` endpoint now includes LangSmith status:

```json
{
  "status": "healthy",
  "langsmith_tracing": "enabled",
  "langsmith_project": "temporal-research-agents"
}
```

---

## Configuration

### Environment Variables

Add these to your `.env` file:

```bash
## LangSmith Observability Configuration
LANGSMITH_API_KEY='your-langsmith-api-key'
LANGSMITH_TRACING='true'
LANGSMITH_PROJECT='temporal-research-agents'
LANGSMITH_ENDPOINT='https://api.smith.langchain.com'
```

| Variable | Required | Default | Description |
|---|---|---|---|
| `LANGSMITH_API_KEY` | Yes | -- | Your LangSmith API key (starts with `lsv2_pt_`) |
| `LANGSMITH_TRACING` | No | `true` | Set to `false` to disable tracing |
| `LANGSMITH_PROJECT` | No | `temporal-research-agents` | Project name in LangSmith dashboard |
| `LANGSMITH_ENDPOINT` | No | `https://api.smith.langchain.com` | LangSmith API endpoint |

### Disabling Tracing

To disable LangSmith tracing without removing the integration:

```bash
LANGSMITH_TRACING='false'
```

Or simply remove/comment out the `LANGSMITH_API_KEY` line in `.env`.

---

## Dependencies

The following dependencies were added to `pyproject.toml`:

```
"langsmith>=0.1.0"
"opentelemetry-api>=1.11.1,<2"
"opentelemetry-sdk>=1.11.1,<2"
"opentelemetry-exporter-otlp-proto-http>=1.20.0"
```

These pull in the following packages (installed automatically):

| Package | Version | Purpose |
|---|---|---|
| `langsmith` | 0.6.6 | LangSmith SDK for creating and posting RunTree traces |
| `opentelemetry-api` | 1.39.1 | OpenTelemetry API for distributed tracing |
| `opentelemetry-sdk` | 1.39.1 | OpenTelemetry SDK with TracerProvider and span processing |
| `opentelemetry-exporter-otlp-proto-http` | 1.39.1 | OTLP HTTP exporter for sending spans to LangSmith |
| `opentelemetry-proto` | 1.39.1 | Protobuf definitions for OTLP protocol |
| `opentelemetry-exporter-otlp-proto-common` | 1.39.1 | Common OTLP exporter utilities |
| `opentelemetry-semantic-conventions` | 0.60b1 | Standard attribute naming conventions |
| `googleapis-common-protos` | 1.72.0 | Google protobuf definitions (used by OTLP) |
| `orjson` | 3.11.5 | Fast JSON serialization (used by langsmith) |
| `requests-toolbelt` | 1.0.0 | HTTP utilities (used by langsmith) |
| `uuid-utils` | 0.14.0 | UUID generation (used by langsmith) |
| `zstandard` | 0.25.0 | Compression (used by langsmith) |

To install:

```bash
uv sync
```

---

## Files Modified

### `pyproject.toml`
- Added `langsmith>=0.1.0` to the `dependencies` list.
- Added `opentelemetry-api>=1.11.1,<2`, `opentelemetry-sdk>=1.11.1,<2`, and `opentelemetry-exporter-otlp-proto-http>=1.20.0` for OpenTelemetry tracing.

### `.env`
- Added `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT`, and `LANGSMITH_ENDPOINT` configuration variables.

### `openai_agents/run_worker.py`
- Imported `init_langsmith` and `setup_otel_tracing` from the tracing module.
- Added LangSmith RunTree initialization call at worker startup.
- Added OpenTelemetry `TracingInterceptor` setup and attached it to the Temporal `Client.connect()` call via the `interceptors` parameter.
- Prints confirmation of both RunTree and OTel tracing status on boot.

### `openai_agents/workflows/research_agents/research_manager.py`
- Imported `langsmith.run_trees.RunTree` and `langsmith.traceable` inside `workflow.unsafe.imports_passed_through()` block (with fallback if langsmith is not installed).
- Added `_ls_log()` helper method to `InteractiveResearchManager` for posting trace events via `RunTree`. This method is non-fatal -- any errors are silently caught.
- Instrumented the following methods with trace events:
  - `_run_direct()`: `research_pipeline_start`, `knowledge_graph_exact_match_hit`, `research_pipeline_complete`
  - `run_with_clarifications_start()`: `clarification_check_start`, `clarification_check_kg_hit`, `triage_agent_start`, `triage_agent_complete`, `clarification_check_complete`
  - `run_with_clarifications_complete()`: `research_with_clarifications_start`, `research_with_clarifications_kg_hit`, `research_with_clarifications_complete`
  - `_check_knowledge_graph_for_exact_match()`: `kg_exact_match_check_start`, `kg_exact_match_check_complete`, `kg_exact_match_check_error`
  - `_search_knowledge_graph()`: `kg_context_search_start`, `kg_context_search_complete`, `kg_context_search_error`
  - `_plan_searches()`: `planner_agent_start`, `planner_agent_complete`
  - `_perform_searches()`: `web_search_batch_start`, `web_search_batch_complete`
  - `_search()`: `search_agent_complete`, `search_agent_error`
  - `_write_report()`: `writer_agent_start`, `writer_agent_complete`
  - `_generate_research_image()`: `imagegen_agent_start`, `imagegen_agent_complete`, `imagegen_agent_error`
  - `_generate_pdf_report()`: `pdfgen_agent_start`, `pdfgen_agent_complete`, `pdfgen_agent_error`

### `openai_agents/workflows/interactive_research_workflow.py`
- Added `time` import for measuring activity elapsed time.
- Added `langsmith.run_trees.RunTree` import with fallback.
- Added `_ls_trace_activity()` helper function for tracing Temporal activities.
- Instrumented activities:
  - `check_knowledge_graph_exact_match()`: Traces query, min_score, result (found/not found), score, elapsed time.
  - `search_knowledge_graph()`: Traces query, min_score, limit, context found/length, elapsed time.
  - `process_clarification()`: Traces question index, total questions, question text, answer, attempt number.

### `openai_agents/workflows/image_generation_activity.py`
- Added `os` and `time` imports.
- Added `langsmith.run_trees.RunTree` import with fallback.
- Added `_ls_trace()` helper function.
- Instrumented `generate_image()`: Traces prompt, size, format, success/failure, image path, bytes count, error.

### `openai_agents/workflows/pdf_generation_activity.py`
- Added `langsmith.run_trees.RunTree` import with fallback.
- Added `_ls_trace()` helper function.
- Instrumented `generate_pdf()`: Traces title, markdown length, success/failure, PDF path, error.

### `ui/backend/main.py`
- Added `time` and `os` imports.
- Added `init_langsmith` and `setup_otel_tracing` imports from tracing module.
- Added `langsmith.run_trees.RunTree` import with fallback.
- Added `_ls_trace_endpoint()` helper function for tracing API endpoints.
- Added LangSmith RunTree initialization at module level (runs on backend startup).
- Added OpenTelemetry `TracingInterceptor` setup at module level.
- Updated `get_temporal_client()` to include the OTel interceptor in `Client.connect(interceptors=[...])`.
- Instrumented API endpoints:
  - `POST /api/start-research`: Traces query, workflow_id, status, clarifications, elapsed time.
  - `POST /api/answer/{workflow_id}/{question_index}`: Traces workflow_id, question index, answer, status, remaining questions, elapsed time.
  - `GET /api/result/{workflow_id}`: Traces workflow_id, result presence, report length, elapsed time.
- Updated `GET /api/health` to include `langsmith_tracing` and `langsmith_project` fields.

---

## Files Created

### `openai_agents/tracing/__init__.py`
Package init that exports the public API of the tracing module:
- `init_langsmith()` -- Initialize the LangSmith client and set environment variables
- `get_langsmith_client()` -- Get the global LangSmith client instance
- `setup_otel_tracing()` -- Set up OpenTelemetry with OTLP exporter to LangSmith, returns TracingInterceptor
- `trace_agent_run()` -- Async context manager for tracing agent runs
- `trace_activity()` -- Sync context manager for tracing activities
- `trace_neo4j_op()` -- Async context manager for Neo4j memory traces
- `trace_knowledge_graph_op()` -- Async context manager for knowledge graph/RAG traces

### `openai_agents/tracing/langsmith_tracing.py`
Core tracing module (approximately 300 lines) containing:

- **`init_langsmith()`**: Initializes the LangSmith SDK by setting required environment variables (`LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`) and creating a `langsmith.Client` instance. Returns `True` on success, `False` if the API key is missing or initialization fails.
- **`setup_otel_tracing()`**: Sets up OpenTelemetry with a `TracerProvider`, `BatchSpanProcessor`, and `OTLPSpanExporter` (HTTP) configured to export spans to LangSmith's OTLP endpoint (`/otel/v1/traces`). Returns a `temporalio.contrib.opentelemetry.TracingInterceptor` instance that can be passed to `Client.connect()`, or `None` if setup fails.
- **`get_langsmith_client()`**: Returns the cached global `langsmith.Client` instance.
- **`is_tracing_enabled()`**: Returns whether tracing is currently active.
- **`_safe_serialize()`**: Safely serializes values for LangSmith metadata, handling truncation of large strings/lists/dicts to avoid payload size issues.
- **`trace_agent_run()`**: Async context manager that creates a `RunTree` span for agent executions. Captures inputs, outputs, elapsed time, and errors. Falls back gracefully if langsmith is unavailable.
- **`trace_activity()`**: Sync context manager for Temporal activities. Same structure as `trace_agent_run` but synchronous.
- **`trace_neo4j_op()`**: Async context manager specialized for Neo4j memory operations. Adds `neo4j` and `memory` tags.
- **`trace_knowledge_graph_op()`**: Async context manager specialized for RAG operations. Adds `neo4j`, `rag`, and `knowledge-graph` tags.

### `LANGSMITH_README.md`
This file -- comprehensive documentation of the integration.

---

## Integration Details

### Initialization Flow

Both entry points perform two initialization steps:

1. **LangSmith RunTree initialization** (`init_langsmith()`): Reads environment variables, creates a `langsmith.Client`, and sets the global `_tracing_enabled` flag. This enables the agent-level RunTree traces.

2. **OpenTelemetry initialization** (`setup_otel_tracing()`): Sets up the OTel `TracerProvider` with an `OTLPSpanExporter` pointing to LangSmith, and returns a `TracingInterceptor` that is passed to `Client.connect()`. This enables automatic Temporal workflow/activity span export.

**Worker startup** (`run_worker.py`):
```python
from openai_agents.tracing import init_langsmith, setup_otel_tracing

# RunTree-based agent traces
init_langsmith()

# OTel-based Temporal spans
otel_interceptor = setup_otel_tracing()
interceptors = [otel_interceptor] if otel_interceptor else []

client = await Client.connect(
    **config,
    interceptors=interceptors,
    plugins=[OpenAIAgentsPlugin(...)],
    data_converter=pydantic_data_converter,
)
```

**Backend startup** (`ui/backend/main.py`):
```python
from openai_agents.tracing import init_langsmith, setup_otel_tracing

# RunTree-based agent traces
init_langsmith()

# OTel-based Temporal spans
_otel_interceptor = setup_otel_tracing()

async def get_temporal_client():
    interceptors = [_otel_interceptor] if _otel_interceptor else []
    temporal_client = await Client.connect(
        **temporal_config,
        interceptors=interceptors,
        data_converter=pydantic_data_converter,
    )
```

### Trace Event Pattern

Every instrumented function follows this pattern:

```python
# Before the operation
self._ls_log("operation_start", {
    "input_field": value,
    "agent": "AgentName",
    "model": "model-name",
})

# ... perform the operation ...

# After the operation
self._ls_log("operation_complete", {
    "input_field": value,
    "output_field": result_value,
    "success": True,
})
```

The `_ls_log` method (in `InteractiveResearchManager`) and `_ls_trace_activity`/`_ls_trace_endpoint` helpers all follow the same structure:

1. Check if langsmith is available (import succeeded)
2. Create a `RunTree` with the event name, inputs, and project
3. Call `rt.end(outputs=...)` with the output data
4. Call `rt.post()` to send to LangSmith
5. Wrap everything in try/except to ensure failures are silent

### What a Typical Research Trace Looks Like

For a research query with clarifications, LangSmith will show the following sequence of events:

```
api.start_research (query="...")
  -> clarification_check_start
  -> kg_exact_match_check_start
  -> check_kg_exact_match (activity)
  -> kg_exact_match_check_complete (found=false)
  -> kg_context_search_start
  -> search_kg_context (activity)
  -> kg_context_search_complete (context_found=false)
  -> triage_agent_start (agent="Triage Agent", model="gpt-4o-mini")
  -> triage_agent_complete (outcome="needs_clarifications", questions_count=3)

api.submit_answer (question_index=0)
  -> process_clarification (activity)

api.submit_answer (question_index=1)
  -> process_clarification (activity)

api.submit_answer (question_index=2)
  -> process_clarification (activity)
  -> research_with_clarifications_start
  -> kg_exact_match_check_start
  -> check_kg_exact_match (activity)
  -> kg_exact_match_check_complete (found=false)
  -> imagegen_agent_start (agent="ImageGenAgent", model="gpt-4o-mini")
  -> kg_context_search_start
  -> search_kg_context (activity)
  -> kg_context_search_complete
  -> planner_agent_start (agent="PlannerAgent", model="gpt-4o")
  -> planner_agent_complete (searches_planned=12)
  -> web_search_batch_start (total_searches=12)
  -> search_agent_complete (x12, parallel)
  -> web_search_batch_complete (successful=11, failed=1)
  -> writer_agent_start (agent="WriterAgent", model="o3-mini")
  -> writer_agent_complete (report_length=4523)
  -> imagegen_agent_complete (success=true)
  -> research_with_clarifications_complete

api.get_result (workflow_id="...")
```

---

## Viewing Traces in LangSmith

### RunTree Traces (Agent-Level)

1. Go to [smith.langchain.com](https://smith.langchain.com)
2. Navigate to your project (default: `temporal-research-agents`)
3. Use the **Runs** tab to see all trace events
4. Filter by tags:
   - `activity` -- Temporal activity executions
   - `api` -- FastAPI endpoint traces
   - `image-generation` -- Image generation traces
   - `pdf-generation` -- PDF generation traces
   - `temporal` -- All Temporal-related traces
5. Click on any run to see its inputs, outputs, and timing

### OpenTelemetry Traces (Temporal Spans)

OTel spans from the Temporal interceptor appear as distributed traces in LangSmith. These automatically capture:

- **Workflow lifecycle**: `StartWorkflow`, `RunWorkflow` spans for each research workflow
- **Activity calls**: `StartActivity`, `RunActivity` spans for every activity execution (knowledge graph checks, image/PDF generation, clarification processing, and all LLM model calls from the OpenAI Agents Plugin)
- **Updates and queries**: `StartUpdate`, `HandleUpdate`, `HandleQuery` spans for interactive clarification flow
- **Signals**: `SignalWorkflow` spans for end_workflow_signal

The OTel spans include Temporal-specific attributes like `temporal.workflow.id`, `temporal.activity.type`, and `temporal.namespace`, giving full visibility into the Temporal execution model.

### Useful Filters

- **All agent decisions**: Filter by names containing `_agent_`
- **Knowledge graph operations**: Filter by names containing `kg_`
- **Failed operations**: Filter by names containing `_error`
- **Full research pipeline**: Filter by `research_pipeline_start` and `research_pipeline_complete`
- **Search performance**: Filter by `web_search_batch_complete` to see success/failure ratios
- **Temporal activities**: Filter OTel spans by `temporal.activity.type`
- **Specific workflow**: Filter OTel spans by `temporal.workflow.id`

---

## Design Decisions

### Why Both RunTree and OpenTelemetry

The integration uses both mechanisms because they capture different levels of detail:

- **OpenTelemetry (via TracingInterceptor)**: Automatically captures the Temporal execution model -- workflow starts, activity invocations, update/query/signal handling. This gives a structural view of what Temporal is doing, including retry attempts, timeouts, and the OpenAI Agents Plugin's model activity calls. No code changes are needed to capture these spans.

- **RunTree (direct LangSmith API)**: Captures agent-level semantic information that OTel can't see -- what query was passed to the planner agent, how many search terms it generated, which searches succeeded or failed, the report length, whether a knowledge graph hit was found. This requires explicit instrumentation but provides the "why" behind each step.

Together, they give a complete picture: OTel shows the infrastructure-level execution flow, and RunTree shows the AI agent decision-making.

### Why `RunTree` Instead of `@traceable`

The `@traceable` decorator from langsmith is the standard approach for instrumenting Python functions. However, in this application:

1. **Temporal Sandbox**: The research manager runs inside Temporal's workflow sandbox, which restricts I/O operations. The `@traceable` decorator's background HTTP posting might be blocked by the sandbox. Using `RunTree` with explicit `try/except` blocks provides more control over error handling.

2. **Decorator Stacking**: Temporal activities use `@activity.defn` and workflows use `@workflow.defn`. Stacking `@traceable` on these could cause ordering issues with Temporal's decorator processing.

3. **Non-Intrusive**: The `RunTree` approach ensures that a langsmith failure never prevents the application from running. Every trace call is wrapped in a try/except that silently catches all errors.

### Why Not Instrument Neo4j Directly

The Neo4j memory and RAG modules (`neo4j_memory.py`, `neo4j_rag.py`) were intentionally not instrumented per project requirements to keep the focus on the core agent pipeline. The knowledge graph operations are still traced at the research manager level and activity level, capturing the same data (queries, scores, results) without modifying the Neo4j modules.

### Trace Granularity

The integration traces at two levels:

1. **Start/Complete pairs**: For operations with meaningful duration (agent runs, search batches), both a `_start` and `_complete` event are posted. This captures timing and allows correlating inputs with outputs.

2. **Single events**: For quick decisions or error cases, a single event captures the full context.

This approach balances observability with overhead -- each `RunTree.post()` is an HTTP call to the LangSmith API, so excessive tracing should be avoided.
