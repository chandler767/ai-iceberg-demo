# LangSmith Observability Demo with OpenAI Agents

A demo application for testing LangSmith's observability features with a multi-agent research workflow built on Temporal and the OpenAI Agents SDK.

## What This Demo Shows

- **LLM Call Tracing**: All agent LLM calls are captured with `run_type="llm"` in LangSmith
- **Latency Tracking**: Each LLM call includes timing information
- **Multi-Agent Workflows**: See how multiple agents (Triage, Planner, Search, Writer) interact
- **Token Usage**: Track token consumption across agents

## Prerequisites

1. **Python 3.10+**
2. **Temporal Server** - Running locally or on Temporal Cloud
3. **OpenAI API Key** - For the agents
4. **LangSmith API Key** - For observability (get one at [smith.langchain.com](https://smith.langchain.com))

## Quick Start

### 1. Install Dependencies

```bash
# Clone the repo
git clone <repo-url>
cd ai-iceberg-demo

# Install dependencies
uv sync
```

> If uv is not installed, see [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

### 2. Configure Environment

Copy the sample environment file and add your API keys:

```bash
cp .env-sample .env
```

Edit `.env` with your keys:

```bash
# Required
OPENAI_API_KEY='your-openai-api-key'

# LangSmith (required for observability)
LANGSMITH_API_KEY='your-langsmith-api-key'
LANGSMITH_TRACING='true'
LANGSMITH_PROJECT='temporal-research-agents'
```

### 3. Start Temporal Server

```bash
# Install Temporal CLI if needed
curl -sSf https://temporal.download/cli.sh | sh

# Start the server
temporal server start-dev
```

### 4. Start the Worker

```bash
uv run openai_agents/run_worker.py
```

You should see:
```
LangSmith tracing enabled for worker
Starting worker...
```

### 5. Start the UI

In another terminal:

```bash
uv run ui/backend/main.py
```

The app will be available at http://localhost:8234

### 6. Run a Query

1. Open http://localhost:8234 in your browser
2. Enter a research query (e.g., "What are the latest developments in quantum computing?")
3. Answer any clarifying questions
4. Wait for the research report to generate

### 7. View in LangSmith

1. Go to [smith.langchain.com](https://smith.langchain.com)
2. Navigate to your project (`temporal-research-agents`)
3. Click on the **LLM Calls** tab to see all LLM interactions
4. Each call shows:
   - Agent name and model (e.g., "Triage Agent (gpt-4o-mini)")
   - Latency
   - Input/output content
   - Token usage (when available)

## Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  Triage Agent   │ ──► Decides if clarification needed
│  (gpt-4o-mini)  │
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ Planner Agent   │ ──► Creates search plan
│  (gpt-4o-mini)  │
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Search Agent   │ ──► Executes web searches (parallel)
│  (gpt-4o-mini)  │
└─────────────────┘
    │
    ▼
┌─────────────────┐
│  Writer Agent   │ ──► Generates final report
│    (o3-mini)    │
└─────────────────┘
    │
    ▼
Research Report + PDF
```

## LangSmith Integration

The application uses two complementary tracing mechanisms for LangSmith observability:

1. **LLM Call Tracing** - Uses LangSmith's `RunTree` API to capture each agent's LLM call with `run_type="llm"`. Since the OpenAI Agents SDK runs within Temporal's workflow sandbox (which blocks automatic instrumentation), each agent call is explicitly wrapped in `research_manager.py`. This captures the agent name, model, input prompt, output response, and latency for the Triage, Planner, Search, Writer, ImageGen, and PDF Generator agents.

2. **OpenTelemetry Spans** - Uses Temporal's `TracingInterceptor` with an OTLP exporter to send workflow and activity execution spans to LangSmith. This provides visibility into the Temporal orchestration layer.

Both systems initialize at worker startup, and all tracing is non-fatal so the application runs normally if LangSmith is unavailable.

## Troubleshooting

**"LangSmith tracing not configured"**
- Ensure `LANGSMITH_API_KEY` is set in your `.env` file
- Ensure `LANGSMITH_TRACING='true'`

**No LLM calls showing in LangSmith**
- Check the worker logs for `[LangSmith] Posted LLM trace for...` messages
- Verify your project name matches in LangSmith dashboard

**Workflow errors**
- Check that Temporal server is running (`temporal server start-dev`)
- Verify `OPENAI_API_KEY` is set and has sufficient quota

## License

MIT License
