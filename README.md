# Argus - Agentic Research Orchestrator

Argus is a multi-agent research assistant built for deep-dive analysis.
Instead of answering in one shot like a normal RAG app, it plans the research, explores live web data, checks uploaded documents, and writes a clean report with an editor-style review loop.

## Why I built this

I wanted a project that feels practical for real research work and also strong for resume impact:
- Handles multi-step reasoning with agent state (LangGraph)
- Grounds answers with user documents (PDF/TXT/MD)
- Uses live web search for up-to-date context
- Produces readable, structured markdown reports

## How the agents work

1. **Planner Agent** - breaks the user question into focused sub-queries.
2. **Researcher Agent** - uses Tavily to fetch relevant web sources.
3. **Document Agent** - retrieves grounded context from uploaded/local files.
4. **Summarizer Agent** - converts raw evidence into concise bullets.
5. **Reporter Agent** - drafts the final academic-style report.
6. **Editor Agent** - critiques weak areas and can trigger another research pass.

## Tech stack

- **Orchestration:** LangGraph
- **LLM:** OpenAI models (`gpt-4o-mini` by default, configurable)
- **Web search:** Tavily
- **Vector store:** ChromaDB
- **UI:** Streamlit

## Quickstart

### 1) Create environment and install dependencies

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) Set environment variables

```bash
copy .env.example .env
```

Fill in:
- `OPENAI_API_KEY`
- `TAVILY_API_KEY`
- Optional: `ARGUS_MODEL` (default: `gpt-4o-mini`)

### 3) Run the Streamlit app

```bash
py -3.12 -m streamlit run app.py
```

### 4) Or run from CLI

```bash
python run_argus.py "Impact of 2026 EV Subsidies in India" --files path\to\notes.pdf
```

## MVP roadmap (2 weeks)

- **Day 1-3:** complete LangGraph state flow and API integrations
- **Day 4-7:** improve document parsing and retrieval quality
- **Day 8-10:** strengthen critic/editor loop for better factual reliability
- **Day 11-14:** polish Streamlit UX and deploy to Hugging Face Spaces

## What I want to improve next

- Better citation quality and source deduplication
- Parallel research + document retrieval for lower latency
- Automated evaluation for grounding and speed
- Optional Ollama/local-LLM mode for offline usage

