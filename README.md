# langchain-agent

A LangChain ReAct (Reasoning + Acting) agent with formal tool definitions, conversation memory, and a FastAPI interface. Demonstrates the tool-use pattern used in production LLM agent systems.

## How it works

```
Question
  └── ReAct loop (managed by LangChain AgentExecutor)
        Thought: what do I need to find out?
        Action: search_runbooks | run_shell_command | check_service_health
        Observation: tool result
        Thought: what does this tell me?
        ... (up to 5 iterations)
        Final Answer: synthesized response
```

## Tools

| Tool | Description | When used |
|---|---|---|
| `search_runbooks` | Vector search over internal docs (ChromaDB) | Procedural / policy questions |
| `run_shell_command` | Runs safe read-only shell commands | Live system data questions |
| `check_service_health` | Checks if a process is running | Service status questions |

## Key difference from basic LLM calls

Each tool has a **formal schema** — name, description, and typed parameters. The LLM reads these schemas and decides which tool to call and what input to pass. This is the same pattern as OpenAI function calling and LangChain's tool use.

Compare:
- **Basic LLM**: prompt → answer (LLM makes up system state)
- **ReAct agent**: prompt → plan → tool call → observe result → answer (grounded in real data)

## Run locally

**Prerequisites:** [Ollama](https://ollama.com) running with `llama3.2` pulled.

```bash
pip install -r requirements.txt
uvicorn server:app --reload --port 8000
```

```bash
# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much disk space is available?"}'

# List available tools
curl http://localhost:8000/tools

# Clear conversation memory
curl -X DELETE http://localhost:8000/memory
```

## Run with Docker

```bash
docker build -t langchain-agent .
docker run -p 8000:8000 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  langchain-agent
```

## Architecture decisions

- **`max_iterations=5`** — prevents infinite loops if the LLM gets stuck reasoning
- **`handle_parsing_errors=True`** — if LLM output doesn't match ReAct format, retries instead of crashing
- **`verbose=True`** — prints full Thought/Action/Observation chain to stdout (turn off in prod)
- **`ConversationBufferMemory`** — stores full conversation history. For long sessions, swap to `ConversationSummaryMemory` to keep token count bounded
- **Tool safety guard** — `run_shell_command` only allows safe read-only prefixes, rejects anything else

## Adding new tools

```python
from langchain_core.tools import tool

@tool
def query_database(sql: str) -> str:
    """Run a SELECT query against the metrics database. Read-only."""
    # implementation
    ...

TOOLS = [search_runbooks, run_shell_command, check_service_health, query_database]
```

The agent automatically discovers and uses the new tool based on its docstring.
