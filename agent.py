"""
LangChain ReAct agent with formal tool definitions.

ReAct = Reasoning + Acting
Loop: Thought → Action → Observation → Thought → ... → Final Answer

Key difference from multi-agent-devops:
- Tools have JSON schemas (name, description, args) — LLM knows exactly what each tool does
- LangChain manages the ReAct loop — no manual JSON parsing
- Memory is handled by ConversationBufferMemory — not a custom sessions dict
"""

import os
import subprocess
import chromadb
from langchain_ollama import OllamaLLM
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

llm = OllamaLLM(
    model="llama3.2",
    base_url=OLLAMA_HOST,
    temperature=0
)

chroma = chromadb.PersistentClient(path="./vectordb")
collection = chroma.get_or_create_collection("docs")


# ── Tool definitions ─────────────────────────────────────────────────────────
# Each @tool decorated function becomes a LangChain tool with:
# - name: function name
# - description: docstring (shown to LLM so it knows when to use this tool)
# - args_schema: auto-generated from type hints

@tool
def search_runbooks(query: str) -> str:
    """
    Search internal DevOps runbooks and documentation for procedures,
    guidelines, and best practices. Use this when the question is about
    how to do something, what a process is, or company policies.
    """
    results = collection.query(query_texts=[query], n_results=3)
    if not results["documents"][0]:
        return "No relevant documentation found."
    return "\n\n".join(results["documents"][0])


@tool
def run_shell_command(command: str) -> str:
    """
    Run a read-only shell command to get live system information.
    Use this for questions about disk usage, memory, CPU, running processes,
    or any question requiring real-time system data.
    Only safe read-only commands are allowed (df, free, ps, uptime, top).
    """
    safe_prefixes = ("df", "free", "ps", "uptime", "top", "uname", "whoami", "cat /proc")
    if not any(command.strip().startswith(p) for p in safe_prefixes):
        return f"Command '{command}' not allowed. Only read-only system commands permitted."
    result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=10)
    return result.stdout or result.stderr


@tool
def check_service_health(service_name: str) -> str:
    """
    Check if a named service is currently running on this system.
    Use this when asked whether a specific service or process is up.
    """
    result = subprocess.run(
        f"pgrep -l {service_name}",
        shell=True, capture_output=True, text=True
    )
    if result.stdout:
        return f"{service_name} is running: {result.stdout.strip()}"
    return f"{service_name} is NOT running (no process found)"


TOOLS = [search_runbooks, run_shell_command, check_service_health]

# ── ReAct prompt ─────────────────────────────────────────────────────────────
# LangChain ReAct agents need this exact format:
# Thought / Action / Action Input / Observation / ... / Final Answer
REACT_PROMPT = PromptTemplate.from_template("""You are a DevOps expert assistant. Answer questions using the tools available.

You have access to these tools:
{tools}

Use this format EXACTLY:
Question: the input question
Thought: think about what to do
Action: the tool name (one of [{tool_names}])
Action Input: the input to the tool
Observation: the tool result
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: the final answer

Previous conversation:
{chat_history}

Question: {input}
Thought: {agent_scratchpad}""")


def build_agent_executor() -> AgentExecutor:
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=False
    )
    agent = create_react_agent(llm=llm, tools=TOOLS, prompt=REACT_PROMPT)
    return AgentExecutor(
        agent=agent,
        tools=TOOLS,
        memory=memory,
        verbose=True,           # prints Thought/Action/Observation loop
        max_iterations=5,       # prevent infinite loops
        handle_parsing_errors=True
    )
