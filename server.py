import time
import logging
import uuid
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from agent import build_agent_executor, TOOLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

app = FastAPI(title="LangChain ReAct Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# One executor per app instance — memory persists across requests in the same process
executor = build_agent_executor()


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tools")
def list_tools():
    """List all tools the agent can use — useful for debugging and docs."""
    return [
        {
            "name": t.name,
            "description": t.description,
        }
        for t in TOOLS
    ]


@app.post("/ask")
def ask(body: Question):
    start = time.time()
    result = executor.invoke({"input": body.question})
    duration = round((time.time() - start) * 1000)
    logging.info(f"question={body.question!r} duration={duration}ms")
    return {
        "answer": result["output"],
        "duration_ms": duration
    }


@app.delete("/memory")
def clear_memory():
    """Clear conversation history — start fresh session."""
    executor.memory.clear()
    return {"status": "memory cleared"}


# ── OpenAI-compatible endpoint — lets Open WebUI treat this as a model ────────
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: Optional[str] = "langchain-agent"
    messages: List[ChatMessage]

@app.post("/v1/chat/completions")
def chat_completions(body: ChatRequest):
    question = body.messages[-1].content
    start = time.time()
    result = executor.invoke({"input": question})
    duration = round((time.time() - start) * 1000)
    logging.info(f"openai-compat question={question!r} duration={duration}ms")
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "model": "langchain-agent",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result["output"]},
            "finish_reason": "stop"
        }]
    }

@app.get("/v1/models")
def list_models():
    return {"data": [{"id": "langchain-agent", "object": "model"}]}
