from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag_engine import MultiAgentRAG

app = FastAPI(title="Multi-Agent RAG API")
rag = MultiAgentRAG()


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)
    top_k: int = Field(default=2, ge=1, le=5)


@app.get("/agents")
def list_agents():
    return {
        name: agent.system_prompt
        for name, agent in rag.agents.items()
    }


@app.post("/ask")
def ask_agent(req: QueryRequest):
    return rag.ask(req.query, top_k=req.top_k)