import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agents import BaseAgent, DocumentorAgent, MentorAgent, ReviewerAgent

KNOWLEDGE_BASE = [
    {"id": "doc_1", "agent": "mentor", "text": "Gradient boosting builds trees sequentially, where each tree corrects errors of the previous ones."},
    {"id": "doc_2", "agent": "mentor", "text": "Two-stage RecSys splits recommendation into fast retrieval (Two-Tower) and accurate ranking (CatBoost)."},
    {"id": "doc_3", "agent": "reviewer", "text": "Always use time-based split for sequential or user-interaction data to prevent data leakage."},
    {"id": "doc_4", "agent": "reviewer", "text": "Validate FastAPI inputs with Pydantic BaseModel to reject malformed payloads with 422 status."},
    {"id": "doc_5", "agent": "documentor", "text": "Docker image is built with 'docker build -t app .' and exposes port 8000 via Uvicorn."},
    {"id": "doc_6", "agent": "documentor", "text": "API endpoints: GET /recommend/{user_id} for RecSys and POST /predict for startup scoring."},
]

AGENT_PROFILES = {
    "mentor": "explain theory machine learning algorithm concept how boosting recsys works",
    "reviewer": "review code bug leakage validation pydantic best practices refactor",
    "documentor": "documentation docker endpoint api port deploy command architecture",
}


class MultiAgentRAG:
    def __init__(self):
        self.agents: dict[str, BaseAgent] = {
            "mentor": MentorAgent(),
            "reviewer": ReviewerAgent(),
            "documentor": DocumentorAgent(),
        }

        self.router_vec = TfidfVectorizer()
        self.agent_names = list(AGENT_PROFILES.keys())
        self.agent_matrix = self.router_vec.fit_transform(AGENT_PROFILES.values())

        self.kb_vec = TfidfVectorizer()
        self.kb_texts = [doc["text"] for doc in KNOWLEDGE_BASE]
        self.kb_matrix = self.kb_vec.fit_transform(self.kb_texts)

    def route(self, query: str) -> tuple[str, float]:
        q_vec = self.router_vec.transform([query])
        sims = cosine_similarity(q_vec, self.agent_matrix)[0]
        best_idx = int(np.argmax(sims))
        return self.agent_names[best_idx], float(sims[best_idx])

    def retrieve(self, query: str, agent_filter: str | None = None, top_k: int = 2) -> list[dict]:
        q_vec = self.kb_vec.transform([query])
        sims = cosine_similarity(q_vec, self.kb_matrix)[0]

        scored = []
        for idx, doc in enumerate(KNOWLEDGE_BASE):
            if agent_filter and doc["agent"] != agent_filter:
                continue
            scored.append((float(sims[idx]), doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"id": doc["id"], "score": round(score, 4), "text": doc["text"]}
            for score, doc in scored[:top_k]
        ]

    def ask(self, query: str, top_k: int = 2) -> dict:
        agent_name, confidence = self.route(query)
        context = self.retrieve(query, agent_filter=agent_name, top_k=top_k)
        agent = self.agents[agent_name]
        answer = agent.generate(query, context)

        return {
            "query": query,
            "routed_agent": agent_name,
            "router_confidence": round(confidence, 4),
            "sources": context,
            "answer": answer,
        }


if __name__ == "__main__":
    rag = MultiAgentRAG()
    print(rag.ask("How do I prevent data leakage in code?"))