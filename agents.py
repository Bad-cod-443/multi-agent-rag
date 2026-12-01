from abc import ABC, abstractmethod


class BaseAgent(ABC):
    name: str
    system_prompt: str

    @abstractmethod
    def generate(self, query: str, context: list[dict]) -> str:
        pass


class MentorAgent(BaseAgent):
    name = "mentor"
    system_prompt = "Explain ML concepts clearly with examples and trade-offs."

    def generate(self, query: str, context: list[dict]) -> str:
        top_doc = context[0]["text"]
        return (
            f"[Mentor] Concept breakdown for '{query}': {top_doc} "
            f"(Sources used: {[c['id'] for c in context]})"
        )


class ReviewerAgent(BaseAgent):
    name = "reviewer"
    system_prompt = "Audit code for data leakage, validation bugs, and production risks."

    def generate(self, query: str, context: list[dict]) -> str:
        checklist = " | ".join(doc["text"] for doc in context)
        return f"[Reviewer] Code audit checklist: {checklist}"


class DocumentorAgent(BaseAgent):
    name = "documentor"
    system_prompt = "Provide concise API specs, CLI commands, and deployment steps."

    def generate(self, query: str, context: list[dict]) -> str:
        specs = "\n- ".join(doc["text"] for doc in context)
        return f"[Documentor] Technical reference:\n- {specs}"