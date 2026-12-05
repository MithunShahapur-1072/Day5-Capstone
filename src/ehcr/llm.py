"""LLM access with SRE-controlled model routing: primary -> fallback -> offline extractive."""
from __future__ import annotations

from . import chaos
from .config import HP, SETTINGS


class LLMRouter:
    def __init__(self):
        self.live = bool(SETTINGS.anthropic_key)

    def model_for(self, route: str) -> str:
        if not self.live:
            return f"offline-extractive/{route}"
        return SETTINGS.primary_model if route == "primary" else SETTINGS.fallback_model

    def generate(self, route: str, system_prompt: str, question: str, context: str) -> str | None:
        """Returns model text, or None when running offline (caller then uses the extractive synthesiser).
        Raises chaos.RateLimitError on HTTP 429 (real or injected)."""
        if route == "primary":
            chaos.maybe("llm")
        if not self.live:
            return None
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(model=self.model_for(route), temperature=HP.synthesis_temperature, max_tokens=900,
                            timeout=25, max_retries=0)
        try:
            msg = llm.invoke([SystemMessage(content=system_prompt),
                              HumanMessage(content=f"CONTEXT (verified graph triples):\n{context}\n\nQUESTION: {question}\n\n"
                                                   "Answer as bullet lines starting with '- '. Each line must end with "
                                                   "[Source: Doc_ID | Edge_ID] copied from the context.")])
        except Exception as e:
            if "429" in str(e) or "rate" in type(e).__name__.lower():
                raise chaos.RateLimitError(str(e)) from e
            raise
        c = msg.content
        return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))
