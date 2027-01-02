"""Model selection for the crew.

``build_llm`` returns a real provider when a key is configured. With ``LLM_PROVIDER=offline``
it returns ``ScriptedLLM``, a deterministic stub that drives the same agents and the same
tools so the crew can be demonstrated and tested with no key and no network.

ScriptedLLM is a test double, not a language model. It follows a fixed plan per agent role.
Judge the agent design by a run against a real provider.
"""

from __future__ import annotations

import json
import re
from typing import Any

from crewai import LLM, BaseLLM

from .config import Settings


def build_llm(settings: Settings, toolset: Any | None = None) -> BaseLLM:
    provider = settings.llm_provider
    if provider == "offline":
        return ScriptedLLM(model="offline", toolset=toolset)
    if provider == "anthropic":
        return LLM(model=settings.llm_model, api_key=settings.anthropic_api_key or None)
    if provider == "azure":
        if not settings.azure_base_url:
            raise ValueError(
                "AZURE_BASE_URL is required, e.g. https://<resource>.openai.azure.com/openai/v1/"
            )
        return LLM(
            model=settings.llm_model,
            api_key=settings.azure_api_key or None,
            base_url=settings.azure_base_url,
        )
    return LLM(model=settings.llm_model, api_key=settings.openai_api_key or None)


def _react(action: str, payload: dict[str, Any], thought: str) -> str:
    return f"Thought: {thought}\nAction: {action}\nAction Input: {json.dumps(payload)}"


def _final(text: str) -> str:
    return f"Thought: I have what I need.\nFinal Answer: {text}"


class ScriptedLLM(BaseLLM):
    """Deterministic stand-in that exercises the real agents and the real tools."""

    model: str = "offline"
    toolset: Any = None
    question: str = ""
    seen: list[str] = []

    def supports_function_calling(self) -> bool:
        return False

    def get_input_tokens_count(
        self,
        messages: Any,
        tools: list[dict[str, Any]] | None = None,
        response_model: Any | None = None,
    ) -> int:
        """Count input characters as tokens for the offline stand-in.

        The base class logs a warning every time it falls back to estimating, which on
        a full run means one line per agent step and twenty lines of noise before the
        report. There is no provider here and no native counter to consult, so the
        estimate is made directly rather than warning that it had to be.
        """
        return (len(self._text(messages)) + 3) // 4

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _text(messages: str | list[dict[str, Any]]) -> str:
        if isinstance(messages, str):
            return messages
        return "\n".join(m.get("content", "") for m in messages if isinstance(m, dict))

    @staticmethod
    def _role(from_agent: Any) -> str:
        return (getattr(from_agent, "role", "") or "").lower()

    def _retrieved(self) -> dict[str, Any]:
        return getattr(self.toolset, "retrieved", {}) or {}

    def _mark(self, token: str) -> bool:
        """True the first time a step is reached, so each tool runs once per run."""
        if token in self.seen:
            return False
        self.seen.append(token)
        return True

    # -- the scripted plan --------------------------------------------------

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: Any | None = None,
    ) -> str:
        prompt = self._text(messages)
        role = self._role(from_agent)
        if not self.question:
            match = re.search(r"Research question:\s*(.+)", prompt)
            if match:
                self.question = match.group(1).strip().splitlines()[0]

        if "scout" in role:
            if self._mark("search"):
                return _react(
                    "search_literature",
                    {"query": self.question or "telemonitoring", "limit": 5},
                    "I will search the literature for this question.",
                )
            found = self._retrieved()
            listing = "; ".join(f"{p}: {a.title}" for p, a in found.items()) or "nothing found"
            return _final(f"Retrieved {len(found)} articles. {listing}")

        if "analyst" in role:
            for pmid in self._retrieved():
                if self._mark(f"extract:{pmid}"):
                    return _react(
                        "extract_statements",
                        {"pmid": pmid},
                        f"I will read what PMID {pmid} states.",
                    )
            return _final(
                "Extracted the stated results and conclusions for every retrieved article."
            )

        if "checker" in role:
            for pmid, article in self._retrieved().items():
                from .extraction import extract_findings

                for index, finding in enumerate(extract_findings(article, 2)):
                    if self._mark(f"verify:{pmid}:{index}"):
                        return _react(
                            "verify_claim",
                            {"claim": finding.statement, "pmid": pmid},
                            "I will check this claim against the abstract it cites.",
                        )
            return _final("Checked every candidate claim against its cited abstract.")

        titles = [a.title for a in self._retrieved().values()][:3]
        joined = "; ".join(titles) if titles else "the retrieved sources"
        return _final(
            f"The evidence on {self.question or 'this question'} comes from {joined}. "
            "Only claims that passed verification against their cited abstract are reported; "
            "the rest are listed as flagged for a reviewer."
        )
