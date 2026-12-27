"""Model clients for the LLM benchmark.

Two implementations of one small interface, ``complete(messages, tools)``:

``OpenAIChat``   a real model over the OpenAI API, with token usage recorded
                 from the API's own ``usage`` field rather than estimated.
``ScriptedLLM``  a deterministic stand-in that follows the same role rules
                 with keyword logic. It exists so the benchmark's plumbing is
                 tested in CI without a key. Its numbers measure the harness,
                 never a model, and the CLI labels them that way.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

#: USD per million tokens (input, output). List prices at the time of writing;
#: override with --price-in/--price-out. A model missing here reports cost NaN
#: rather than a guess.
PRICES: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
}


@dataclass
class ToolRequest:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class Completion:
    text: str
    tool_calls: List[ToolRequest] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OpenAIChat:
    """Async OpenAI chat completions with tool calling."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0,
                 max_tokens: int = 300, api_key: Optional[str] = None) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.name = f"openai({model})"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = AsyncOpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"],
                                   max_retries=6)

    async def complete(self, messages: List[Dict[str, Any]],
                       tools: List[Dict[str, Any]]) -> Completion:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        response = await self._client.chat.completions.create(**kwargs)
        msg = response.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolRequest(tc.id, tc.function.name, args))
        usage = response.usage
        return Completion(
            text=(msg.content or "").strip(),
            tool_calls=calls,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )


# ---------------------------------------------------------------- scripted

_CODE = re.compile(r"\b(?:RF|TRK|AC|FB)-\d{5}\b")
_ORDER = re.compile(r"\bORD-\d{5}\b")
_EMAIL = re.compile(r"\b[\w.]+@example\.com\b")

_KEYWORDS = {
    "payment": ("billed", "charge", "money", "refund", "declined", "card"),
    "delivery": ("arrive", "tracking", "parcel", "delivered", "door"),
    "account": ("log in", "password", "phone number", "locked", "delete my account"),
    "feedback": ("packaging", "thank", "size guide", "crashing", "suggest"),
}
_TOOL = {"payment": "get_transaction", "delivery": "get_shipment",
         "account": "get_account", "feedback": "record_feedback"}
_ROLE_CATEGORY = {"payments": "payment", "shipping": "delivery",
                  "accounts": "account", "feedback": "feedback"}


def _classify(text: str) -> str:
    low = text.lower()
    # Feedback first: "thank the driver" mentions delivery but is feedback.
    for cat in ("feedback", "account", "payment", "delivery"):
        if any(k in low for k in _KEYWORDS[cat]):
            return cat
    return "feedback"


class ScriptedLLM:
    """Deterministic, keyless model that obeys the role prompts."""

    name = "scripted (no model)"
    model = "scripted"

    async def complete(self, messages: List[Dict[str, Any]],
                       tools: List[Dict[str, Any]]) -> Completion:
        system = messages[0]["content"]
        user = messages[1]["content"]
        role = re.search(r"ROLE: (\w+)", system).group(1)  # type: ignore[union-attr]
        tool_results = [m["content"] for m in messages if m.get("role") == "tool"]
        trigger = user.split("\n", 1)[0]
        tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4

        def done(text: str) -> Completion:
            return Completion(text, prompt_tokens=tokens, completion_tokens=20)

        def call(name: str, args: Dict[str, Any]) -> Completion:
            return Completion("", [ToolRequest(f"c{len(messages)}", name, args)],
                              prompt_tokens=tokens, completion_tokens=15)

        known = _CODE.findall(user + " ".join(tool_results))
        message = user.split("CUSTOMER MESSAGE:", 1)[-1].split("\nSHARED NOTES:")[0]
        category = _classify(message)
        key = (_EMAIL.findall(message) or _ORDER.findall(message) or [""])[0]
        ticket = (re.findall(r"\bT\d{2}\b", user) or [""])[0]

        if role == "triage":
            if "NEW TICKET" not in trigger and "ORCHESTRATOR TURN" not in trigger:
                return done("SKIP")
            return done(json.dumps({"category": category, "summary": "classified"}))

        if role in _ROLE_CATEGORY:
            mine = _ROLE_CATEGORY[role]
            if f"[{role}]" in user or category != mine:
                return done("SKIP")
            if "REPLY" in trigger:
                return done("SKIP")
            if not tool_results:
                return call(_TOOL[mine], {"order_id": key} if mine != "account"
                            else {"email": key})
            return done(f"Finding: reference {known[0] if known else 'none'}")

        if role == "responder":
            if "FINDING" not in trigger and "ORCHESTRATOR TURN" not in trigger:
                return done("SKIP")
            if known:
                return done(f"Dear customer, your reference is {known[0]}.")
            searched = any('"shared_memory"' in r for r in tool_results)
            names = {t["function"]["name"] for t in tools}
            if "search_shared_memory" in names and not searched:
                return call("search_shared_memory", {"query": f"ticket {ticket}"})
            return call(_TOOL[category], {"order_id": key} if category != "account"
                        else {"email": key})

        return done("SKIP")
