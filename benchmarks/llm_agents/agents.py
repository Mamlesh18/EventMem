"""The six LLM agents and the turn loop they all share.

Fairness contract: every memory architecture runs these exact roles, with the
same prompts, the same tools, the same model and the same tickets. The only
thing an architecture changes is *how information reaches an agent* and
therefore what is in the agent's prompt when it wakes:

    eventmem     pushed notes that matched the agent's subscription
    broadcast    every note anyone wrote
    on_demand    nothing, plus a search_shared_memory tool
    no_sharing   nothing

Each role decides for itself whether a turn needs it, and answers ``SKIP``
when it does not. A turn that ends in SKIP is a wasted wakeup: a model call
paid for nothing. That is the cost a selective router exists to avoid, and
here it is measured in real tokens instead of simulated sleep.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from .dataset import CATEGORIES, SEARCH_SCHEMA, SPECIALIST_FOR, TOOL_FOR, TOOL_SCHEMAS
from .llm import Completion

_TEAM = (
    "You are one agent in a customer-support team: triage, four specialists "
    "(payments, shipping, accounts, feedback) and a responder. Each turn tells "
    "you what woke you (TRIGGER), the customer message, and any SHARED NOTES you "
    "have received from teammates. If the turn needs nothing from you, output "
    "exactly SKIP and nothing else. Never redo work a shared note shows is "
    "already done."
)

_SEARCH_HINT = (
    " You can call search_shared_memory to read notes your teammates have "
    "written; they are not shown to you otherwise. Search it before calling any "
    "lookup tool, so you do not repeat a teammate's work."
)


@dataclass(frozen=True)
class Role:
    agent_id: str
    kind: str  # "triage" | "specialist" | "responder"
    category: Optional[str] = None
    tools: Tuple[str, ...] = ()

    def system_prompt(self, can_search: bool) -> str:
        if self.kind == "triage":
            body = (
                "ROLE: triage\nYou classify new tickets. Act only when the TRIGGER "
                "is NEW TICKET or ORCHESTRATOR TURN; for any other trigger output "
                "SKIP. Answer with JSON only: {\"category\": \"payment|delivery|"
                "account|feedback\", \"summary\": \"<one sentence>\"}. payment = "
                "charges, refunds, billing. delivery = shipping, tracking, missing "
                "parcels. account = login, security, personal data. feedback = "
                "compliments, complaints or suggestions with nothing to fix on the "
                "case."
            )
        elif self.kind == "specialist":
            tool = TOOL_FOR[self.category or ""]
            body = (
                f"ROLE: {self.agent_id}\nYou handle {self.category} tickets only. "
                f"Act when the ticket is a {self.category} ticket (a triage note "
                "says so, or the customer message clearly is one) and there is no "
                f"note from [{self.agent_id}] for this ticket yet. Then call {tool} "
                "once and report the result in one or two sentences, including the "
                "exact reference it returns. In every other case, including a "
                "REPLY SENT trigger, output SKIP."
            )
        else:
            body = (
                "ROLE: responder\nYou write the final reply to the customer. Act "
                "only when the TRIGGER is SPECIALIST FINDING or ORCHESTRATOR TURN; "
                "otherwise output SKIP. The reply must contain the exact reference "
                "code for the case (refund reference, tracking number, account case "
                "id or feedback id). If a shared note already gives it, use it and "
                "call no tool. Otherwise obtain it yourself with the matching "
                "lookup tool. Every ticket gets a reply, feedback tickets included (thank "
                "the customer and give the feedback id). Write 2-4 plain sentences "
                "with no placeholders."
            )
        return f"{_TEAM}\n\n{body}" + (_SEARCH_HINT if can_search else "")


ROLES: Tuple[Role, ...] = (
    Role("triage", "triage"),
    *(Role(SPECIALIST_FOR[c], "specialist", c, (TOOL_FOR[c],)) for c in CATEGORIES),
    Role("responder", "responder", None, tuple(TOOL_FOR[c] for c in CATEGORIES)),
)


def render_turn(trigger: str, ticket_id: str, message: str,
                notes: List[Tuple[str, str]], source: str = "") -> str:
    """The user message every architecture builds, in one shared format."""
    origin = f" from {source}" if source else ""
    lines = [
        f"TRIGGER: {trigger}{origin} (ticket {ticket_id})",
        f"TICKET: {ticket_id}",
        f"CUSTOMER MESSAGE: {message}",
        "SHARED NOTES:",
    ]
    lines += [f"- [{author}] {text}" for author, text in notes] or ["(none)"]
    return "\n".join(lines)


@dataclass
class TurnRecord:
    agent_id: str
    ticket_id: str
    trigger: str
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    searches: int = 0
    skipped: bool = False
    output: str = ""


@dataclass
class Ledger:
    """Every turn every agent took in one run."""

    turns: List[TurnRecord] = field(default_factory=list)

    def total(self, attr: str) -> int:
        return sum(getattr(t, attr) for t in self.turns)


SearchFn = Callable[[str], Awaitable[str]]


async def run_turn(role: Role, llm: Any, user: str, *, backend: Any,
                   ledger: Ledger, ticket_id: str, trigger: str,
                   search: Optional[SearchFn] = None,
                   max_rounds: int = 4) -> Optional[str]:
    """One wakeup: model, tool calls, model again. Returns None on SKIP."""
    record = TurnRecord(role.agent_id, ticket_id, trigger)
    ledger.turns.append(record)
    schemas = [TOOL_SCHEMAS[name] for name in role.tools]
    if search is not None:
        schemas.append(SEARCH_SCHEMA)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": role.system_prompt(search is not None)},
        {"role": "user", "content": user},
    ]
    text = ""
    for _ in range(max_rounds):
        completion: Completion = await llm.complete(messages, schemas)
        record.llm_calls += 1
        record.prompt_tokens += completion.prompt_tokens
        record.completion_tokens += completion.completion_tokens
        text = completion.text
        if not completion.tool_calls:
            break
        messages.append({
            "role": "assistant",
            "content": completion.text or None,
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                for tc in completion.tool_calls
            ],
        })
        for tc in completion.tool_calls:
            if tc.name == "search_shared_memory" and search is not None:
                record.searches += 1
                result = await search(str(tc.arguments.get("query", "")))
            elif tc.name in role.tools:
                record.tool_calls += 1
                result = backend.call(tc.name, tc.arguments, role.agent_id)
            else:
                result = json.dumps({"error": f"tool {tc.name} is not available"})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    record.output = text
    if not text or text.strip().upper().startswith("SKIP"):
        # A SKIP is a wakeup that produced nothing, whether or not the model
        # also spent a tool call before deciding the turn was not its own.
        record.skipped = True
        return None
    return text


def parse_triage(text: str) -> Tuple[str, str]:
    """(category, summary) from the triage agent's JSON, tolerating fences."""
    raw = text.strip().strip("`")
    if raw.lower().startswith("json"):
        raw = raw[4:]
    try:
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        category = str(data.get("category", "")).strip().lower()
        summary = str(data.get("summary", ""))
    except (ValueError, AttributeError):
        category, summary = "", text
    if category not in CATEGORIES:
        category = "unknown"
    return category, summary
