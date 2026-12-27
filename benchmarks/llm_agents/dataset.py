"""Tickets, the simulated backend, and the ground truth.

The workload is the paper's motivating example: a support desk where a triage
agent classifies a ticket, a specialist looks the case up in a backend system,
and a responder writes to the customer. Each lookup returns a reference code
the model cannot guess (a refund reference, a tracking number, an account case
id, a feedback id). A reply is graded correct only if it carries that code, so
answer quality is checked by string match against ground truth rather than by
a second model's opinion.

The backend is a set of local functions with a call ledger. They stand in for
paid external APIs: every call is counted, and a call repeated for the same
case is a duplicate. ``record_feedback`` is a write, so a duplicate there is a
real side effect (two feedback entries for one complaint), not just a cost.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

CATEGORIES = ("payment", "delivery", "account", "feedback")

#: Specialist agent id for each category.
SPECIALIST_FOR = {
    "payment": "payments",
    "delivery": "shipping",
    "account": "accounts",
    "feedback": "feedback",
}

#: The backend tool that resolves each category.
TOOL_FOR = {
    "payment": "get_transaction",
    "delivery": "get_shipment",
    "account": "get_account",
    "feedback": "record_feedback",
}


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    category: str
    #: Order id, or the account email for account tickets.
    key: str
    message: str


TICKETS: Tuple[Ticket, ...] = (
    Ticket("T01", "payment", "ORD-10421",
           "Hi, I was billed twice for order ORD-10421. Two identical charges on my "
           "card statement. Please fix this."),
    Ticket("T02", "delivery", "ORD-10433",
           "Order ORD-10433 was supposed to arrive on Monday and there is still "
           "nothing at my door. Where is it?"),
    Ticket("T03", "account", "priya.n@example.com",
           "I can't log in any more. It says my account is locked. My email is "
           "priya.n@example.com."),
    Ticket("T04", "feedback", "ORD-10450",
           "Just wanted to say the packaging on ORD-10450 was excessive, three boxes "
           "for one mug. Please pass this on to whoever decides that."),
    Ticket("T05", "payment", "ORD-10462",
           "I cancelled ORD-10462 last week and was promised my money back, but "
           "nothing has come through yet."),
    Ticket("T06", "delivery", "ORD-10478",
           "The tracking for ORD-10478 hasn't moved in five days. Is my parcel lost?"),
    Ticket("T07", "account", "dev.r@example.com",
           "Password reset emails never arrive for dev.r@example.com. I've tried four "
           "times and checked spam."),
    Ticket("T08", "feedback", "ORD-10485",
           "Your delivery driver for ORD-10485 was incredibly kind and carried the box "
           "upstairs for my grandmother. Please thank them."),
    Ticket("T09", "payment", "ORD-10491",
           "My card was declined on ORD-10491 but the money still left my account. "
           "Can you check what happened?"),
    Ticket("T10", "delivery", "ORD-10502",
           "ORD-10502 says delivered but I never received it. Nobody in the building "
           "has it either."),
    Ticket("T11", "account", "sam.k@example.com",
           "Someone changed the phone number on my account sam.k@example.com and I "
           "did not do that. I'm worried."),
    Ticket("T12", "feedback", "ORD-10517",
           "The size guide for the jacket in ORD-10517 is way off, I'd suggest "
           "updating it. Everything else was fine."),
    Ticket("T13", "payment", "ORD-10523",
           "There's a charge from you for ORD-10523 that is higher than the price "
           "shown at checkout. Why?"),
    Ticket("T14", "delivery", "ORD-10530",
           "I need ORD-10530 before Friday for a birthday. Can you tell me when it "
           "will actually arrive?"),
    Ticket("T15", "account", "lena.m@example.com",
           "Please delete my account lena.m@example.com and all the data you hold "
           "about me."),
    Ticket("T16", "feedback", "ORD-10544",
           "Checkout on the app kept crashing when I applied a coupon for ORD-10544. "
           "Got there in the end but it was frustrating."),
)


def _codes(seed: int = 7) -> Dict[str, str]:
    """One unguessable reference code per ticket, fixed by seed."""
    rng = random.Random(seed)
    prefix = {"payment": "RF", "delivery": "TRK", "account": "AC", "feedback": "FB"}
    return {
        t.ticket_id: f"{prefix[t.category]}-{rng.randint(10000, 99999)}"
        for t in TICKETS
    }


@dataclass
class ToolCall:
    tool: str
    key: str
    ticket_id: str
    agent_id: str


class Backend:
    """The simulated external systems, with a ledger of every call."""

    def __init__(self, tickets: Tuple[Ticket, ...] = TICKETS, seed: int = 7) -> None:
        self.tickets = {t.ticket_id: t for t in tickets}
        self.by_key = {t.key.lower(): t for t in tickets}
        self.codes = _codes(seed)
        self.calls: List[ToolCall] = []
        #: Feedback entries actually written. A duplicate call writes twice.
        self.feedback_entries: List[Tuple[str, str]] = []

    # ------------------------------------------------------------ the tools

    def _lookup(self, key: str, category: str) -> Ticket:
        ticket = self.by_key.get(str(key).strip().lower())
        if ticket is None or ticket.category != category:
            raise KeyError(f"no {category} record for {key!r}")
        return ticket

    def get_transaction(self, order_id: str) -> Dict[str, Any]:
        t = self._lookup(order_id, "payment")
        return {"order_id": t.key, "finding": "charge needs reversing",
                "refund_reference": self.codes[t.ticket_id],
                "refund_eta": "3-5 business days"}

    def get_shipment(self, order_id: str) -> Dict[str, Any]:
        t = self._lookup(order_id, "delivery")
        return {"order_id": t.key, "carrier": "Bluedart",
                "tracking_number": self.codes[t.ticket_id],
                "status": "re-dispatched", "new_eta": "within 2 days"}

    def get_account(self, email: str) -> Dict[str, Any]:
        t = self._lookup(email, "account")
        return {"email": t.key, "status": "flagged for agent review",
                "case_id": self.codes[t.ticket_id],
                "next_step": "identity verification link sent"}

    def record_feedback(self, order_id: str, summary: str = "") -> Dict[str, Any]:
        t = self._lookup(order_id, "feedback")
        self.feedback_entries.append((t.ticket_id, summary))
        return {"order_id": t.key, "feedback_id": self.codes[t.ticket_id],
                "status": "recorded"}

    # ------------------------------------------------------------ dispatch

    def functions(self) -> Dict[str, Callable[..., Dict[str, Any]]]:
        return {
            "get_transaction": self.get_transaction,
            "get_shipment": self.get_shipment,
            "get_account": self.get_account,
            "record_feedback": self.record_feedback,
        }

    def call(self, name: str, args: Dict[str, Any], agent_id: str) -> str:
        """Run one tool call and record it. Returns the JSON the model sees."""
        fn = self.functions()[name]
        key = str(args.get("order_id") or args.get("email") or "")
        ticket = self.by_key.get(key.strip().lower())
        self.calls.append(ToolCall(name, key, ticket.ticket_id if ticket else "?",
                                   agent_id))
        try:
            return json.dumps(fn(**args))
        except (KeyError, TypeError) as exc:
            return json.dumps({"error": str(exc)})

    # ------------------------------------------------------------ measures

    def duplicate_calls(self) -> int:
        """Calls beyond the first for the same (tool, case)."""
        seen: Dict[Tuple[str, str], int] = {}
        for c in self.calls:
            k = (c.tool, c.key.lower())
            seen[k] = seen.get(k, 0) + 1
        return sum(n - 1 for n in seen.values())

    def duplicate_writes(self) -> int:
        counts: Dict[str, int] = {}
        for ticket_id, _ in self.feedback_entries:
            counts[ticket_id] = counts.get(ticket_id, 0) + 1
        return sum(n - 1 for n in counts.values())


#: OpenAI tool schemas. Specialists get one; the responder gets all four, so a
#: system that fails to deliver a finding is free to pay for the lookup again.
TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "get_transaction": {
        "type": "function",
        "function": {
            "name": "get_transaction",
            "description": "Look up the payment record for an order. Returns the "
                           "refund reference.",
            "parameters": {"type": "object",
                           "properties": {"order_id": {"type": "string"}},
                           "required": ["order_id"]},
        },
    },
    "get_shipment": {
        "type": "function",
        "function": {
            "name": "get_shipment",
            "description": "Look up the shipment for an order. Returns the "
                           "tracking number and new ETA.",
            "parameters": {"type": "object",
                           "properties": {"order_id": {"type": "string"}},
                           "required": ["order_id"]},
        },
    },
    "get_account": {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": "Look up a customer account by email. Returns the "
                           "account case id.",
            "parameters": {"type": "object",
                           "properties": {"email": {"type": "string"}},
                           "required": ["email"]},
        },
    },
    "record_feedback": {
        "type": "function",
        "function": {
            "name": "record_feedback",
            "description": "Record customer feedback about an order. Returns the "
                           "feedback id. Writes a new entry every time it is called.",
            "parameters": {"type": "object",
                           "properties": {"order_id": {"type": "string"},
                                          "summary": {"type": "string"}},
                           "required": ["order_id"]},
        },
    },
}

SEARCH_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_shared_memory",
        "description": "Search the team's shared memory for notes other agents "
                       "have written. Include the ticket id in the query.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]},
    },
}


@dataclass
class GroundTruth:
    """What a correct run produces, per ticket."""

    category: Dict[str, str] = field(default_factory=dict)
    code: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, backend: Backend) -> "GroundTruth":
        return cls(
            category={t: tk.category for t, tk in backend.tickets.items()},
            code=dict(backend.codes),
        )
