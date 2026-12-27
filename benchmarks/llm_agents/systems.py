"""The four memory architectures, driving the same LLM agents.

Push architectures run on the real EventMem runtime and differ only in router:

    EventMemSystem   LayeredRouter: each agent subscribes by attribute
    BroadcastSystem  BroadcastRouter: every event reaches every agent

Pull architectures use a fixed orchestrator turn order, which is how most
multi-agent frameworks drive agents that cannot be told when something changed:

    OnDemandSystem   each agent may search shared memory (RAG-style)
    NoSharingSystem  agents see only the ticket and share nothing

Pull retrieval is given its best case: a query naming the ticket id returns
every note for that ticket, exactly. A pull system that loses here does not
lose to a weak retriever.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from eventmem import Agent, EventMemRuntime, HashingEmbedder, Subscription
from eventmem.core.events import EventType, MemoryEvent
from eventmem.routing.alternatives import BroadcastRouter
from eventmem.routing.layered import LayeredRouter

from .agents import ROLES, Ledger, Role, parse_triage, render_turn, run_turn
from .dataset import Backend, Ticket

TRIGGER_FOR_KIND = {
    "ticket": "NEW TICKET",
    "triage": "TRIAGE NOTE",
    "finding": "SPECIALIST FINDING",
    "reply": "REPLY SENT",
}

EVENT_TYPE_FOR_KIND = {
    "ticket": EventType.OBSERVATION_ADDED,
    "triage": EventType.OBSERVATION_ADDED,
    "finding": EventType.TOOL_RESULT,
    "reply": EventType.TASK_COMPLETED,
}


def _kind_of(role: Role) -> str:
    return {"triage": "triage", "specialist": "finding", "responder": "reply"}[role.kind]


@dataclass
class Outcome:
    """What one architecture produced for the whole ticket set."""

    triage: Dict[str, str] = field(default_factory=dict)
    replies: Dict[str, List[str]] = field(default_factory=dict)
    latency_s: Dict[str, float] = field(default_factory=dict)
    deliveries: int = 0
    errors: List[str] = field(default_factory=list)


class LLMSystem:
    name = "unnamed"
    description = ""

    def __init__(self, llm: Any, backend: Backend) -> None:
        self.llm = llm
        self.backend = backend
        self.ledger = Ledger()
        self.outcome = Outcome()

    def _record(self, role: Role, ticket_id: str, text: str) -> str:
        """Note what an agent produced; returns the note text to share."""
        if role.kind == "triage":
            category, summary = parse_triage(text)
            self.outcome.triage[ticket_id] = category
            return f"category={category}. {summary}"
        if role.kind == "responder":
            self.outcome.replies.setdefault(ticket_id, []).append(text)
        return text

    async def setup(self) -> None:
        return None

    async def run_ticket(self, ticket: Ticket) -> None:
        raise NotImplementedError

    async def teardown(self) -> None:
        return None


# ----------------------------------------------------------------- push


class _PushAgent(Agent):
    """An EventMem agent whose reaction is one LLM turn."""

    def __init__(self, role: Role, system: "PushSystem") -> None:
        super().__init__(role.agent_id, system.runtime)
        self.role = role
        self.system = system
        #: ticket id -> (customer message, notes this agent holds)
        self.held: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {}

    def _hold(self, ticket_id: str, message: str, author: str, note: str) -> None:
        msg, notes = self.held.setdefault(ticket_id, (message, []))
        if note:
            notes.append((author, note))

    async def handle(self, event: MemoryEvent) -> None:
        ticket_id = event.attributes["ticket_id"]
        kind = event.attributes["kind"]
        message = event.payload.get("ticket_text", "")
        note = "" if kind == "ticket" else event.content
        self._hold(ticket_id, message, event.source_agent, note)
        _, notes = self.held[ticket_id]

        trigger = TRIGGER_FOR_KIND[kind]
        user = render_turn(trigger, ticket_id, message, notes, event.source_agent)
        text = await run_turn(self.role, self.system.llm, user,
                              backend=self.system.backend,
                              ledger=self.system.ledger,
                              ticket_id=ticket_id, trigger=trigger)
        if text is None:
            return
        shared = self.system._record(self.role, ticket_id, text)
        self._hold(ticket_id, message, self.id, shared)
        out_kind = _kind_of(self.role)
        attributes = {"kind": out_kind, "ticket_id": ticket_id}
        if self.role.kind == "triage":
            attributes["category"] = self.system.outcome.triage[ticket_id]
        if self.role.kind == "specialist":
            attributes["category"] = self.role.category or ""
        await self.remember(
            shared,
            event_type=EVENT_TYPE_FOR_KIND[out_kind],
            memory_id=f"{ticket_id}:{out_kind}:{self.id}",
            attributes=attributes,
            payload_extra={"ticket_text": message},
            depth=event.depth + 1,
            caused_by=event.event_id,
            reason=f"{self.id} turn",
        )


class PushSystem(LLMSystem):
    router_factory: Any = LayeredRouter

    async def setup(self) -> None:
        self.runtime = EventMemRuntime(router=self.router_factory(),
                                       embedder=HashingEmbedder())
        self.intake = Agent("intake", self.runtime)
        self.agents = [_PushAgent(role, self) for role in ROLES]
        for agent in self.agents:
            for sub in self.subscriptions(agent.role):
                await self.runtime.subscribe(sub)
            await agent.start()

    @staticmethod
    def subscriptions(role: Role) -> List[Subscription]:
        """What each role declares it needs. Broadcast ignores these."""
        if role.kind == "triage":
            return [Subscription("triage", attribute_filters={"kind": "ticket"})]
        if role.kind == "specialist":
            return [Subscription(role.agent_id, attribute_filters={
                "kind": "triage", "category": role.category})]
        return [Subscription("responder", attribute_filters={"kind": "finding"})]

    async def run_ticket(self, ticket: Ticket) -> None:
        start = time.perf_counter()
        await self.intake.remember(
            ticket.message,
            event_type=EventType.OBSERVATION_ADDED,
            memory_id=f"{ticket.ticket_id}:ticket",
            attributes={"kind": "ticket", "ticket_id": ticket.ticket_id},
            payload_extra={"ticket_text": ticket.message},
        )
        drained = await self.runtime.bus.drain(timeout=600)
        if not drained:
            self.outcome.errors.append(f"{ticket.ticket_id}: bus did not drain")
        self.outcome.latency_s[ticket.ticket_id] = time.perf_counter() - start

    async def teardown(self) -> None:
        for agent in self.agents:
            await agent.stop()
            self.outcome.errors += [f"{agent.id}: {e!r}" for e in agent.errors]
        self.outcome.deliveries = sum(len(a.received) for a in self.agents)
        await self.runtime.close()


class EventMemSystem(PushSystem):
    name = "eventmem"
    description = "selective push: LayeredRouter on attribute subscriptions"
    router_factory = LayeredRouter


class BroadcastSystem(PushSystem):
    name = "broadcast"
    description = "push every event to every agent; agents judge relevance"
    router_factory = BroadcastRouter


# ----------------------------------------------------------------- pull

_TICKET_ID = re.compile(r"\bT\d{2}\b", re.IGNORECASE)


class OrchestratedSystem(LLMSystem):
    """Fixed turn order per ticket: triage, the four specialists, responder."""

    shared = False

    async def setup(self) -> None:
        self.runtime = EventMemRuntime(embedder=HashingEmbedder())
        # Writers only: nobody subscribes, so nothing is ever pushed.
        self.writers = {role.agent_id: Agent(role.agent_id, self.runtime)
                        for role in ROLES}

    async def _search(self, query: str) -> str:
        ids = {m.upper() for m in _TICKET_ID.findall(query)}
        if ids:
            records = [r for r in self.runtime.records.all()
                       if r.attributes.get("ticket_id") in ids]
        else:
            records = await self.runtime.recall(query, k=3)
        return json.dumps({"shared_memory": [
            {"author": r.provenance.source_agent if r.provenance else "?",
             "note": r.content}
            for r in records
        ]})

    async def run_ticket(self, ticket: Ticket) -> None:
        start = time.perf_counter()
        for role in ROLES:
            trigger = "ORCHESTRATOR TURN"
            user = render_turn(trigger, ticket.ticket_id, ticket.message, [])
            text = await run_turn(role, self.llm, user, backend=self.backend,
                                  ledger=self.ledger, ticket_id=ticket.ticket_id,
                                  trigger=trigger,
                                  search=self._search if self.shared else None)
            if text is None:
                continue
            shared = self._record(role, ticket.ticket_id, text)
            if self.shared:
                kind = _kind_of(role)
                await self.writers[role.agent_id].remember(
                    shared, event_type=EVENT_TYPE_FOR_KIND[kind],
                    memory_id=f"{ticket.ticket_id}:{kind}:{role.agent_id}",
                    attributes={"kind": kind, "ticket_id": ticket.ticket_id},
                )
        self.outcome.latency_s[ticket.ticket_id] = time.perf_counter() - start

    async def teardown(self) -> None:
        await self.runtime.close()


class OnDemandSystem(OrchestratedSystem):
    name = "on_demand"
    description = "orchestrated turns; agents may search shared memory (RAG-style)"
    shared = True


class NoSharingSystem(OrchestratedSystem):
    name = "no_sharing"
    description = "orchestrated turns; each agent sees only the ticket"
    shared = False


SYSTEMS = {
    cls.name: cls
    for cls in (NoSharingSystem, OnDemandSystem, BroadcastSystem, EventMemSystem)
}


async def run_system(name: str, llm: Any, tickets: List[Ticket],
                     concurrency: int = 1) -> Tuple[LLMSystem, float]:
    """Run one architecture over the ticket set. Returns (system, wall seconds).

    Tickets run sequentially by default so per-ticket latency is not inflated
    by contention for the same API rate limit; concurrency > 1 is for speed.
    """
    backend = Backend()
    system = SYSTEMS[name](llm, backend)
    await system.setup()
    start = time.perf_counter()
    try:
        if concurrency <= 1:
            for ticket in tickets:
                await system.run_ticket(ticket)
        else:
            sem = asyncio.Semaphore(concurrency)

            async def one(t: Ticket) -> None:
                async with sem:
                    await system.run_ticket(t)

            await asyncio.gather(*(one(t) for t in tickets))
    finally:
        wall = time.perf_counter() - start
        await system.teardown()
    return system, wall
