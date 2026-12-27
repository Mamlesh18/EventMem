"""The LLM-agent benchmark's plumbing, run on the keyless scripted model.

These check the harness, not a model: that each architecture delivers what it
claims to, that the ledgers count what they say, and that grading is against
ground truth. The real-model numbers live in docs/llm-results.json.
"""

from __future__ import annotations

import json

import pytest
from benchmarks.llm_agents.agents import ROLES, parse_triage, render_turn
from benchmarks.llm_agents.dataset import TICKETS, Backend, GroundTruth
from benchmarks.llm_agents.llm import ScriptedLLM
from benchmarks.llm_agents.run import aggregate, parse_args, score
from benchmarks.llm_agents.systems import SYSTEMS, run_system


async def _run(name: str):
    system, wall = await run_system(name, ScriptedLLM(), list(TICKETS))
    return score(system, wall, GroundTruth.of(system.backend), None)


@pytest.fixture(scope="module")
def results():
    import asyncio

    async def all_systems():
        return {name: await _run(name) for name in SYSTEMS}

    return asyncio.run(all_systems())


def test_every_architecture_completes_every_ticket_with_the_scripted_model(results):
    for name, row in results.items():
        assert row["task_success"] == 1.0, name
        assert row["errors"] == [], name


def test_eventmem_wakes_only_the_agents_that_act(results):
    row = results["eventmem"]
    assert row["skipped_turns"] == 0
    # triage, one specialist, responder: three deliveries per ticket.
    assert row["deliveries"] == 3 * len(TICKETS)


def test_broadcast_pays_for_wakeups_that_produce_nothing(results):
    assert results["broadcast"]["skipped_turns"] > 0
    assert results["broadcast"]["llm_calls"] > results["eventmem"]["llm_calls"]
    assert results["broadcast"]["deliveries"] > results["eventmem"]["deliveries"]


def test_no_sharing_repeats_the_lookup_and_the_feedback_write(results):
    row = results["no_sharing"]
    assert row["duplicate_tool_calls"] == len(TICKETS)
    assert row["duplicate_feedback_writes"] == 4
    assert results["eventmem"]["duplicate_tool_calls"] == 0


def test_on_demand_finds_the_finding_by_searching(results):
    row = results["on_demand"]
    assert row["memory_searches"] > 0
    assert row["duplicate_tool_calls"] == 0


def test_a_reply_without_the_code_is_graded_wrong():
    backend = Backend()
    truth = GroundTruth.of(backend)

    class _Fake:
        name, description = "fake", ""
        ledger = type("L", (), {"turns": [], "total": lambda self, a: 0})()
        outcome = type("O", (), {"replies": {"T01": ["We are looking into it."]},
                                 "triage": {}, "latency_s": {}, "deliveries": 0,
                                 "errors": []})()

    _Fake.backend = backend
    row = score(_Fake(), 0.0, truth, None)
    assert row["task_success"] == 0.0


def test_backend_counts_duplicates_per_case():
    b = Backend()
    b.call("get_transaction", {"order_id": "ORD-10421"}, "payments")
    b.call("get_transaction", {"order_id": "ord-10421"}, "responder")
    b.call("get_shipment", {"order_id": "ORD-10433"}, "shipping")
    assert b.duplicate_calls() == 1


def test_backend_rejects_a_lookup_in_the_wrong_category():
    out = json.loads(Backend().call("get_account", {"email": "ORD-10421"}, "x"))
    assert "error" in out


def test_parse_triage_tolerates_fences_and_rejects_unknown_categories():
    assert parse_triage('```json\n{"category": "Payment", "summary": "s"}\n```')[0] == "payment"
    assert parse_triage('{"category": "billing"}')[0] == "unknown"
    assert parse_triage("not json")[0] == "unknown"


def test_every_role_sees_the_same_prompt_in_every_architecture():
    # Only the search hint differs, and only where a search tool exists.
    for role in ROLES:
        assert role.system_prompt(True).startswith(role.system_prompt(False))


def test_render_turn_marks_missing_notes():
    assert "(none)" in render_turn("NEW TICKET", "T01", "hi", [])


def test_aggregate_averages_runs():
    rows = [{"system": "x", "description": "", "task_success": 1.0, "llm_calls": 10,
             "errors": []},
            {"system": "x", "description": "", "task_success": 0.5, "llm_calls": 20,
             "errors": []}]
    out = aggregate(rows)
    assert out["task_success"] == 0.75 and out["llm_calls_range"] == [10, 20]



def test_cli_defaults_to_a_cheap_model(monkeypatch):
    monkeypatch.delenv("OPENAI_CHAT_MODEL", raising=False)
    assert parse_args([]).model == "gpt-4o-mini"
