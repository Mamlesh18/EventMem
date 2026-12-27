"""End-to-end benchmark with real LLM agents.

    python -m benchmarks.llm_agents.run                    # gpt-4o-mini, 1 run
    python -m benchmarks.llm_agents.run --runs 3 --out docs/llm-results.json
    python -m benchmarks.llm_agents.run --model scripted   # no key, no model

Answers the question the delivery-level benchmarks leave open: with a real
model behind every agent, what does selective push change in task completion,
model calls, tokens, cost and duplicate tool calls?

Needs OPENAI_API_KEY (environment or .env) unless --model scripted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import statistics
import sys
from typing import Any, Dict, List, Optional

from .dataset import TICKETS, GroundTruth
from .llm import PRICES, OpenAIChat, ScriptedLLM
from .systems import SYSTEMS, LLMSystem, run_system

ORDER = ["no_sharing", "on_demand", "broadcast", "eventmem"]


def score(system: LLMSystem, wall_s: float, truth: GroundTruth,
          price: Optional[tuple]) -> Dict[str, Any]:
    """Every metric for one run of one architecture, from ground truth."""
    ledger, out, backend = system.ledger, system.outcome, system.backend
    tickets = list(truth.code)
    final = {t: (out.replies.get(t) or [""])[-1] for t in tickets}
    correct = sum(1 for t in tickets if truth.code[t].lower() in final[t].lower())
    answered = sum(1 for t in tickets if out.replies.get(t))
    triaged = sum(1 for t in tickets if out.triage.get(t) == truth.category[t])
    replies = sum(len(v) for v in out.replies.values())
    pt, ct = ledger.total("prompt_tokens"), ledger.total("completion_tokens")
    cost = (pt * price[0] + ct * price[1]) / 1e6 if price else math.nan
    latencies = sorted(out.latency_s.values())
    return {
        "system": system.name,
        "description": system.description,
        "tickets": len(tickets),
        "task_success": correct / len(tickets),
        "answered": answered,
        "triage_accuracy": triaged / len(tickets),
        "replies": replies,
        "duplicate_replies": replies - answered,
        "agent_turns": len(ledger.turns),
        "skipped_turns": sum(1 for t in ledger.turns if t.skipped),
        "llm_calls": ledger.total("llm_calls"),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cost_usd": cost,
        "tool_calls": len(backend.calls),
        "duplicate_tool_calls": backend.duplicate_calls(),
        "duplicate_feedback_writes": backend.duplicate_writes(),
        "memory_searches": ledger.total("searches"),
        "deliveries": out.deliveries,
        "latency_median_s": statistics.median(latencies) if latencies else math.nan,
        "wall_s": wall_s,
        "errors": out.errors,
    }


def aggregate(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean of numeric metrics across runs, plus min/max of the key ones."""
    out: Dict[str, Any] = {"system": runs[0]["system"],
                           "description": runs[0]["description"],
                           "runs": len(runs)}
    for key, value in runs[0].items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values = [r[key] for r in runs]
            out[key] = statistics.fmean(values)
            if len(runs) > 1 and key in ("task_success", "llm_calls", "cost_usd",
                                         "prompt_tokens", "duplicate_tool_calls"):
                out[f"{key}_range"] = [min(values), max(values)]
    out["errors"] = sum(len(r["errors"]) for r in runs)
    return out


def _fmt(v: Any, digits: int = 2) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return f"{v:.{digits}f}" if not v.is_integer() or digits > 2 else f"{v:.0f}"
    return str(v)


def table(rows: List[Dict[str, Any]]) -> str:
    cols = [
        ("system", "system", 0), ("task_success", "success", 3),
        ("triage_accuracy", "triage", 3), ("llm_calls", "LLM calls", 1),
        ("skipped_turns", "wasted", 1), ("prompt_tokens", "in tok", 0),
        ("completion_tokens", "out tok", 0), ("cost_usd", "cost $", 4),
        ("tool_calls", "tools", 1), ("duplicate_tool_calls", "dup tools", 1),
        ("memory_searches", "searches", 1), ("deliveries", "deliveries", 1),
        ("latency_median_s", "lat s", 2),
    ]
    head = "| " + " | ".join(c[1] for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        cells = []
        for key, _, d in cols:
            v = r.get(key, "")
            if isinstance(v, float) and key in ("prompt_tokens", "completion_tokens"):
                cells.append(f"{v:,.0f}")
            elif isinstance(v, float) and key not in ("task_success", "triage_accuracy",
                                                      "cost_usd", "latency_median_s"):
                v = round(v, 1)
                cells.append(f"{v:g}")
            elif isinstance(v, float):
                cells.append(_fmt(v, d))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> Dict[str, Any]:
    if args.model == "scripted":
        llm: Any = ScriptedLLM()
        price = None
    else:
        try:
            from eventmem.config import _load_dotenv

            _load_dotenv()
        except Exception:
            pass
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set (environment or .env). "
                     "Use --model scripted to run without a model.")
        llm = OpenAIChat(args.model, temperature=args.temperature)
        price = (args.price_in, args.price_out) if args.price_in is not None \
            else PRICES.get(args.model)

    tickets = list(TICKETS[: args.tickets])
    systems = args.systems or ORDER
    print(f"EventMem LLM-agent benchmark | model {llm.name} | "
          f"{len(tickets)} tickets | {args.runs} run(s) | systems {', '.join(systems)}")
    if args.model == "scripted":
        print("  NOTE: scripted model. These numbers test the harness, not an LLM.")

    per_run: Dict[str, List[Dict[str, Any]]] = {s: [] for s in systems}
    for run in range(args.runs):
        for name in systems:
            system, wall = await run_system(name, llm, tickets, args.concurrency)
            truth = GroundTruth.of(system.backend)
            truth.code = {t.ticket_id: truth.code[t.ticket_id] for t in tickets}
            truth.category = {t.ticket_id: truth.category[t.ticket_id] for t in tickets}
            row = score(system, wall, truth, price)
            row["run"] = run + 1
            per_run[name].append(row)
            print(f"  run {run + 1} {name:<11} success {row['task_success']:.3f}  "
                  f"calls {row['llm_calls']:>4}  wasted {row['skipped_turns']:>4}  "
                  f"tokens {row['prompt_tokens'] + row['completion_tokens']:>7}  "
                  f"dup tools {row['duplicate_tool_calls']:>2}  "
                  f"wall {wall:6.1f}s  errors {len(row['errors'])}")
            if args.transcripts:
                row["transcript"] = [t.__dict__ for t in system.ledger.turns]

    rows = [aggregate(per_run[s]) for s in systems]
    print()
    print(table(rows))
    payload = {
        "benchmark": "llm_agents",
        "model": llm.name,
        "temperature": args.temperature,
        "price_per_mtok": list(price) if price else None,
        "tickets": len(tickets),
        "runs": args.runs,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "summary": rows,
        "per_run": per_run,
    }
    return payload


def _json_safe(o: Any) -> Any:
    return str(o)


def _nan_to_none(payload: Any) -> Any:
    if isinstance(payload, float) and math.isnan(payload):
        return None
    if isinstance(payload, dict):
        return {k: _nan_to_none(v) for k, v in payload.items()}
    if isinstance(payload, list):
        return [_nan_to_none(v) for v in payload]
    return payload


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                   help="OpenAI chat model, or 'scripted' for the keyless stand-in")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--tickets", type=int, default=len(TICKETS))
    p.add_argument("--systems", nargs="*", choices=list(SYSTEMS))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--concurrency", type=int, default=1,
                   help="tickets in flight at once (default 1: clean latency)")
    p.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    p.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    p.add_argument("--out", default=None, help="write results JSON here")
    p.add_argument("--transcripts", action="store_true",
                   help="include every agent turn in the JSON")
    p.add_argument("--merge", nargs="+", metavar="JSON",
                   help="combine result files from separate runs into --out")
    return p.parse_args(argv)


def merge(paths: List[str]) -> Dict[str, Any]:
    """Combine single-run result files, so a long benchmark can run in pieces."""
    parts = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            parts.append(json.load(fh))
    base = dict(parts[0])
    per_run: Dict[str, List[Dict[str, Any]]] = {}
    for part in parts:
        for name, rows in part["per_run"].items():
            per_run.setdefault(name, []).extend(rows)
    for rows in per_run.values():
        for i, row in enumerate(rows):
            row["run"] = i + 1
            if row.get("cost_usd") is None:
                row["cost_usd"] = math.nan
            if row.get("latency_median_s") is None:
                row["latency_median_s"] = math.nan
    base["per_run"] = per_run
    base["runs"] = max(len(rows) for rows in per_run.values())
    base["summary"] = [aggregate(per_run[s]) for s in per_run]
    print(table(base["summary"]))
    return base


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.merge:
        payload = merge(args.merge)
    else:
        payload = asyncio.run(main_async(args))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(_nan_to_none(payload), fh, indent=2, default=_json_safe)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
