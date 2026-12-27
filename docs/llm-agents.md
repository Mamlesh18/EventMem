# End-to-end evaluation with real LLM agents

The delivery benchmarks (`benchmarks/run.py`) and the mem0 comparison measure
*who received what*. They use scripted agents, so they cannot say what
selective push changes once a real model sits behind every agent. The paper
names that gap directly: *"No experiments have yet measured task completion,
language model token consumption, or answer quality using real LLM agents."*

This benchmark measures exactly those three things.

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY=...          # or put it in .env
python -m benchmarks.llm_agents.run --runs 3 --out docs/llm-results.json
python -m benchmarks.llm_agents.run --model scripted   # keyless, tests the harness
```

---

## Workload

The paper's motivating example, a support desk, with six LLM agents:

| agent | job | tools |
|---|---|---|
| `triage` | classify the ticket as payment / delivery / account / feedback | none |
| `payments`, `shipping`, `accounts`, `feedback` | look the case up in a backend system | one each |
| `responder` | write the reply to the customer | **all four** |

16 tickets, 4 per category, written in plain customer language. Each backend
lookup returns a **reference code the model cannot guess** (refund reference,
tracking number, account case id, feedback id), fixed by seed.

**Ground truth and grading.** A ticket counts as resolved only if the final
reply contains that ticket's code. That is a string match against ground
truth, not a second model's judgment. Triage accuracy is checked against the
labelled category.

**Why the responder has all four tools.** If an architecture fails to get the
specialist's finding to the responder, the responder can still finish the
ticket by repeating the lookup itself. The repeat is then visible as a
*duplicate tool call*, which is the cost the paper's introduction describes.
`record_feedback` is a write, so a duplicate there is a real side effect: two
feedback entries for one complaint.

## The four architectures

All four run **the same six agents, the same system prompts, the same tools,
the same model at temperature 0, and the same tickets**. The only thing that
changes is how information reaches an agent:

| system | how an agent learns what teammates did | who is woken |
|---|---|---|
| `no_sharing` | it does not | every agent, once per ticket, in a fixed order |
| `on_demand` | it may call `search_shared_memory` (RAG-style) | every agent, once per ticket, in a fixed order |
| `broadcast` | every note is pushed to every agent | every agent, on every event |
| `eventmem` | notes matching its subscription are pushed | only subscribers whose predicate matches |

`eventmem` and `broadcast` both run on the real `EventMemRuntime`; they differ
only in router (`LayeredRouter` vs `BroadcastRouter`). The subscriptions are:

```text
triage      kind = ticket
payments    kind = triage  AND category = payment     (likewise for the others)
responder   kind = finding
```

The pull systems use a fixed orchestrator turn order (triage, the four
specialists, responder), which is how most multi-agent frameworks drive agents
that cannot be told when something changed.

Each agent decides for itself whether a turn concerns it and answers `SKIP`
when it does not. **A SKIP is a wasted wakeup**: a model call paid for
nothing. It is measured in real tokens rather than simulated sleep.

### Fairness concessions to the baselines

- **Pull retrieval gets its best case.** A search naming the ticket id returns
  every note for that ticket, exactly. A pull system that loses here does not
  lose to a weak retriever.
- **The search hint is explicit.** Agents with the search tool are told to
  search before calling any lookup tool. EventMem agents get no equivalent
  hint, because they need none.
- **Prompt fixes were applied to every system at once.** A 4-ticket smoke run
  exposed two prompt gaps (the responder skipped feedback tickets under
  EventMem; the on-demand responder never searched). Both were fixed in the shared
  prompts before the reported runs; no prompt is specific to one architecture.
- **Tickets run one at a time**, so latency is not inflated by agents from
  different tickets contending for the same API rate limit.

## Metrics

| metric | meaning |
|---|---|
| success | fraction of tickets whose final reply contains the ground-truth code |
| triage | fraction of tickets classified into the labelled category |
| LLM calls | chat-completion requests, including tool-use rounds |
| wasted | agent wakeups that ended in SKIP |
| in / out tok | prompt and completion tokens, from the API's `usage` field |
| cost $ | tokens at list price (see `PRICES` in `benchmarks/llm_agents/llm.py`) |
| tools / dup tools | backend calls, and calls repeated for the same case |
| searches | `search_shared_memory` calls (on_demand only) |
| deliveries | events pushed into inboxes (push systems only) |
| lat s | median seconds from a ticket arriving to the system going quiet |

## Results

`gpt-4o-mini` at temperature 0, 16 tickets, **3 independent runs**, means
shown. Python 3.11.9 on Windows 11, in-memory bus. Cost at $0.15 / $0.60 per
million input / output tokens. Raw data, including every agent turn's prompt
size, tool calls and output: [`llm-results.json`](llm-results.json).

| system | success | triage | LLM calls | wasted | in tok | out tok | cost $ | tools | dup tools | searches | deliveries | lat s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_sharing | 1.000 | 1.000 | 130 | 46 | 41,655 | 2,720 | 0.0079 | 34 | 17 | 0 | 0 | 9.33 |
| on_demand | 1.000 | 1.000 | 159 | 47.7 | 64,023 | 3,385 | 0.0116 | 37.7 | 18.7 | 27.7 | 0 | 11.42 |
| broadcast | 1.000 | 1.000 | 455 | 352 | 166,758 | 4,251 | 0.0276 | 39 | 19.3 | 0 | 416 | 6.74 |
| **eventmem** | **1.000** | **1.000** | **64.3** | **0** | **21,642** | **2,117** | **0.0045** | **16.3** | **0.3** | **0** | **48** | **5.03** |

Range across the three runs:

| system | LLM calls | total tokens | cost $ | dup tools | median latency s |
|---|---|---|---|---|---|
| no_sharing | 130 – 130 | 44,346 – 44,399 | 0.0079 | 17 – 17 | 8.47 – 9.88 |
| on_demand | 154 – 162 | 64,669 – 69,055 | 0.0111 – 0.0119 | 16 – 20 | 10.09 – 12.36 |
| broadcast | 444 – 462 | 165,082 – 174,482 | 0.0266 – 0.0281 | 19 – 20 | 6.45 – 7.12 |
| eventmem | 64 – 65 | 23,561 – 24,109 | 0.0045 – 0.0046 | 0 – 1 | 4.77 – 5.18 |

### What this shows

**Task completion is a tie.** Every architecture resolved all 16 tickets with
the correct reference code in every run, and triage was perfect everywhere.
That is by design: the responder holds every lookup tool, so no architecture
*can* fail the task outright. What differs is what each one paid to get there.

**Against broadcast: 86% fewer model calls and 86% fewer tokens.** 64 calls
against 455, 23.8k tokens against 171k, $0.0045 against $0.0276 (6.1×).
Broadcast woke an agent 352 times per run for a turn that ended in SKIP. Every
one is a real model call that read the whole ticket and its notes to decide it
had nothing to do. EventMem woke an agent 0 times for nothing.

**Against the pull architectures: half the calls and one third to one half of
the tokens.** 64 calls against 130 (no_sharing) and 159 (on_demand); 23.8k
tokens against 44.4k and 67.4k. A fixed orchestrator order has to offer every
ticket to every specialist, and the three that do not own it still spend a
call saying so (46–48 wasted turns per run).

**Duplicate tool calls: 0.3 against 17–19.** This is the paper's motivating
failure, now observed with a real model rather than built into a script:

| system | what the transcripts show |
|---|---|
| no_sharing | the responder cannot see the specialist's finding, so it repeats the lookup on all 16 tickets; for feedback tickets that writes a **second feedback entry** (4 duplicate writes per run) |
| on_demand | the responder was told to search shared memory before calling any lookup tool, and in all three runs it never searched once: 17 direct lookups, 0 searches, every run. The finding was in memory; the agent did not ask. The 27.7 searches per run were all made by triage and the specialists |
| broadcast | the responder is pushed the raw ticket first and, despite a prompt that says to act only on a specialist finding, answered from the raw ticket on 14 of 16 tickets in every run, paying for the lookup itself |
| eventmem | the responder is woken only by a finding, with the finding in its prompt. One unnecessary lookup in 48 responder turns (T14, run 1) |

The on_demand row is worth reading twice. Retrieval was given its best case
(a query with the ticket id returns every note for that ticket, exactly) and
an explicit instruction to use it, and the model still preferred to redo the
work. *Information being in shared memory is not the same as an agent knowing
it is there*, which is the paper's introduction stated as a measurement.

**Latency: 5.0 s per ticket against 6.7–11.4 s.** Push lets the specialist
start the moment triage finishes, without waiting for an orchestrator to
reach it in turn order, and there are fewer model calls on the critical path.

### Where EventMem's advantage comes from, and where it does not

- The savings come from **not waking agents**. They grow with the number of
  agents an event is irrelevant to: 6 agents and 1-in-4 relevance here. With
  fewer agents or broader interests the gap shrinks.
- EventMem's subscriptions here are attribute filters on the triage agent's
  output. **If triage misclassified a ticket, EventMem would route it to the
  wrong specialist** and nothing in the pipeline would catch it. Triage was
  100% accurate on these tickets, so this run does not exercise that failure;
  it is the same limitation the `narrow_subscription` workload shows at the
  delivery level.
- Broadcast's extra cost is partly agents breaking their own rules once they
  are shown events not meant for them. A stronger model may obey the SKIP
  rule better, which would lower broadcast's duplicate tool calls but not its
  352 wasted calls, which are the cost of reading each event to decide.

## Threats to validity

- **One model, one workload, 16 tickets.** The tickets, prompts and ground
  truth were written by the authors. Results for other models, domains or
  team sizes may differ.
- **Three runs at temperature 0.** The spread is small (table above), but this
  is not enough for statistical claims.
- **Prompts were debugged on a 4-ticket smoke run** before the reported runs,
  with every fix applied to all systems at once (see *Fairness concessions*).
- **Task success is saturated** by design (the responder has every tool).
  This measures the *cost* of completing a task under each architecture, not
  whether an architecture can complete it.
- **Cost uses list prices** from `PRICES` in `benchmarks/llm_agents/llm.py`;
  check them against current pricing before quoting dollars. Token counts are
  the API's own and do not depend on price.
- **In-memory bus, one process.** Redis Streams would add a few milliseconds
  per delivery (see `docs/choosing-a-memory-system.md`), negligible against
  multi-second model calls.

## Suggested text for the paper

The paper's Threats to Validity and Conclusion say that end-to-end effects with
real LLM agents remain to be evaluated. A draft subsection that reports this
experiment, ready to edit:

> **J. End-to-End Evaluation with LLM Agents.** To measure the effect of
> event-driven propagation on task completion and language model consumption,
> the support-desk scenario of Section I was run with six LLM agents (triage,
> four specialists, and a responder) backed by gpt-4o-mini at temperature 0.
> Each of 16 labelled tickets requires a backend lookup that returns a
> reference code, and a ticket is resolved only if the final reply contains
> that code. All architectures used identical agents, prompts, tools, and
> tickets; only the delivery of information differed. The responder held
> every lookup tool, so that an architecture that failed to propagate a
> finding would incur a duplicate tool call rather than a failed task.
> Across three runs, all four architectures resolved every ticket. EventMem
> required 64 model calls and 23.8k tokens per run, compared with 455 calls
> and 171k tokens for broadcast, 130 calls and 44.4k tokens without sharing,
> and 159 calls and 67.4k tokens with on-demand retrieval. Broadcast incurred
> 352 agent invocations per run that produced no output, against none for
> EventMem. Without event delivery, the responder repeated the specialist's
> lookup on nearly every ticket (17–19 duplicate tool calls per run, against
> 0.3 for EventMem), including under on-demand retrieval, where the agent was
> instructed to search shared memory first and did not. The median time to
> resolve a ticket was 5.0 s with EventMem, against 6.7–11.4 s for the
> alternatives. These results are limited to one model, one workload, and
> three runs.
