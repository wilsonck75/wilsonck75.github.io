---
layout: case-study
title: "harness: a Claude agent loop with permissions, budgets, and tests"
permalink: /work/harness/
kicker: Work in progress
status: "Work in progress. The repository is being prepared for public release, so this page describes the architecture without a public code link."
summary: "harness is a small Claude Messages API loop. The model proposes a tool call. A permission policy decides whether it runs. Budgets stop the loop. Offline tests drive the real loop without a network."
description: Architecture note for harness, a work-in-progress Claude agent loop.
---

## 1. The user, and the decision

The user is a developer who wants an agent loop they can inspect. The decision is whether a proposed tool call should run, whether the run is still inside its cost and turn budget, and whether the transcript is still a faithful record of what happened.

This is the piece of the agent work that can stand on its own. It is deliberately not a framework.

## 2. Constraints

- The loop has to stay small enough to replace one part without rewriting the others.
- A refused tool call should come back to the model as an error result, not kill the run.
- A cost ceiling that cannot be measured is worse than no ceiling.
- Paths a tool discovers still have to stay inside the workspace.
- Tests should exercise the real loop against a scripted client, with no network.

## 3. What I designed and built

Four plain objects carry the design: the loop, the tool registry, the permission gate, and the transcript.

- **Loop.** One request, then every tool the model asked for, then the results back in a single user turn, until the model stops asking.
- **Tools.** The JSON schema comes from type hints and the docstring, so the schema and the implementation cannot drift apart.
- **Permissions.** Policies include allow-all, read-only, glob rules over tool names, and a caller-supplied function that can read the arguments.
- **Budgets.** A turn cap, and a cost cap that stops before the request that would cross the line.
- **Well-formed results.** Every tool-use block gets exactly one tool result. A crashing tool becomes an error result. Oversized output is truncated before it enters context.
- **Containment.** Every path is resolved and checked against the workspace, including paths found by glob or grep.
- **Transcript.** Append-only. Thinking blocks stay bound to the conversation that produced them.
- **Tests.** The suite drives the loop offline. At last count that was 214 tests, one of which skips without symlink privileges.

## 4. Failure points, and how success was evaluated

The interesting failures are operational:

- A write tool runs when the session was supposed to be read-only.
- A glob walks out of the workspace.
- A cost cap is configured for a model with no local price, so the run looks capped and is not.
- A transcript is rewritten, and the earlier reasoning is lost.
- A tool crash aborts the run instead of returning an error the model can see.

Success is a loop that keeps those invariants under test. The current suite is the evaluation, not a claim that the project is finished.

## 5. What a human still had to approve

Permission policy is a human design choice. In the command-line surface, read-only tools can run unprompted, and other tools ask unless the operator has chosen a broader policy. A person still decides what the agent is allowed to touch.

## 6. What can be shown publicly

The architecture, the control points, and the fact that this is a work in progress. The repository remains private while it is being prepared for public release. Known limits include a single-threaded loop, one conversation per agent, and incomplete handling of some interrupt and timeout cases.

## Current limitations

- No subagents.
- A tool timeout stops waiting; it does not always kill the worker.
- Local price tables are estimates, not invoices.
- Server tools such as web search are not first-class configuration yet.
