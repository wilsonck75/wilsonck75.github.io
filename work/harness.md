---
layout: case-study
title: What happens when an agent asks to write a file?
permalink: /work/harness/
kicker: Agent engineering
summary: I built a small Python agent loop around the Claude Messages API so I could inspect what happens between a tool request and its result.
status: Work in progress. The repository is private. The example below illustrates the behavior of a read-only session.
description: An agent prototype with permission checks, spending limits and offline tests. Follow a refused write through the loop.
---

## A refused write

Imagine asking the agent to review a report and save its findings. The operator has allowed reading only.

| Step | What happens |
| --- | --- |
| Read | The agent requests the report. The policy permits the read. |
| Write | The agent asks to save a file. The policy denies the request before the write runs. |
| Recover | The loop returns the refusal as a tool result. The agent can present the findings in the conversation instead. |

The detail I care about is the final step. If a denied request simply disappears, the next model turn has an incomplete record. I return exactly one result for each requested tool call, including failures. Tool exceptions become error results and oversized output is shortened before it enters the conversation.

## Where the controls live

The tool registry builds input schemas from Python type hints and documentation. The permission policy can inspect tool names and arguments. File tools resolve paths and check that they stay inside the workspace, including paths discovered during a search.

A turn limit bounds the number of requests. Before each request, the loop checks estimated spend so far. **Once the estimate reaches the budget, the loop stops making requests.** The last request can overshoot. The estimate uses local prices, and the configuration rejects a cost limit for an unpriced model.

## Testing the loop offline

The suite includes 214 tests, one of which skips without permission to create symbolic links. A scripted client supplies responses to the same loop that handles live requests. That lets me test a refusal, a crash or several tool calls in a single response without a network connection. I can check the order and number of results against the transcript.

One open issue is cancellation. A timeout can stop the loop waiting while a worker continues running. An interrupted operation may still have taken effect. Before retrying, the agent needs to check what actually happened.
