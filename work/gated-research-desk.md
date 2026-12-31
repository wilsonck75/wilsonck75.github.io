---
layout: case-study
title: A gated research desk
permalink: /work/gated-research-desk/
kicker: Methods only
summary: "A shared research library needs one scope stop, primary-source citation, a ban on invented figures, and a human merge gate."
description: Methods note for a gated research desk, using a synthetic topic.
---

<p class="synthetic">Synthetic topic: “How should a fictional industrial distributor document warranty-reserve policy in a public 10-K?” No real papers, catalog entries, deal folders, or findings are published.</p>

## 1. The user, and the decision

A research user needs a paper they can trust enough to read, not a pile of generated notes. The decision is whether a draft is in scope, sourced, and fit to merge into the shared library.

## 2. Constraints

- One scope stop, then execution. The work should not wander into a second question halfway through.
- Claims cite primary sources.
- Agents must not invent vendor companies, funding figures, or identifiers.
- Delivery is a paper. A human is the merge and quality gate.
- Membership is the access control.

## 3. What I designed and built

The method is a gated desk, not a deployable app:

1. State the question and stop for scope.
2. Execute against primary sources.
3. Run prose checks.
4. Refuse invented companies, figures, or identifiers.
5. Hold a human merge gate before the paper enters the library.

On the synthetic topic, a draft that cites a made-up warranty-reserve survey fails the gate even if the prose is clean.

## 4. Failure points, and how success was evaluated

Failures: skipping the scope stop, citing a summary instead of the filing, inventing a figure to fill a gap, and merging because the draft “looks finished.”

Success is a paper whose claims can be walked back to a primary source, and a merge decision a person actually made.

## 5. What a human still had to approve

A person confirms scope and merges the paper. The model drafts. It does not publish into the library.

## 6. What can be shown publicly

The gate, the citation rule, and the synthetic topic. Real papers, topics, deal folders, and findings stay private.
