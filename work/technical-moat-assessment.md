---
layout: case-study
title: Could a bank build this product itself?
permalink: /work/technical-moat-assessment/
kicker: Technical diligence
summary: A founder says the company’s reconciliation engine is proprietary. I want to know what a bank’s own engineering team would have to recreate.
description: A fictional reconciliation product illustrates how I test a technical claim and assess what a competitor could reproduce.
---

I evaluate product architecture, engineering quality and competitive advantages for prospective and existing investments at Paladin. Harbor Ledger is a fictional example of how I approach that work.

## Start with the claim

Suppose Harbor Ledger reconciles payments across a bank’s internal systems. Its documentation describes a proprietary algorithm. A look at the public code shows a wrapper around an open-source matcher.

That tells me what the public component does. The company could still have valuable private software, unusual data access or years of work embedded in the way people resolve exceptions. I’d separate those possibilities before drawing a conclusion.

## Put a specific competitor in the picture

For a bank with an internal engineering team, I’d break the task into three parts.

| Part | What I’d investigate |
| --- | --- |
| Matching | Run the open-source component on the same difficult cases. Which errors does Harbor Ledger prevent? |
| Integration | Identify what the bank already has and what it would need to build to connect its ledgers. |
| Exceptions | Observe how staff resolve partial payments, reversals and duplicates. Could a competitor reproduce the rules and review history? |

## What would change my view?

A repeatable improvement on difficult matches would support a claim about the algorithm. Fewer unresolved cases with the same matcher would point me toward the surrounding product. Those findings imply different development costs and different competitive risks.

Without comparable tests, I’d leave the algorithm claim open. My assessment distinguishes what I could verify, what I inferred and what evidence would change the conclusion. A reviewer can challenge my reasoning against those sources before the investment team acts.
