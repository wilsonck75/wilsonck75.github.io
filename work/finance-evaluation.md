---
layout: case-study
title: Finance workflows and model review
permalink: /work/finance-evaluation/
kicker: Uber AI Solutions
summary: "Finance evaluation is useful when a task, a rubric, and a reference calculation can change a go or no-go decision. Fluency is not the score."
description: Evaluation case study for finance workflows. Client identity and real eval items are omitted.
---

## 1. The user, and the decision

The users are people who have to decide whether a model or an agent workflow is fit for finance work. The decision is a go or no-go on a task family: investment research, financial planning and analysis, macroeconomic analysis, or the creation of presentations and dashboards.

The earlier engagement was model evaluation for financial services. I designed finance-specific tasks and scoring rubrics, independently validated reference calculations, and identified weaknesses in reasoning, assumptions, and data interpretation. I was promoted from prompt engineer to lead reviewer, calibrating evaluations across approximately 10 contributors and supporting early agentic workflow evaluations.

The current engagement evaluates multistep agentic workflows. Test cases are original. Evaluation uses synthetic data derived from real-world examples, comparing accuracy, reasoning, task completion, and deliverable quality.

## 2. Constraints

- Real eval items stay unpublished.
- Synthetic cases on this page are not derived from those workflows.
- A reference calculation has to be checked independently. The model’s arithmetic is not the answer key.
- Client identity is omitted.
- A rubric has to be calibratable across reviewers.

## 3. What I designed and built

The evaluation pattern is:

1. Write a finance task with a known decision and a checkable reference.
2. Define a rubric for accuracy, reasoning, task completion, and deliverable quality.
3. Independently validate the reference calculation.
4. Score the model or workflow against that rubric.
5. Record failure modes that a fluent answer can hide: wrong assumption, wrong period, wrong unit, incomplete deliverable, or a calculation that cannot be reproduced.
6. Use the result to change a go or no-go decision, not only to produce a leaderboard.

As lead reviewer, the additional job was calibration: making sure different contributors applied the same rubric to the same kind of error.

## 4. Failure points, and how success was evaluated

Common finance failures:

- The narrative is coherent and the calculation is wrong.
- The model uses the wrong period or the wrong share count.
- An assumption is buried in prose and never stated.
- A dashboard or presentation looks finished and omits the figure the task required.
- Reviewers disagree because the rubric left a judgment call unnamed.

Success is a task a second reviewer can score the same way, a reference a person can recompute, and a failure mode specific enough to change the decision.

## 5. What a human still had to approve

A person still owns the reference calculation, the rubric, and the go or no-go. The model’s self-score is not the evaluation.

## 6. What can be shown publicly

The evaluation pattern, the role, and the kinds of finance tasks. Real items, real scores, and client identity are not published. This study is external model review. The Paladin extraction study is in-house workflow evaluation.
