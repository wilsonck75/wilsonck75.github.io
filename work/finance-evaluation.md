---
layout: case-study
title: What makes a financial analysis pass review?
permalink: /work/finance-evaluation/
kicker: Uber AI Solutions
summary: Two reviewers can agree on every number in a financial analysis and disagree on whether the answer is usable. My job has included figuring out why.
description: How I design finance tasks, check reference calculations and help reviewers apply the same scoring rules.
---

## Can another reviewer reproduce the answer?

Suppose an agent reports that a company’s gross margin improved. The math is right, but it compares the latest quarter with the immediately preceding quarter. The assignment asked for a year-over-year comparison.

I’d give credit for the arithmetic and flag the wrong comparison period. The direction of the year-over-year change can be the opposite. [Work through the numbers]({{ '/writing/evaluate-a-finance-agent/' | relative_url }}) in an original, fictional exercise.

## From task design to lead review

During my first contract through Uber AI Solutions, from November 2025 to April 2026, I designed financial tasks, wrote scoring rubrics and independently checked the reference calculations. I looked for mistakes in reasoning, data interpretation and assumptions.

I was promoted from prompt engineer to lead reviewer. I helped about ten contributors apply consistent standards and supported early evaluations of agents. When two reviewers scored the same error differently, the rubric needed to make the judgment explicit. Does using the wrong period invalidate the conclusion even if the arithmetic is correct?

## Evaluating work across several steps

In a separate part-time contract that began in October 2026, I develop and evaluate tasks in investment research, financial planning and analysis, macroeconomics, presentations and dashboards.

I use synthetic data and check the reasoning, accuracy, task completion and quality of the deliverable. A dashboard can be polished and still omit the one figure the assignment required. I want the score to tell the person improving the system exactly where to look.

This work is distinct from [testing financial document extraction at Paladin]({{ '/work/document-extraction/' | relative_url }}). The examples here are illustrative and contain no client evaluation items.
