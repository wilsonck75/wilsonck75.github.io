---
layout: note
title: Right math, wrong quarter
permalink: /writing/evaluate-a-finance-agent/
description: Test a finance agent on gross margin. A single choice of comparison period reverses the conclusion.
---

A finance agent can calculate every percentage correctly and still reverse the conclusion. Here’s a simple test I’d give it. The figures and sample answer are fictional.

> Did gross margin improve year over year in Q3 2026? Show your calculation and give the change in basis points.

All dollar amounts are in millions.

| Period | Revenue | Gross profit | Gross margin |
| --- | ---: | ---: | ---: |
| Q3 2025 | $50.0 | $16.0 | 32.0% |
| Q2 2026 | $60.0 | $18.0 | 30.0% |
| Q3 2026 | $60.0 | $18.6 | 31.0% |

## A plausible answer

“Yes. Gross margin rose from 30% to 31%, an improvement of 100 basis points.”

The arithmetic checks out. The agent compared Q3 with Q2 of the same year.

## What I’d want the reviewer to see

Q3 2026 gross margin was 31% ($18.6M ÷ $60M), down from 32% ($16M ÷ $50M) in Q3 2025. Gross margin **fell 100 basis points year over year**, even as it rose 100 basis points from the previous quarter.

## How I’d score it

I’d score period selection, arithmetic and direction separately. The first answer earns credit for arithmetic and fails the task. In a brief, I’d put both period labels beside the conclusion so a reviewer could spot the mistake.

For a longer assignment I also check whether the agent finished every step and delivered what was requested. The [finance evaluation case study]({{ '/work/finance-evaluation/' | relative_url }}) explains how I approach those judgments across reviewers.
