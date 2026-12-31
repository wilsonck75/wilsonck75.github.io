---
layout: case-study
title: When a chart should produce a blank
permalink: /work/document-extraction/
kicker: Financial documents
summary: A model can find every number on a page and still give the reviewer one number too many.
description: Score a financial extraction against a synthetic board slide, including a chart with no value label.
---

## The source page

This fictional page from Northline Components illustrates the checks I use for financial documents at Paladin.

> **Page 7 · Customer metrics**<br>
> Ending annual recurring revenue (ARR) is $18.4 million at the end of Q3. Net revenue retention is 108% for the trailing twelve months. A chart shows new customer ARR by month. The March bar has no printed value.

The extractor needs to preserve the difference between a quarter-end balance and a trailing measure. It also needs to know when to stop.

| Metric on page 7 | Period | Expected value |
| --- | --- | ---: |
| Ending ARR | Q3 end | USD 18.4M |
| Net revenue retention | Trailing 12 months | 108% |
| New customer ARR | March | Unstated |

## A scoring example

Suppose an extractor returns the first two figures correctly and adds **$1.2 million** for March. A reviewer who checks only for missing values would give it full marks.

- **Recall is 2 out of 2.** It found both stated values.
- **Precision is 2 out of 3.** One of its three numerical claims lacks support.
- **The March entry fails.** Even a plausible estimate has no printed figure to cite.

These scores describe this exercise only. In a larger evaluation I also check the value, page and period independently against a reference set prepared by a reviewer.

## How a reviewer gets back to the evidence

I keep the original metric label, currency, period, page and document version with the extraction. When a reviewer looks up ARR, the result points back to the source excerpt. That makes it easier to spot a similar label from the wrong quarter or a revised deck.

The next question is what happens when [two credible sources disagree]({{ '/work/investment-operations/' | relative_url }}).
