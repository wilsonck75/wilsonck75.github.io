---
layout: case-study
title: Which revenue figure goes in the brief?
permalink: /work/investment-operations/
kicker: Portfolio monitoring
summary: Northline’s board deck shows $42.6 million in Q3 revenue. The financial statement shows $41.9 million. The difference is $700,000. Should the brief go out?
description: A fictional company’s board deck and financial statement disagree. See what a reviewer needs before releasing a quarterly brief.
---

> **Hold the brief.** Keep the statement as the official record and ask the deal team whether the slide used a preliminary figure. Both numbers stay visible until the reviewer resolves the difference.

Northline Components and its financials are fictional. This example illustrates how I designed a portfolio monitoring workflow at Paladin Capital Group.

## What the reviewer sees

| Source | Q3 revenue | Review note |
| --- | ---: | --- |
| Board deck, page 4 | $42.6M | Check whether the figure is preliminary. |
| Financial statement | $41.9M | Keep as the official figure. |

Page 4 also shows a gross margin of 31% and a chart of operating cash flow. The chart has no value label. I’d keep the margin with its citation and leave cash flow blank. An empty field tells the next reader what they still need to find.

## What I built

I started with the people who already prepared these reviews. Which document did they open first? Which number would they refuse to take from a slide? What would make them call the deal team?

Those answers determined where I used code, where I used a model and where a person still makes the decision.

1. **Inventory the documents.** Code checks the files, identifies duplicates and sets ambiguous files aside. A scanned PDF with no text still belongs in the inventory.
2. **Read each source on its own terms.** Parse spreadsheet cells directly. Use a vision model for slide images, charts and tables. Keep the printed label, period, currency and page with the value.
3. **Check the figures.** Test accounting relationships, unit changes, large quarter-to-quarter moves and conflicts between sources. A board slide can flag an issue with the statement. It cannot overwrite it.
4. **Go back to the page.** A separate pass checks a sample of extracted claims against the originals. Reviewers can inspect the evidence and decide whether to release the brief.

## How I test it

An extractor can copy every digit correctly and still attach a year-to-date figure to a single quarter. I score the number, period and page separately. The [document extraction example]({{ '/work/document-extraction/' | relative_url }}) shows how an invented value can slip past a check that only counts the figures a model found.

I use the same sequence for weekly deal reviews. Reconcile the agenda with the files, check for image-only PDFs and identify gaps before drafting. A read-only question-answering interface for this work remains a prototype.
