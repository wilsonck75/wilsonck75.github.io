---
layout: case-study
title: Building a reviewable AI workflow for investment operations
permalink: /work/investment-operations/
kicker: Paladin · sanitized
summary: "A financial institution needs numbers it can defend. The useful system is the one that knows which source owns a fact, cites the page, and stops for a person before anything is treated as distributable."
description: Sanitized architecture case study for a reviewable investment-operations workflow. Synthetic examples only.
---

<p class="synthetic">This page uses a synthetic company, a synthetic board excerpt, and a synthetic exception. It does not publish firm data, deals, holdings, internal metrics, schemas, internal URLs, or code.</p>

## 1. The user, and the decision

The users are investment and operations staff who have to answer a recurring question: what do we actually know about this company this quarter, and is that knowledge solid enough to brief a reviewer?

At the start, the request often sounds like “can the model just read the board pack?” The real objective is narrower and harder. Someone needs a cited figure, a definition, a period, and a record of what was checked. They also need to know what is missing.

The customer-facing analogue is discovery. Sit with the people who already do the work. Watch which file they open first, which number they refuse to take from a slide, and which exception they escalate. Then turn that into a workflow.

## 2. Constraints

- Different systems own different facts. Membership, valuations, official financials, and board materials are not interchangeable.
- External market data may suggest. It does not overwrite internal truth.
- Board decks mix prose, charts, and image tables. Official statements remain the authority for full statements.
- A disputed number cannot be released because a model sounded confident.
- Cost, filing, and distribution all have operational limits. A brief is not distributable until a person signs off.

## 3. What I designed and built

The operating pattern has five steps.

1. **Ingest.** Spreadsheet financials can be parsed deterministically. PDF and slide decks go through a model path. New files are fingerprinted. A different file is never overwritten. Ambiguous files are parked for review.
2. **Extract with citations.** A vision extractor reads charts and image tables, cites pages, keeps the printed label, and records currency and period. It refuses to invent unlabeled chart points.
3. **Validate.** Stored values are checked for identities, units, quarter-over-quarter jumps, and cross-source disagreement.
4. **Verify a sample against source.** A separate pass re-reads the source document for sampled claims. Trust is computed from that evidence.
5. **Hold a human gate.** Exception lists, weekly briefs, and anything treated as distributable wait for a person.

A weekly deal-review brief follows the same order. First resolve the materials, reconcile them against the agenda, classify files, extract text, and OCR image-only PDFs. Only then does a model write the brief. Image-only files are flagged, never dropped.

### Synthetic walkthrough

<p class="synthetic">Synthetic company: Northline Components. Synthetic period: Q3. These figures are invented for illustration.</p>

**Board excerpt, page 4.** A slide titled “Q3 operating snapshot” shows revenue of $42.6 million and a gross margin of 31%. The chart has no labeled point for operating cash flow.

**Extracted table**

| Metric | Value | Period | Page | Status |
| --- | ---: | --- | ---: | --- |
| Revenue | $42.6 million | Q3 | 4 | Cited |
| Gross margin | 31% | Q3 | 4 | Cited |
| Operating cash flow | — | Q3 | 4 | Not extracted; unlabeled chart |

**Validation flag.** The official statement extract, treated here as the authority for full statements, shows Q3 revenue of $41.9 million. The board slide and the statement disagree.

**Human review note.** “Hold revenue. Statement remains the source of record. Ask the deal team whether the slide is a preliminary figure. Do not distribute the brief.”

## 4. Failure points, and how success was evaluated

Typical failures:

- The model fills an unlabeled chart point.
- A board figure overwrites an official statement.
- An image-only PDF is dropped because text extraction returned nothing.
- A brief is written before the file set is complete.
- A filing step overwrites a different document with the same name.

Success is not a fluent paragraph. Success is a cited value, a recorded definition and period, a validation result, and a sample that still matches the source on re-read. Extraction quality can be scored against a gold set: recall, precision, value accuracy, page attribution, and period match. The companion extraction study shows that method with synthetic labels.

## 5. What a human still had to approve

The model is not allowed to decide:

- whether a required file exists
- whether an empty extraction is acceptable
- whether a disputed number is released
- whether a brief is distributed

A person owns the exception list and the release.

## 6. What can be shown publicly

The operating pattern, the control points, and a synthetic walkthrough. The private platform, its repositories, schemas, screenshots, and firm documents stay private. A read-only research interface can be described as an internal prototype: cited answers, source-of-record versus external suggestion. Some of that interface is unfinished, including per-caller access control. It is not a finished firm-wide assistant.

This is investment-operations architecture for a regulated workflow. It is not a claim that any particular model vendor is a customer of the firm.
