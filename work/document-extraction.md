---
layout: case-study
title: Financial-document extraction, retrieval, and evaluation
permalink: /work/document-extraction/
kicker: Paladin · sanitized
summary: "Document-heavy finance work needs the printed label, the page, the currency, and the period. A gold-set eval is how you find out whether the extractor actually kept them."
description: Sanitized extraction and evaluation case study using a synthetic board-style example.
---

<p class="synthetic">The deck, metrics, and gold labels below are synthetic. No real board materials, gold files, or firm scores are published.</p>

## 1. The user, and the decision

Investment staff need to take a figure from a board pack into a review without losing the context that makes the figure usable. The decision is not “what did the model say?” It is “can I defend this number, this definition, and this period if someone asks where it came from?”

The discovery step is the same as the operations study. Sit with the people who mark up decks today. Watch which labels they trust, which charts they re-key by hand, and which questions they send back. Then build a prototype that preserves those distinctions.

## 2. Constraints

- Board materials are multimodal. A chart is not a table. An unlabeled point is not a fact.
- Metric names drift. “ARR,” “revenue,” and “bookings” are not synonyms.
- Currency and period are part of the value.
- Official financial statements remain the authority for full statements.
- Retrieval has to return a source path, a page, and a content hash. A nearest-neighbor paragraph is not enough.

## 3. What I designed and built

The workflow is:

1. Inventory the document.
2. Extract text, tables, and page images.
3. Ask the model to extract labeled metrics with page citations, printed labels, currency, and period.
4. Store the extraction beside the citation, not as a naked number.
5. Retrieve later by entity and metric, returning the cited snippet.
6. Score a sample against a gold set.

### Synthetic board-style page

<p class="synthetic">Synthetic company: Northline Components. Page 7 of a synthetic quarterly board deck.</p>

> **Page 7 — Customer metrics**  
> Ending ARR: $18.4 million (USD), Q3.  
> Net revenue retention: 108%, trailing twelve months.  
> Chart: “New logo ARR by month.” March bar is drawn, unlabeled.

**Extraction a reviewer can use**

| Printed label | Value | Currency | Period | Page |
| --- | ---: | --- | --- | ---: |
| Ending ARR | 18.4 million | USD | Q3 | 7 |
| Net revenue retention | 108% | — | TTM | 7 |

**Miss the eval should catch.** If the extractor reports March new-logo ARR as $1.2 million from the unlabeled bar, that is a false extraction. The gold label for that chart point is “not stated.”

## 4. Failure points, and how success was evaluated

A gold set for this kind of work scores:

- **Recall:** labeled metrics that should have been found
- **Precision:** extracted metrics that were actually on the page
- **Value accuracy:** the number matches the printed figure
- **Page attribution:** the citation points to the page that contains the figure
- **Period match:** Q3 is not silently treated as year-to-date

Other failures: dropping the printed label, converting currency without saying so, and retrieving a similar sentence from the wrong document.

This is in-house workflow evaluation. It pairs with the Uber evaluation study, which is external model review.

## 5. What a human still had to approve

A person still decides whether a cited figure is fit for a brief, whether a statement overrides a slide, and whether an extraction miss is acceptable for the decision at hand. The model extracts. It does not release.

## 6. What can be shown publicly

The method, the citation requirements, and a synthetic gold-set example. Real decks, real gold files, real scores, and private code stay unpublished.
