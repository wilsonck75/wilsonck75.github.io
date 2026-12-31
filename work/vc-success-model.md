---
layout: case-study
title: VC success predictive model
permalink: /work/vc-success-model/
kicker: Methods only
summary: The question is whether an early-stage company will raise a successful follow-on or exit within three years of its first equity round, using only information available at that first round.
description: Methods case study for a leakage-aware VC success model. No vendor data, scores, or private repository.
---

## 1. The user, and the decision

A sourcing or investment user needs a decision aid, not an oracle. After a criteria gate, the question is: given what was knowable at the first equity round, how likely is this company to reach Series B or an exit within three years?

The model is useful only if it respects that clock. Information that arrived later cannot be allowed to leak into the features.

## 2. Constraints

- Features must be available at the anchor date, the first equity round.
- Vendor data, company-level scores, live sourcing lists, and any later scorer outputs stay private.
- A probability is not a reason to skip the criteria gate.
- The public write-up is methods only. The repository stays private.

## 3. What I designed and built

The method is a supervised classification problem with a strict time cut.

1. Define the label: Series B or exit within three years of the first equity round.
2. Freeze features at that first round.
3. Split by time, so later companies are not used to score earlier ones.
4. Train and compare models on that leakage-aware table.
5. Use the score only after a criteria gate, as one input to a human decision.

The operating use is a daily leads workflow: first the gate, then the model as a ranking aid. The public page does not show the gate rules, the vendor fields, or any ranked list.

## 4. Failure points, and how success was evaluated

The first failure is leakage. A feature that looks predictive because it encodes a later round is not a feature. Other failures: a random split that mixes future and past, a label window that is not yet complete, and treating a high score as a decision.

Success is a model whose evaluation respects the anchor date and the temporal split, and whose output is interpreted as a decision aid. Public copy does not report live scores or company-level results.

## 5. What a human still had to approve

A person still decides which companies enter the gate, whether a score is worth a closer look, and whether any later action is taken. The model does not source, contact, or approve.

## 6. What can be shown publicly

The decision, the leakage rule, the temporal split, and the intended use after a criteria gate. Vendor extracts, scores, sourcing lists, and the private repository are not published.
