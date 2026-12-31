---
layout: case-study
title: Emerging-markets macro factor model
permalink: /work/em-macro-factor-model/
kicker: Methods only
summary: "How much of emerging-market equity performance is global macro, and how much is local? A PCA factor model can answer that as a regime question, without republishing the licensed series."
description: Methods case study for an emerging-markets macro factor model. No dataset download.
---

## 1. The user, and the decision

A portfolio manager or risk reviewer needs to know whether an emerging-market book is behaving like a set of local stories or like one macro trade. The decision is about risk attribution, diversification, and stress: when do correlations rise, and which markets usually move first?

## 2. Constraints

- The underlying market and macro series used in the original study are licensed and not redistributable.
- This page does not publish the dataset, a download link, or the series.
- Daily returns are noisy. A full-sample fit can hide regime changes.
- Macro variables overlap. That is why a compression step is useful.

## 3. What I designed and built

The method:

1. Collect country equity index levels and a small set of global macro series: dollar strength, oil, U.S. yields, volatility, credit spreads, and the term spread.
2. Convert levels to returns. Treat the term spread carefully if it can change sign.
3. Standardize the macro matrix and extract principal components.
4. Regress each market’s returns on the leading components.
5. Repeat in a rolling window so the fit can change through time.

The first components in that design usually separate rates and financing conditions, dollar and risk sentiment, and the yield-curve signal. The useful output is not a forecast. It is a map of which markets are more macro-sensitive, and when that sensitivity spikes.

## 4. Failure points, and how success was evaluated

Failures: treating PCA as a black box, adding components after the marginal fit has flattened, reading a full-sample R² as a constant, and publishing licensed data because a notebook needed a CSV.

Success is an interpretable factor set, a cross-section a portfolio manager can argue with, and a rolling view that shows stress regimes. In the original study, macro influence was modest in calm periods and much stronger in global stress. Brazil and Mexico were more consistently macro-sensitive than several Asian markets. Those are method findings, not a republished series.

## 5. What a human still had to approve

A person still decides whether a rise in macro fit is a reason to change hedges, weights, or the narrative around a weak month. The model detects a regime. It does not trade.

## 6. What can be shown publicly

The method, the decision, and the qualitative findings. The licensed dataset is not available here, and this page does not link to it.
