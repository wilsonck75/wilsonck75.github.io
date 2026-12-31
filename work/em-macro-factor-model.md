---
layout: case-study
title: When emerging markets move together
permalink: /work/em-macro-factor-model/
kicker: Portfolio risk
summary: A portfolio can hold companies across several continents and still be making one large bet on the dollar or global financing conditions.
description: A rolling factor model shows how the relationship between local equity markets and global macro conditions changes in periods of stress.
---

## The question I wanted to answer

When several country positions fall together, how much of the move can we explain with the same set of global market factors? A single estimate over the entire sample can hide the periods when diversification matters most.

## Building the model

I assembled country equity indices and global measures of dollar strength, oil prices, U.S. yields, volatility, credit spreads and the yield curve. I used returns for price series and changes where a percentage return could be misleading, such as a spread crossing zero.

Several of those variables move together. I standardized the inputs and used principal component analysis to summarize the common movements. I then regressed each market’s returns on the leading components and repeated the exercise over rolling windows.

The statistic I wanted to see over time was R², the share of variation in each market’s returns explained by the fitted model. I checked the component weights to understand which factors were moving together. Adding more components would improve the in-sample fit, so I looked for the point where each additional component contributed little.

## What I found

In the sample I studied, the global factors explained relatively little during calmer periods and much more during episodes of stress. Brazil and Mexico showed more consistent sensitivity to those factors than several of the Asian markets I examined.

For a portfolio manager, a jump in that relationship is a reason to revisit exposures. Which holdings are sensitive to the same change in financing conditions? Would a hedge still work? The historical fit alone cannot tell me what to buy or sell.

The underlying market series are licensed. I’ve summarized the method and findings here.
