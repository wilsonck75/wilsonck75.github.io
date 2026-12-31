---
layout: case-study
title: Predicting follow-on funding or exit within three years
permalink: /work/vc-success-model/
kicker: Venture research
summary: At the time of a company’s first equity round, what can we reasonably infer about its next three years?
description: How I define a venture funding outcome, avoid learning from future information and use the model to prioritize research.
---

An investment team can investigate only a fraction of the companies it sees. I built a classifier to help prioritize companies that already meet the team’s investment criteria.

## What counts as a positive outcome?

Starting at the first equity round, I look for an acquisition, an IPO or a qualifying follow-on within three years. A follow-on qualifies if it advances the company to a higher stage at Series B or later. The current definition also counts follow-ons with an unspecified stage.

That last choice matters. Some records confirm that a company raised money without saying which round it was. The broader definition captures those financings, so a positive result alone cannot establish that a company reached Series B. It also says nothing about the return an investor earned.

## Keep the clock honest

Imagine evaluating a company at its seed round using the headcount shown on its website today. A hiring surge after the next financing could give away the answer.

I restrict inputs to information available by the first round. Companies whose observation window is still open stay out of the historical training and test sets. I train on earlier cohorts and evaluate on later ones so the test resembles the decision the team faces.

## How I’d use a score

The daily sourcing process applies investment criteria first. The score helps order the remaining research queue. A person still decides which businesses merit a closer look, what to verify and whether to contact anyone.
