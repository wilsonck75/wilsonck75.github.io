---
layout: note
title: A model should not decide whether the file exists
permalink: /writing/model-should-not-decide-file-exists/
description: Completeness is a deterministic check. Generation comes after the file set is known.
---

A probabilistic model is the wrong system to answer a yes-or-no inventory question.

Did the board pack arrive? Was the image-only PDF included? Does the agenda match the file set? Those questions have a source of record: the folder, the mailbox, the document store. Retrieval and classification can be deterministic. The model can summarize after the set is known.

The failure mode is familiar. Text extraction returns nothing, the model writes around the gap, and the brief looks complete. The missing file was never flagged.

The rule is simple. Decide which system is allowed to assert that a file exists. Keep that check deterministic. Let the model extract or summarize only after the inventory is closed. Keep a person on release.
