---
layout: note
title: The missing board pack
permalink: /writing/model-should-not-decide-file-exists/
description: An image-only PDF can disappear from a summary even when it is sitting in the right folder.
---

Imagine the agenda lists five companies. The folder contains five board packs. The brief covers four. Where did the fifth company go?

One possibility is a scanned PDF. A text extractor sees an empty document and the model writes a coherent summary of everything else. If the reviewer only reads the summary, the missing company is easy to overlook.

I separate three questions before asking a model to draft.

1. **Did the file arrive?** Compare the agenda with the inventory in the document store.
2. **Could we read it?** Record the page count and extraction result for each file. A scan might need optical character recognition.
3. **Did the brief cover it?** Reconcile the draft against the inventory and show any unresolved gaps to a reviewer.

I want the reviewer to see that fifth file even when the system can’t read a word of it.

[How I prepare an investment brief]({{ '/work/investment-operations/' | relative_url }})
