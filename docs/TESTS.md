# What the tests cover

After installing the preview dependencies, run `python -m unittest discover -s tests -p test_pdf_chunks.py -v` from the repository root.

The nine fictional cases cover subject boundaries, repeated table headers, gaps, bylines, advertisements, columns and continuation labels. They exercise chunking without sending data to a provider.

Passing these checks leaves extraction accuracy, retrieval quality, sharing enforcement and hosted answer correctness unverified. Inspect a cited page before relying on a result.
