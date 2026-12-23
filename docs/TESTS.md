# What the tests cover

After installing the preview dependencies, run `python -m unittest discover -s tests -p test_pdf_chunks.py -v` from the repository root.

The nine fictional cases cover subject boundaries, repeated table headers, gaps, bylines, advertisements, columns and continuation labels. They exercise chunking without sending data to a provider.

For the fictional policy and citation checks, install the indexing dependencies and run `python -m unittest discover -s tests -p test_evidence_selection.py`. The controlled results use a synthetic build identity. The attachment CLI tests also need the test dependencies in `requirements-embedding-tests.txt`. Use a separate test environment.

For the upload and search flow on macOS, install the local BGE files and build the signed workers as described in the README. Build the default worker with `python -m insurance_rag.pdf_reader.build_worker` as well. Run `python -m unittest discover -s tests -p test_pdf_index_home.py -k test_import_restart_search`. The test uploads an invented PDF, searches it, checks a simulated answer and reopens the library.

Passing these checks leaves extraction accuracy, retrieval quality, sharing enforcement and hosted answer correctness unverified. Inspect a cited page before relying on a result.
