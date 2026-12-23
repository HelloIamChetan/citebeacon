# CiteBeacon reader guide

Read the guide here or open `primer.html` offline.

## How CiteBeacon works

CiteBeacon helps readers trace answers to pages in long PDFs. The indexed reader runs on a Mac. Its browser interface talks to a Python process on the same machine.

The reader parses a PDF in an isolated worker. It groups text by subject and carries column headings into split tables. Verification checks the extracted evidence against the document. A page can remain incomplete even when other pages are searchable.

The indexed reader stores passages and vectors in SQLite. It combines text matches with local BGE embeddings. A hosted answer uses selected passages. The reader checks returned evidence references before showing claims. A valid reference alone cannot establish that the claim is correct.

Follow the implementation in `insurance_rag/pdf_reader/` from `indexing.py` through `chunks.py`, `verification.py`, `magazine_index.py` and `indexed_answers.py`.

[Source topic](docs/architecture.md)

## From a PDF to a citation

Upload and index PDF. Choose whether the file should stay local before selecting it. Processing creates local artifacts and an index. Check the coverage report before assuming every page was included.

Search locally. Select a PDF or search the library. The reader ranks matching passages on the device, including passages from local-only files. Check for failed sources alongside successful results.

Ask. Review sharing and the monthly limit. The reader filters out local-only files and sends the question and selected evidence when eligible passages exist. A request can incur a charge. If the library or sharing settings change, refresh and check the selection.

Check the answer. Open a citation and compare the passage with the original page. For example, if a fictional garden guide lists watering intervals by season, check both the plant row and the season heading before using a number.

[Source topic](docs/flows.md)

## Who can send what

The reader assumes a local user. It has no team accounts or administrator roles. The server binds to 127.0.0.1. It checks the host, browser origin, session and anti-forgery values on POST requests. Keep it on loopback.

Hosted answers require an enabled library setting. The choice persists across restarts and applies to future additions. Mark a document local only to exclude it from hosted answers while keeping it searchable locally.

The reader checks the selected sources and settings revision before sending evidence and again before accepting a reply. Turning off sharing cannot recall evidence already sent. See `Indexes._scope` and `Indexes.ask` in `indexing.py`.

[Source topic](docs/permissions.md)

## Browser routes

The indexed reader serves its interface at GET `/`. These routes are internal to the browser session. CiteBeacon offers no stable API for other applications.

POST `/upload` accepts a PDF with filename, local-only choice and settings revision in request headers. POST `/status` reports progress and POST `/indexes` refreshes the library.

POST `/search` takes a query and selection. POST `/ask` also takes the current document IDs and settings revision. POST `/page` takes a document ID and page number for the preview.

POST `/settings` reads preferences. POST `/configure` changes a file’s privacy or the library’s sharing and spending settings. The handler in `insurance_rag/pdf_reader/__main__.py` returns 403 for a session check failure and 409 for a reader problem.

[Source topic](docs/api.md)

## Local tools and hosted services

The public preview opens an empty library. To process new files, the worker builder needs macOS signing tools, Swift and matching extraction dependencies. The README links to the version checks.

The indexed reader loads BGE model files locally using the ONNX backend. Its SQLite lookup runs without a Qdrant service. The separate Search class in `search.py` uses native Qdrant.

Hosted answers use OpenAI. The indexed answer request includes the question and evidence passages. Separate optional vision workflows can transmit page images. Keep those workflows off when working locally. The offline example needs neither a provider nor a model download.

[Source topic](docs/integrations.md)

## Reader settings

Run `python -m insurance_rag.pdf_reader --indexes --port 8769` after the README setup. The `--indexes` flag selects the indexed library. The default port is 8768 when the flag for the port is omitted.

The provider reads `OPENAI_API_KEY` from the environment for hosted requests. Keep credentials in a local secret store. The library accepts a monthly limit of 1 to 100 US cents for hosted answers. That setting applies to this library only.

Uploads allow up to 50,000,000 bytes per PDF. Questions and searches accept up to 500 characters. Reader data lives under `outputs/pdf-reader/`. Keep this directory private.

[Source topic](docs/variables.md)

## What the tests cover

After installing the preview dependencies, run `python -m unittest discover -s tests -p test_pdf_chunks.py -v` from the repository root.

The nine fictional cases cover subject boundaries, repeated table headers, gaps, bylines, advertisements, columns and continuation labels. They exercise chunking without sending data to a provider.

For the fictional policy and citation checks, install the indexing dependencies and run `python -m unittest discover -s tests -p test_evidence_selection.py`. The controlled results use a synthetic build identity. The attachment CLI tests also need the test dependencies in `requirements-embedding-tests.txt`. Use a separate test environment.

For the upload and search flow on macOS, install the local BGE files and build the signed workers as described in the README. Build the default worker with `python -m insurance_rag.pdf_reader.build_worker` as well. Run `python -m unittest discover -s tests -p test_pdf_index_home.py -k test_import_restart_search`. The test uploads an invented PDF, searches it, checks a simulated answer and reopens the library.

Passing these checks leaves extraction accuracy, retrieval quality, sharing enforcement and hosted answer correctness unverified. Inspect a cited page before relying on a result.

[Source topic](docs/TESTS.md)

## Work outside the preview

Reproducible setup for a populated library remains open. The public snapshot omits native worker builds, model weights and saved indexes. A future walkthrough could use a fictional PDF and trace one local result back to its page.

The public example stops at chunking. A useful next check would follow a fictional table through retrieval and citation display, including a page with incomplete coverage. This is a proposal with no release commitment.

[Source topic](docs/BACKLOG.md)
