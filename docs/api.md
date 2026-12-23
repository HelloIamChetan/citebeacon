# Browser routes

The indexed reader serves its interface at GET `/`. These routes are internal to the browser session. CiteBeacon offers no stable API for other applications.

POST `/upload` accepts a PDF with filename, local-only choice and settings revision in request headers. POST `/status` reports progress and POST `/indexes` refreshes the library.

POST `/search` takes a query and selection. POST `/ask` also takes the current document IDs and settings revision. POST `/page` takes a document ID and page number for the preview.

POST `/settings` reads preferences. POST `/configure` changes a file’s privacy or the library’s sharing and spending settings. The handler in `insurance_rag/pdf_reader/__main__.py` returns 403 for a session check failure and 409 for a reader problem.
