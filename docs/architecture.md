# How CiteBeacon works

CiteBeacon helps readers trace answers to pages in long PDFs. The indexed reader runs on a Mac. Its browser interface talks to a Python process on the same machine.

The reader parses a PDF in an isolated worker. It groups text by subject and carries column headings into split tables. Verification checks the extracted evidence against the document. A page can remain incomplete even when other pages are searchable.

The indexed reader stores passages and vectors in SQLite. It combines text matches with local BGE embeddings. A hosted answer uses selected passages. The reader checks returned evidence references before showing claims. A valid reference alone cannot establish that the claim is correct.

Follow the implementation in `insurance_rag/pdf_reader/` from `indexing.py` through `chunks.py`, `verification.py`, `magazine_index.py` and `indexed_answers.py`.
