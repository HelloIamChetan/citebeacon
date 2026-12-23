# CiteBeacon

Ask questions about your PDFs and follow each citation back to the page it came from. The reader supports complex layouts, tables and charts.

The reader groups passages by subject, keeps table headers with rows, and links search results to page locations. You can search locally or opt into hosted answers that cite the indexed evidence. Check the cited page before relying on an answer. Extraction can miss text and misread rows.

[Read the product primer](primer.md) · [Download the offline HTML guide](https://raw.githubusercontent.com/HelloIamChetan/citebeacon/main/primer.html) · [Contributor guide](AGENTS.md) · [Open questions](knowledge/index.md)

## Try the fictional example

Start with nine offline chunking tests. They use invented articles and tables to check how the reader handles long passages, repeated headers and changes of subject. No model, credentials or PDFs are needed for these checks.

From the repository root on macOS with Python 3.13, run

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ingestion.txt
python -m unittest discover -s tests -p test_pdf_chunks.py -v
```

To open the empty library, run

```sh
python -m insurance_rag.pdf_reader --indexes --port 8769
```

Visit [Ask your PDFs](http://127.0.0.1:8769/) on the same machine. Stop the server with Ctrl-C.

## What the repository includes

- [PDF reader](insurance_rag/pdf_reader/) contains the browser interface, parsing workers, library and answer generation.
- [Chunking](insurance_rag/pdf_reader/chunks.py) and [verification](insurance_rag/pdf_reader/verification.py) connect passages to supporting pages.
- [Indexing](insurance_rag/pdf_reader/magazine_index.py) and [search](insurance_rag/pdf_reader/search.py) combine text and embedding retrieval.
- [Insurance pipeline](insurance_rag/) includes ingestion, policy comparisons and evidence checks. Workflows tied to specific policy editions are for reference only. Their source files, approval records, comparison profiles and private verification hashes are excluded.

The fictional policy in `docs/test docs/fictional_health_policy.txt` supports offline attachment and evidence checks. The public catalogue uses a synthetic build identity. The [native vector database examples](config/vector-db/) and [target refresh tool](tools/refresh_native_vector_target.py) require a separately provisioned local instance. See [test setup](docs/TESTS.md) for focused checks.

## Local setup beyond the preview

CiteBeacon is in development. The preview starts without a populated index. Processing and searching new PDFs require additional components that are not bundled.

- The [worker builder](insurance_rag/pdf_reader/build_worker.py) uses macOS sandboxing, code signing and Swift. Check the [tool versions](insurance_rag/inspection_artifacts.py) before building the parser, verification and financial workers with the respective flags `--parser`, `--verify` and `--financial` via `python -m insurance_rag.pdf_reader.build_worker`.
- Embedding retrieval needs [indexing dependencies](requirements-indexing.txt) and the model files listed in the [BGE profile](config/learning-embeddings/bge-small.profile.json) under `outputs/models/bge-small-en-v1.5/`. The indexed reader uses SQLite. The separate backend in `search.py` checks the native Qdrant binary at `tools/qdrant-native/v1.20.2/qdrant`.
- Hosted answers and optional vision processing can send questions, document excerpts or images to external providers and incur charges. Use fictional documents for experiments and leave hosted features off for local-only work.

No policy PDFs, personal library, saved answers, credentials or prebuilt indexes are distributed here.
