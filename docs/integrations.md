# Local tools and hosted services

The public preview opens an empty library. To process new files, the worker builder needs macOS signing tools, Swift and matching extraction dependencies. The README links to the version checks.

The indexed reader loads BGE model files locally using the ONNX backend. Its SQLite lookup runs without a Qdrant service. The separate Search class in `search.py` uses native Qdrant.

Hosted answers use OpenAI. The indexed answer request includes the question and evidence passages. Separate optional vision workflows can transmit page images. Keep those workflows off when working locally. The offline example needs neither a provider nor a model download.
