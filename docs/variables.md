# Reader settings

Run `python -m insurance_rag.pdf_reader --indexes --port 8769` after the README setup. The `--indexes` flag selects the indexed library. The default port is 8768 when the flag for the port is omitted.

The provider reads `OPENAI_API_KEY` from the environment for hosted requests. Keep credentials in a local secret store. The library accepts a monthly limit of 1 to 100 US cents for hosted answers. That setting applies to this library only.

Uploads allow up to 50,000,000 bytes per PDF. Questions and searches accept up to 500 characters. Reader data lives under `outputs/pdf-reader/`. Keep this directory private.
