"""Command-line entry point for local insurance evidence preparation and retrieval."""

import argparse
import json
from pathlib import Path
import sys

# Argument metadata stays dependency-free; legacy commands import their handlers
# only after parsing. These values match answers.FIELDS and comparison.DEFAULT_PROFILE.
ANSWER_FIELDS = ('base_sum_insured', 'room_and_icu', 'waiting_periods',
                 'copay_and_deductible', 'hospitalization_windows', 'restoration',
                 'exclusions_and_sublimits')
DEFAULT_PROFILE = Path(__file__).parent / 'profiles/four-policy-comparison.json'


def _run_chunks(args: argparse.Namespace) -> int:
    import codecs
    import hashlib
    import unicodedata

    from .chunking import CHUNKER, COUNTING_METHOD, ChunkingError, chunk_text, token_count, verify_coverage

    allowed = ('utf-8', 'utf-8-sig', 'utf-16', 'utf-16-le', 'utf-16-be',
               'utf-32', 'utf-32-le', 'utf-32-be', 'iso8859-1', 'cp1252')
    if sys.stdout is None:
        print('Chunks stopped: stdout is closed. Reopen or redirect stdout to a working '
              'destination and retry; no report was emitted.', file=sys.stderr)
        return 2
    writing_output = False
    try:
        try:
            encoding = codecs.lookup(args.encoding).name
        except LookupError as exc:
            raise ChunkingError(f'Unknown encoding {args.encoding!r}; choose one of {allowed}.') from exc
        if encoding not in allowed:
            raise ChunkingError(f'Unsupported encoding {args.encoding!r}; choose one of {allowed}.')
        raw = args.source.read_bytes()
        text = raw.decode(encoding, errors='strict')
        chunks = chunk_text(text, args.max_tokens)
        verify_coverage(text, chunks)
        report = {
            'source': str(args.source), 'encoding': encoding,
            'source_sha256': hashlib.sha256(raw).hexdigest(),
            'source_bytes': len(raw), 'decoded_chars': len(text),
            'chunker': CHUNKER, 'max_tokens': args.max_tokens,
            'counting_method': COUNTING_METHOD,
            'unicode_version': unicodedata.unidata_version,
            'chunks': [{'start': c.start, 'end': c.end, 'text': text[c.start:c.end],
                        'token_count': token_count(text[c.start:c.end]),
                        'oversized_heading': c.oversized_heading,
                        'section': c.section} for c in chunks],
        }
        payload = (json.dumps(report, ensure_ascii=True, indent=2) + '\n').encode('utf-8')
        writing_output = True
        sys.stdout.write(payload.decode('ascii'))
        sys.stdout.flush()
    except (OSError, ValueError, TypeError, LookupError, RuntimeError) as exc:
        if writing_output and isinstance(exc, OSError):
            # A failed buffered write otherwise gets retried at interpreter
            # shutdown, replacing our exit 2 with Python's flush-failure exit 120.
            import os
            try:
                descriptor = sys.stdout.fileno()
            except (AttributeError, OSError, ValueError):
                descriptor = None  # In-memory/custom streams have no OS buffer to redirect.
            if descriptor is not None:
                sink = os.open(os.devnull, os.O_WRONLY)
                try:
                    os.dup2(sink, descriptor)
                finally:
                    os.close(sink)
        print(f'Chunks stopped: {exc}. Supply a readable text file, its actual supported encoding, '
              'and a positive token limit; failed or partial stdout is invalid.', file=sys.stderr)
        return 2
    return 0


def _learning_error(message: str) -> None:
    """Report file-output command failures even if a standard stream is closed."""
    import os

    payload = message.encode('ascii', errors='backslashreplace').decode('ascii') + '\n'
    for stream in (sys.stderr, sys.stdout):
        if stream is None:
            continue
        try:
            stream.write(payload)
            stream.flush()
            return
        except (OSError, ValueError):
            # Prevent a buffered shutdown retry from changing exit 2 to 120.
            try:
                fd = stream.fileno()
                if fd in (1, 2):
                    sink = os.open(os.devnull, os.O_WRONLY)
                    if sink != fd:
                        try:
                            os.dup2(sink, fd)
                        finally:
                            os.close(sink)
                    # If open reused the closed fd, it already is the sink;
                    # closing it would recreate the shutdown flush failure.
            except (AttributeError, OSError, ValueError):
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=Path("input/health-insurance-corpus"), type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    chunks = commands.add_parser('chunks', help='Partition a text file without losing content.')
    chunks.add_argument('--source', required=True, type=Path)
    chunks.add_argument('--max-tokens', type=int, default=256)
    chunks.add_argument('--encoding', default='utf-8')
    commands.add_parser("scan", help="Inspect the four supported source editions.")
    commands.add_parser("confirmation-template", help="Print a source confirmation form with all approvals unset.")
    ingest = commands.add_parser("ingest", help="Extract and check the seed files into a new local output folder.")
    ingest.add_argument("--output", required=True, type=Path)
    ingest.add_argument("--confirmation", type=Path)
    index = commands.add_parser("index", help="Build local indexes from the pinned owner-confirmed seed run.")
    index.add_argument("--run", type=Path, required=True)
    index.add_argument("--model-dir", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True)
    retrieve = commands.add_parser("retrieve", help="Query the verified seed indexes without generating answers.")
    retrieve.add_argument("--run", type=Path, default=Path("outputs/ingestion/seed-owner-confirmed"))
    retrieve.add_argument("--indexes", type=Path, default=Path("outputs/indexes/seed-local-v1"))
    retrieve.add_argument("--model-dir", type=Path, default=Path("outputs/models/bge-small-en-v1.5"))
    retrieve.add_argument("--plan", choices=("health-guard-gold", "reassure-elite", "both"), required=True)
    lookup = retrieve.add_mutually_exclusive_group(required=True)
    lookup.add_argument("--query")
    lookup.add_argument("--ref", help="Look up an exact reference without semantic fallback.")
    retrieve.add_argument("--top", type=int, default=5)
    retrieve.add_argument("--expand", type=int, default=3)
    answer = commands.add_parser("answer", help="Draft structured seed comparison fields with verified PDF citations.")
    answer.add_argument("--run", type=Path, default=Path("outputs/ingestion/seed-owner-confirmed"))
    answer.add_argument("--indexes", type=Path, default=Path("outputs/indexes/seed-local-v1"))
    answer.add_argument("--model-dir", type=Path, default=Path("outputs/models/bge-small-en-v1.5"))
    answer.add_argument("--plan", choices=("health-guard-gold", "reassure-elite", "both"), required=True)
    answer.add_argument("--field", choices=(*ANSWER_FIELDS, "all"), default="all")
    for name in ("catalogue", "compare"):
        edition = commands.add_parser(name, help=f"Build the local edition-profile {name}.")
        edition.add_argument("--run", type=Path, default=Path("outputs/ingestion/seed-owner-confirmed"))
        edition.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
        if name == "compare":
            edition.add_argument("--model-dir", type=Path, default=Path("outputs/models/bge-small-en-v1.5"))
            edition.add_argument("--select", action="append", required=True, metavar="PRODUCT:VARIANT:RUPEES")
    inspection = commands.add_parser("inspect-pdf", help="Inspect PDF visibility and separate local OCR candidates; never approves evidence.")
    inspection.add_argument("--pdf", required=True, type=Path)
    inspection.add_argument("--output", required=True, type=Path)
    inspection.add_argument("--ocr", action="store_true")
    inspection.add_argument("--ocr-config", type=Path)
    inspection.add_argument("--pages", type=int, nargs="+", help="Inspection-only subset; cannot support full-document safety admission.")
    metadata = commands.add_parser("metadata", help="Extract local document metadata from a completed inspection run.")
    metadata.add_argument("--pdf", required=True, type=Path)
    metadata.add_argument("--inspection-run", required=True, type=Path)
    metadata.add_argument("--output", required=True, type=Path)
    citations = commands.add_parser("source-tagging", help="Report citations for explicit inspection text selections.")
    citations.add_argument("--request", required=True, type=Path)
    citations.add_argument("--verify", type=Path, metavar="REPORT",
                           help="Verify a retained report against its original request and artifacts.")
    citations.add_argument("--report-sha256", help="SHA-256 recorded when retaining the report.")
    citations.add_argument("--current-request", type=Path,
                           help="Read current source bindings and rematch a verified historical report.")
    for command in ('qualify-learning','embed-learning','eval-learning','compare-learning'):
        learning = commands.add_parser(command, help='Isolated local fictional embedding/evaluation artifacts.')
        learning.add_argument('--output',required=True,type=Path)
        if command in ('qualify-learning','embed-learning'):
            learning.add_argument('--recipe',required=True,type=Path)
        if command == 'embed-learning':
            learning.add_argument('--source',required=True,type=Path)
            learning.add_argument('--qualification',required=True,type=Path)
        if command == 'eval-learning':
            learning.add_argument('--embeddings',required=True,type=Path)
            learning.add_argument('--qualification',required=True,type=Path)
            learning.add_argument('--questions',required=True,type=Path)
        if command == 'compare-learning':
            learning.add_argument('--a',required=True,type=Path)
            learning.add_argument('--b',required=True,type=Path)
    query_embedding = commands.add_parser('embed-query', help='Encode one question against a retained local build; no search.')
    query_embedding.add_argument('--build', required=True, type=Path)
    query_embedding.add_argument('--build-sha256', required=True)
    query_embedding.add_argument('--question', required=True)
    query_embedding.add_argument('--output', type=Path)
    hybrid = commands.add_parser('db-query-hybrid', help='Search an audited fictional build by meaning and keywords.')
    hybrid.add_argument('--config', required=True, type=Path)
    hybrid.add_argument('--target', required=True, type=Path)
    hybrid.add_argument('--question', required=True)
    hybrid.add_argument('--source-sha256', action='append')
    hybrid.add_argument('--section')
    hybrid.add_argument('--output', type=Path)
    public = commands.add_parser('prepare-medicare', help='Build a separate audited target for the pinned public transcript.')
    public.add_argument('--config', required=True, type=Path)
    public.add_argument('--output', required=True, type=Path, help='New project folder for local embeddings.')
    attached = commands.add_parser('ask-attached', help='Ask GPT-6 Luna about approved pilot attachments.')
    web = commands.add_parser('serve-pilot', help='Open a local question page for the approved pilot attachments.')
    for command in (attached, web):
        command.add_argument('--config', required=True, type=Path)
        command.add_argument('--attachment', nargs=2, action='append', required=True, type=Path,
                             metavar=('FILE', 'TARGET'), help='Fictional text and audited target, or the pinned public transcript and its own target.')
    attached.add_argument('--question', required=True)
    attached.add_argument('--output', type=Path, help='Save the sealed answer to a new JSON file.')
    web.add_argument('--port', type=int, default=8765)
    from .vector_cli import add_commands
    add_commands(commands)
    args = parser.parse_args()
    if args.command == 'prepare-medicare':
        from .public_policy import prepare
        try:
            print(prepare(args.config, args.output))
        except (ValueError, OSError, RuntimeError) as exc:
            print(f'Public pilot preparation stopped: {exc}. Preserve partial files and use a fresh output.', file=sys.stderr)
            return 2
        return 0
    if args.command == 'embed-query':
        from .query_embedding import run
        return run(args)
    if args.command == 'db-query-hybrid':
        from .hybrid_retrieval import run
        return run(args)
    if args.command == 'ask-attached':
        from .attached_answer_cli import run
        return run(args)
    if args.command == 'serve-pilot':
        from .pilot_web import run
        return run(args)
    if args.command.startswith('db-'):
        from .vector_cli import run
        return run(args)

    if args.command in ('qualify-learning','embed-learning','eval-learning','compare-learning'):
        from .learning_embeddings import LearningError, qualify, embed
        try:
            if args.command == 'qualify-learning':
                qualify(args.recipe,args.output)
            elif args.command == 'embed-learning':
                embed(args.source,args.recipe,args.qualification,args.output)
            else:
                from .learning_eval import evaluate,compare
                if args.command == 'eval-learning':
                    evaluate(args.embeddings,args.qualification,args.questions,args.output)
                else:
                    compare(args.a,args.b,args.output)
        except (OSError,ValueError,TypeError,KeyError,ImportError,RuntimeError,OverflowError) as exc:
            _learning_error(f'Learning stopped: {type(exc).__name__}: {exc}. Correct the named input or '
                            'provision the pinned local dependencies; preserve failed output and retry with a new path.')
            return 2
        return 0
    if args.command == 'chunks':
        return _run_chunks(args)
    if args.command == "source-tagging":
        from .source_tagging import run_request
        if (bool(args.verify) != bool(args.report_sha256)) or (args.current_request and not args.verify):
            citations.error("--verify and --report-sha256 must be supplied together for historical operations")
        return run_request(args.request, sys.stdout, sys.stderr, historical=args.verify,
                           report_sha256=args.report_sha256, current=args.current_request)
    from .ingest import IngestionError, read_json

    try:
        if args.command == "inspect-pdf":
            from .page_inspection import inspect_run
            from .ocr import OCRConfig
            config = OCRConfig(**read_json(args.ocr_config)) if args.ocr_config else None
            result = inspect_run(args.pdf, args.output, ocr=args.ocr, config=config, pages=args.pages)
        elif args.command == "metadata":
            from .metadata import extract_metadata

            try:
                result = extract_metadata(args.pdf, args.inspection_run, args.output)
            except Exception as exc:
                print(f"Metadata stopped: {type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr)
                return 2
        elif args.command in {"scan", "confirmation-template"}:
            from .ingest import confirmation_template, scan
            result = scan(args.corpus)
            if args.command == "confirmation-template":
                result = confirmation_template(result)
        elif args.command == "index":
            from .indexing import build_indexes
            result = build_indexes(args.run, args.model_dir, args.output)
        elif args.command == "retrieve":
            from .retrieval import SeedRetriever
            search = SeedRetriever(args.run, args.indexes, args.model_dir)
            result = search.retrieve(args.plan, query=args.query, reference=args.ref,
                                     top=args.top, expand=args.expand)
        elif args.command == "answer":
            from .answers import answer_fields
            from .retrieval import SeedRetriever
            search = SeedRetriever(args.run, args.indexes, args.model_dir)
            result = answer_fields(search, args.run, args.plan, args.field)
        elif args.command == "catalogue":
            from .comparison import build_catalogue
            result = build_catalogue(args.run, args.profile)
        elif args.command == "compare":
            from .comparison import compare
            result = compare(args.run, args.profile, args.model_dir, args.select)
        else:
            from .ingest import build
            record = read_json(args.confirmation) if args.confirmation else None
            if args.confirmation and not isinstance(record, dict):
                raise IngestionError("Expected a JSON source confirmation object.")
            result = build(args.corpus, args.output, record)
    except (IngestionError, OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"{args.command.capitalize()} stopped: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.command == "inspect-pdf" and (result["status"] != "clean" or result["coverage"] != "all_pages"):
        return 1
    if args.command == "metadata" and result["execution_status"] == "partial":
        return 1
    if args.command == "ingest" and any(d["input_status"] != "matches_catalogue" or d["pages_needing_inspection"]
                                        for d in result["documents"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
