"""Offline query vectors bound to one retained fictional ingestion build."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

from . import learning_embeddings as le
from . import vector_builds as vb
from . import vector_store as store


class QueryEmbeddingError(ValueError):
    """Fixed, actionable diagnostics that never include encoder input text."""


def producer(recipe: dict) -> dict:
    backend = le.backend_module(recipe['backend'])
    files = {Path(__file__), Path(__file__).with_name('__main__.py'),
             Path(le.__file__), Path(vb.__file__), Path(store.__file__),
             Path(backend.__file__),
             Path(__file__).parent / 'learning_backends/onnx_token_encoder_1.py'}
    return {'python': sys.version, 'execution': le.backend_identity(recipe['backend']),
            'files': {str(p.relative_to(le.ROOT)): store.digest(p) for p in sorted(files)}}


def embed_query(build: Path | str, build_sha256: str, question: str) -> dict:
    """Return one sealed vector; no database, corpus read, output write or network."""
    begin = time.monotonic()
    if not isinstance(question, str) or not question.strip():
        raise QueryEmbeddingError('Supply a nonempty question.')
    try:
        question.encode('utf-8', errors='strict')
    except UnicodeError:
        raise QueryEmbeddingError('Supply valid Unicode question text; lone surrogates are invalid.') from None

    category = 'build'
    try:
        le.hash_value(build_sha256)
        if store.digest(build) != build_sha256:
            raise ValueError('ready binding')
        prep, ready, _ = vb.load_build(build)
        if ready is None or prep['purpose'] != vb.PURPOSE:
            raise ValueError('ready build required')
        prepared_path = ready['prepared_path']
        prepared_hash = ready['prepared_sha256']
        inputs = prep['inputs']
        if not isinstance(inputs, list) or not inputs or not isinstance(inputs[0], dict):
            raise ValueError('input inventory')
        qualification_path = inputs[0]['qualification']
        qualification_hash = inputs[0]['qualification_sha256']
        le.hash_value(qualification_hash)

        category = 'recipe/space'
        recipe = prep['recipe']
        le.validate_effective(recipe)
        if prep['context'] != le.context(recipe) or prep['dimension'] != recipe['profile']['dimension']:
            raise ValueError('recipe context/dimension')
        space = {'schema': 'vector-space-1', 'recipe': recipe, 'context': prep['context'],
                 'dimension': prep['dimension'], 'metric': 'Cosine',
                 'db_vector_transform': 'cosine-unit-f32-1'}
        if prep['space_sha256'] != le.sha(le.canonical(space)):
            raise ValueError('space binding')
        initial_producer = producer(recipe)

        category = 'qualification'
        if store.digest(qualification_path) != qualification_hash:
            raise ValueError('qualification binding')
        le.qualification(qualification_path, recipe)

        category = 'model/runtime'
        model = le.encoder(recipe)
        model.check_files()
        checks_seconds = time.monotonic() - begin
        encode_begin = time.monotonic()
        context_error = le.backend_module(recipe['backend']).ContextError
        try:
            vectors, counts = model.embed([question], kind='query')
        except context_error as exc:
            if exc.count == 0:
                message = 'Question produced no model tokens; supply a plain-text question.'
            elif type(exc.count) is int and type(exc.limit) is int and exc.count > exc.limit:
                message = (f'Question uses {exc.count} model tokens; limit is {exc.limit} '
                           'including formatting and special tokens. Shorten the question.')
            else:
                message = 'Question failed the model context check; supply a shorter plain-text question.'
            raise QueryEmbeddingError(message) from None
        except Exception as exc:
            raise QueryEmbeddingError(
                f'Query encoding failed ({type(exc).__name__}). Remove literal model control '
                'tokens or unusual characters and retry; if a plain question also fails, '
                'check the local runtime/model.') from None
        encode_seconds = time.monotonic() - encode_begin

        category = 'encoder output'
        if (not isinstance(counts, list) or len(counts) != 1 or type(counts[0]) is not int
                or not 1 <= counts[0] <= recipe['processing']['context_limit']):
            raise ValueError('token count')
        if vectors.shape != (1, prep['dimension']):
            raise ValueError('vector shape')
        vector = vb.normalized(vectors[0].tolist())
        if abs(math.sqrt(math.fsum(x*x for x in vector)) - 1) > 1e-5:
            raise ValueError('vector norm')

        category = 'dependencies changed during execution'
        model.check_files()
        if (store.digest(build) != build_sha256
                or store.digest(prepared_path) != prepared_hash
                or store.digest(qualification_path) != qualification_hash
                or le.context(recipe) != prep['context']
                or producer(recipe) != initial_producer):
            raise ValueError('changed inputs')
        return le.seal({
            'schema': 'query-embedding-1', 'status': 'ok', 'purpose': vb.PURPOSE,
            'build_uuid': prep['build_uuid'], 'ready_sha256': build_sha256,
            'prepared_sha256': prepared_hash, 'space_sha256': prep['space_sha256'],
            'recipe_sha256': prep['context']['recipe_sha256'],
            'qualification_sha256': qualification_hash,
            'model_id': recipe['profile']['model_id'],
            'model_revision': recipe['profile']['revision'], 'backend': recipe['backend'],
            'dimension': prep['dimension'], 'query_model_tokens': counts[0],
            'vector': vector, 'vector_transform': 'cosine-unit-f64-1',
            'producer': initial_producer,
            'timing': {'checks_seconds': checks_seconds, 'encode_seconds': encode_seconds,
                       'total_seconds': time.monotonic() - begin}})
    except QueryEmbeddingError:
        raise
    except Exception:
        if category == 'encoder output':
            message = 'Invalid encoder vector or token count; check the local model/runtime and retry.'
        else:
            message = (f'Invalid or changed {category}; use intact preserved build/model inputs '
                       'and the matching local environment, then retry. No inputs were repaired.')
        raise QueryEmbeddingError(message) from None


def _silence_failed_stream(stream) -> None:
    """Suppress a buffered shutdown retry that would replace exit 2 with 120."""
    import os

    try:
        fd = stream.fileno()
        if fd in (1, 2):
            sink = os.open(os.devnull, os.O_WRONLY)
            try:
                if sink != fd:
                    os.dup2(sink, fd)
            finally:
                if sink != fd:
                    os.close(sink)
    except (AttributeError, OSError, ValueError):
        pass


def run(args) -> int:
    """CLI boundary: encode, optionally save exactly one file, then write/flush."""
    try:
        if sys.stdout is None:
            raise QueryEmbeddingError('Stdout is closed; reopen or redirect it and retry.')
        result = embed_query(args.build, args.build_sha256, args.question)
        if args.output is not None:
            try:
                le.save_new(args.output, result)
            except Exception:
                raise QueryEmbeddingError(
                    'Output could not be saved. Use a new file in an existing project directory; '
                    'preserve any existing or partial output and retry with a fresh path.') from None
            payload = le.canonical({'status': 'ok', 'artifact': str(args.output)})
        else:
            payload = le.canonical(result)
        try:
            sys.stdout.write(payload.decode('ascii') + '\n')
            sys.stdout.flush()
        except (OSError, ValueError, AttributeError):
            _silence_failed_stream(sys.stdout)
            raise QueryEmbeddingError(
                'Stdout failed; partial stdout is invalid. Reopen or redirect it and retry. '
                'Preserve any explicitly saved artifact; use a fresh output path for a retry.') from None
        return 0
    except QueryEmbeddingError as exc:
        try:
            sys.stderr.write('Query embedding stopped: ' + str(exc) + '\n')
            sys.stderr.flush()
        except (OSError, ValueError, AttributeError):
            _silence_failed_stream(sys.stderr)
        return 2
