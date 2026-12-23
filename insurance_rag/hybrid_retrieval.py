"""Bounded hybrid retrieval over verified fictional build passages."""

from contextlib import closing
import re
import sqlite3
import sys

from . import learning_embeddings as le, vector_builds, vector_search, vector_store
from .query_embedding import _silence_failed_stream

BUILD_LIMIT = 100
BRANCH_LIMIT = 5
RESULT_LIMIT = 3
RRF_CONSTANT = 60
TERM_LIMIT = 48
STOPWORDS = frozenset(
    'a an and are as at be by can do does for from how i in is it me of on or our '
    'that the this to was what when where which who will with would you'.split()
)


class HybridError(ValueError):
    """A diagnostic that is safe to show at the CLI boundary."""


def keyword_rows(question, passages):
    terms = list(dict.fromkeys(
        term for term in re.findall(r'[^\W_]+', question.casefold()) if term not in STOPWORDS
    ))[:TERM_LIMIT]
    if not terms or not passages:
        return []
    expression = ' OR '.join(f'"{term}"' for term in terms)
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(section, body, tokenize='unicode61')")
        keys = [hit['chunk_key'] for hit in passages]
        positions = {key: index for index, key in enumerate(sorted(keys), 1)}
        db.executemany('INSERT INTO passages(rowid, section, body) VALUES (?, ?, ?)',
                       [(positions[hit['chunk_key']], hit['section'] or '', hit['text'])
                        for hit in passages])
        # Row IDs follow ascending chunk key so ties use the same stable order.
        ordered_keys = {position: key for key, position in positions.items()}
        rows = db.execute(
            'SELECT rowid, bm25(passages, 1, 1) AS score FROM passages '
            'WHERE passages MATCH ? ORDER BY score, rowid LIMIT ?',
            (expression, BRANCH_LIMIT),
        )
        return [(ordered_keys[rowid], score) for rowid, score in rows]


def fuse(passages, semantic, keyword):
    """Merge kept branch rankings and report omitted branch winners."""
    ranks = [{item['chunk_key']: item['rank'] for item in branch}
             for branch in (semantic, keyword)]
    hits = []
    for key in ranks[0].keys() | ranks[1].keys():
        semantic_rank, keyword_rank = (branch.get(key) for branch in ranks)
        score = sum(1 / (RRF_CONSTANT + rank) for rank in (semantic_rank, keyword_rank)
                    if rank is not None)
        hits.append(dict(passages[key], semantic_rank=semantic_rank, keyword_rank=keyword_rank,
                         fused_score=score))
    hits.sort(key=lambda hit: (-hit['fused_score'], hit['semantic_rank'] or BRANCH_LIMIT + 1,
                               hit['keyword_rank'] or BRANCH_LIMIT + 1, hit['chunk_key']))
    hits = hits[:RESULT_LIMIT]
    kept = {hit['chunk_key'] for hit in hits}
    displaced = {name: branch[0]['chunk_key']
                 for name, branch in (('semantic', semantic), ('keyword', keyword))
                 if branch and branch[0]['chunk_key'] not in kept}
    return hits, displaced


def retrieve(config_path, target_path, question, *, sources=None, section=None):
    if not isinstance(question, str) or not question.strip():
        raise HybridError('Supply a nonempty question.')
    try:
        question.encode('utf-8')
    except UnicodeError:
        raise HybridError('Supply valid Unicode question text.') from None

    try:
        target_hash = vector_store.digest(target_path)
        target = vector_search.load_target(target_path)
        prepared, ready, _ = vector_builds.load_build(target['ready'])
        if ready is None or not target['exact'] or prepared['count'] > BUILD_LIMIT:
            raise HybridError('Select an audited exact-mode ready build with at most 100 points.')
        if (vector_store.digest(target_path) != target_hash
                or vector_store.digest(target['ready']) != target['ready_sha256']):
            raise HybridError('The selected target changed. Retry with the original audited target.')
        cfg = vector_store.config(config_path)
    except HybridError:
        raise
    except Exception as exc:
        raise HybridError(f'Invalid DB configuration or audited target ({type(exc).__name__}). '
                          'Check the local config and ready/audit bindings.') from None

    try:
        dense = vector_search.query(cfg, target_path, question, sources=sources,
                                    section=section, top_k=BUILD_LIMIT)
    except vector_store.QueryContentError:
        raise HybridError('The question exceeds the selected encoder context. Shorten it and retry.') from None
    except Exception as exc:
        raise HybridError(f'Semantic search failed ({type(exc).__name__}). Check filter values, '
                          'the local Qdrant service, and the selected build/audit and encoder.') from None

    try:
        passages = dense['hits']
        by_key = {hit['chunk_key']: {k: v for k, v in hit.items() if k != 'score'} for hit in passages}
        if (vector_store.digest(target_path) != target_hash
                or dense['ready_sha256'] != target['ready_sha256']
                or dense['audit_sha256'] != target['audit_sha256']
                or dense['build_uuid'] != prepared['build_uuid']
                or not dense['settings']['exact'] or dense['tie_scope'] != 'all-candidates'
                or not 0 <= len(by_key) == len(passages) == dense['matched_count']
                    == dense['server_matched_count'] <= prepared['count']):
            raise ValueError('Incomplete or changed candidate scope')
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise HybridError(f'Could not verify the full candidate set ({type(exc).__name__}). '
                          'Retry with an intact audited target.') from None

    try:
        keyword = [{'chunk_key': key, 'rank': rank, 'bm25_score': score}
                   for rank, (key, score) in enumerate(keyword_rows(question, passages), 1)]
    except sqlite3.Error as exc:
        raise HybridError(f'Keyword search failed ({type(exc).__name__}). '
                          'Check that the local SQLite runtime provides FTS5 and retry.') from None
    semantic = [{'chunk_key': hit['chunk_key'], 'rank': rank, 'cosine_score': hit['score']}
                for rank, hit in enumerate(passages[:BRANCH_LIMIT], 1)]
    hits, displaced = fuse(by_key, semantic, keyword)
    bindings = {k: dense[k] for k in (
        'build_uuid', 'ready_sha256', 'space_sha256', 'corpus_sha256', 'audit_sha256',
        'audit_path', 'filters', 'matched_count', 'server_matched_count',
        'integrity_mode', 'query_model_tokens', 'purpose',
    )}
    return le.seal({
        'schema': 'hybrid-query-1', 'status': 'ok', **bindings,
        'settings': {
            'semantic': dense['settings'],
            'keyword': {'sqlite_version': sqlite3.sqlite_version, 'tokenizer': 'unicode61',
                        'categories': 'L* N* Co', 'remove_diacritics': 1, 'stemming': False,
                        'column_weights': {'section': 1, 'body': 1},
                        'query_rules': 'casefold-alphanumeric-or-v1', 'term_limit': TERM_LIMIT,
                        'stopwords_sha256': le.sha(le.canonical(sorted(STOPWORDS))),
                        'k1': 1.2, 'b': 0.75, 'nonpositive_idf': 1e-6},
            'fusion': {'constant': RRF_CONSTANT, 'semantic_weight': 1, 'keyword_weight': 1,
                       'branch_limit': BRANCH_LIMIT, 'result_limit': RESULT_LIMIT,
                       'tie_break': ['semantic_rank', 'keyword_rank', 'chunk_key']},
        },
        'branches': {'semantic': semantic, 'keyword': keyword},
        'displaced_branch_winners': displaced, 'hits': hits,
    })


def run(args):
    try:
        if sys.stdout is None:
            raise HybridError('Stdout is closed. Reopen or redirect it and retry.')
        result = retrieve(args.config, args.target, args.question,
                          sources=args.source_sha256, section=args.section)
        if args.output is not None:
            try:
                le.save_new(args.output, result)
            except (OSError, ValueError, TypeError):
                raise HybridError('Could not save output. Preserve any existing or partial file '
                                  'and retry with a new path in an existing project directory.') from None
            result = {'status': 'ok', 'artifact': str(args.output)}
        try:
            sys.stdout.write(le.canonical(result).decode('ascii') + '\n')
            sys.stdout.flush()
        except (OSError, ValueError):
            _silence_failed_stream(sys.stdout)
            raise HybridError('Stdout failed and partial stdout is invalid. Reopen or redirect it. '
                              'Preserve any saved result and use a new path if retrying.') from None
        return 0
    except HybridError as exc:
        try:
            sys.stderr.write(f'Hybrid retrieval stopped: {exc}\n')
            sys.stderr.flush()
        except (OSError, ValueError, AttributeError):
            _silence_failed_stream(sys.stderr)
        return 2
