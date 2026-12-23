"""Select verified source spans for reviewed cases from the hybrid top three."""

from datetime import date
from pathlib import Path
from uuid import UUID

from . import hybrid_retrieval, learning_embeddings as le, vector_builds, vector_search, vector_store


_CATALOGUE = Path('config/learning-embeddings/evidence-cases.fictional.json')
_BUILD_HASHES = ('ready_sha256', 'corpus_sha256', 'space_sha256', 'audit_sha256')
_HIT_FIELDS = {
    'chunk_key', 'source_sha256', 'inventory_sha256', 'ordinal', 'section',
    'start', 'end', 'text', 'semantic_rank', 'keyword_rank', 'fused_score',
}


class EvidenceSelectionError(ValueError):
    """Evidence selection could not safely complete."""


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected nonblank text')
    value.encode('utf-8')
    return value


def _range(bounds, size):
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or any(type(offset) is not int for offset in bounds)
            or not 0 <= bounds[0] < bounds[1] <= size):
        raise ValueError('Invalid character range')
    return tuple(bounds)


def _validate_case(case, source_digest, size):
    le.keys(case, {'id', 'question', 'source_sha256', 'parts', 'block', 'verification'}, 'case')
    case_id = _text(case['id'])
    question = _text(case['question'])
    if question != question.strip() or case['source_sha256'] != source_digest:
        raise ValueError('Case question or source binding is invalid')
    block = case['block']
    if block is not None:
        le.keys(block, {'code', 'explanation'}, 'case block')
        if block['code'] != 'ambiguous_or_conflicting':
            raise ValueError('Unsupported case block')
        _text(block['explanation'])
    verification = case['verification']
    le.keys(verification, {'verifier', 'date', 'source_sha256', 'scope', 'outcome'}, 'verification')
    _text(verification['verifier'])
    day = _text(verification['date'])
    if (date.fromisoformat(day).isoformat() != day or verification['scope'] != case_id
            or verification['source_sha256'] != source_digest
            or verification['outcome'] != ('verified' if block is None else 'blocked')):
        raise ValueError('Verification is not bound to this case and source')
    parts = case['parts']
    if not isinstance(parts, list) or not parts:
        raise ValueError('Case has no required parts')
    part_ids = set()
    for part in parts:
        le.keys(part, {'id', 'description', 'kind', 'ranges'}, 'case part')
        part_id = _text(part['id'])
        _text(part['description'])
        if part_id in part_ids or part['kind'] not in ('answerable', 'not_specified'):
            raise ValueError('Duplicate part ID or invalid part kind')
        part_ids.add(part_id)
        ranges = part['ranges']
        if not isinstance(ranges, list) or not ranges:
            raise ValueError('Part has no required ranges')
        if len({_range(bounds, size) for bounds in ranges}) != len(ranges):
            raise ValueError('Duplicate range in part')


def _load_catalogue():
    raw = le.file_path(_CATALOGUE).read_bytes()
    catalogue = le.decode_json(raw)
    le.keys(catalogue, {'schema', 'source', 'expected_build', 'cases'}, 'catalogue')
    if catalogue['schema'] != 'evidence-cases-1':
        raise ValueError('Unsupported catalogue')
    source = catalogue['source']
    le.keys(source, {'path', 'label', 'sha256'}, 'catalogue source')
    path = Path(_text(source['path']))
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Expected a project-relative source path')
    _text(source['label'])
    le.hash_value(source['sha256'])
    source_bytes = le.file_path(path).read_bytes()
    if le.sha(source_bytes) != source['sha256']:
        raise ValueError('Source digest changed')
    source_text = source_bytes.decode('utf-8')
    build = catalogue['expected_build']
    le.keys(build, {'uuid', 'ready_sha256'}, 'expected build')
    build_id = _text(build['uuid'])
    if str(UUID(build_id)) != build_id:
        raise ValueError('Invalid build UUID')
    le.hash_value(build['ready_sha256'])
    cases = catalogue['cases']
    if not isinstance(cases, list) or not cases:
        raise ValueError('Catalogue has no cases')
    questions, case_ids = {}, set()
    for case in cases:
        _validate_case(case, source['sha256'], len(source_text))
        if case['question'] in questions or case['id'] in case_ids:
            raise ValueError('Duplicate catalogue question or case ID')
        case_ids.add(case['id'])
        questions[case['question']] = case
    return source, source_text, build, questions, le.sha(raw)


def _verified_hits(result, source, source_text, build, target, section):
    if (not isinstance(result, dict) or result.get('schema') != 'hybrid-query-1'
            or result.get('status') != 'ok' or result.get('purpose') != vector_builds.PURPOSE
            or result.get('content_sha256') != le.content_digest(result)):
        raise ValueError('Invalid hybrid result')
    for field in _BUILD_HASHES:
        le.hash_value(result[field])
    if (result['build_uuid'] != build['uuid'] or result['ready_sha256'] != build['ready_sha256']
            or result['audit_sha256'] != target['audit_sha256']
            or result['audit_path'] != target['audit']
            or result['settings']['semantic']['exact'] is not True
            or result['filters'] != {'sources': [source['sha256']], 'section': section}):
        raise ValueError('Hybrid result is outside the audited scope')
    hits = result['hits']
    if not isinstance(hits, list) or len(hits) > hybrid_retrieval.RESULT_LIMIT:
        raise ValueError('Invalid hybrid hit count')
    count = result['matched_count']
    if (type(count) is not int or not 0 <= count <= hybrid_retrieval.BUILD_LIMIT
            or type(result['server_matched_count']) is not int or result['server_matched_count'] != count
            or len(hits) != min(count, hybrid_retrieval.RESULT_LIMIT)):
        raise ValueError('Incomplete hybrid results')
    seen = set()
    for hit in hits:
        le.keys(hit, _HIT_FIELDS, 'hybrid hit')
        start, end = _range((hit['start'], hit['end']), len(source_text))
        key = hit['chunk_key']
        le.hash_value(key)
        le.hash_value(hit['inventory_sha256'])
        if (key in seen or hit['source_sha256'] != source['sha256']
                or (hit['section'] is not None and not isinstance(hit['section'], str))
                or (section is not None and hit['section'] != section)
                or hit['text'] != source_text[start:end]):
            raise ValueError('Invalid hybrid hit provenance')
        seen.add(key)
    return hits


def _citations(ranges, found, source):
    citations = []
    for number, (start, end) in enumerate(sorted(ranges), 1):
        hit = found[start, end]
        offset = start - hit['start']
        citations.append({
            'id': f'c{number}', 'source_label': source['label'], 'source_sha256': source['sha256'],
            'inventory_sha256': hit['inventory_sha256'], 'section': hit['section'],
            'chunk_key': hit['chunk_key'], 'start': start, 'end': end,
            'quote': hit['text'][offset:offset + end - start],
        })
    return citations


def _select_parts(case, hits, source, metadata):
    found = {}
    gaps, disclosure = [], set()
    for part in case['parts']:
        ranges = [tuple(bounds) for bounds in part['ranges']]
        for start, end in ranges:
            if (start, end) not in found:
                # Input order is fused rank. Each range must fit within one hit.
                hit = next((h for h in hits if h['start'] <= start and end <= h['end']), None)
                if hit is not None:
                    found[start, end] = hit
        if any(bounds not in found for bounds in ranges):
            reason = 'required_span_missing'
        elif part['kind'] == 'not_specified':
            reason = 'source_does_not_specify'
            disclosure.update(ranges)
        else:
            continue
        gaps.append({'part_id': part['id'], 'reason': reason, 'expected_ranges': part['ranges']})

    if gaps:
        outcome = dict(metadata, status='evidence_gap', generation_allowed=False, gaps=gaps)
        if disclosure:
            outcome['disclosure_citations'] = _citations(disclosure, found, source)
        return outcome

    citations = _citations(found, found, source)
    ids = {(c['start'], c['end']): c['id'] for c in citations}
    parts = [{
        'id': part['id'], 'description': part['description'],
        'citation_ids': [ids[bounds] for bounds in sorted(map(tuple, part['ranges']))],
    } for part in case['parts']]
    return le.seal(dict(metadata, schema='evidence-packet-1', status='sufficient',
                        generation_allowed=True, parts=parts, citations=citations))


def select_evidence(config_path: str | Path, target_path: str | Path, question: str,
                    *, section: str | None = None) -> dict:
    """Return one complete evidence packet or a non-generating outcome."""
    try:
        question = _text(question).strip()
    except ValueError:
        raise EvidenceSelectionError('Supply a nonblank, valid Unicode question.') from None
    try:
        source, source_text, build, questions, catalogue_hash = _load_catalogue()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise EvidenceSelectionError(f'Invalid evidence catalogue or source ({type(exc).__name__}). '
                                     'Check the reviewed catalogue and pinned fictional source.') from None
    case = questions.get(question)
    if case is None:
        return {'status': 'unsupported_question', 'generation_allowed': False}
    if case['block'] is not None:
        return {'status': 'evidence_gap', 'case_id': case['id'],
                'reason': 'ambiguous_or_conflicting', 'generation_allowed': False}

    try:
        if section is not None:
            _text(section)
        target_hash = vector_store.digest(target_path)
        target = vector_search.load_target(target_path)
        if target['exact'] is not True or target['ready_sha256'] != build['ready_sha256']:
            raise ValueError('Wrong or non-exact target')
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise EvidenceSelectionError(f'Invalid evidence search scope or target ({type(exc).__name__}). '
                                     'Select the nominated audited exact-mode build and check the section filter.') from None

    try:
        result = hybrid_retrieval.retrieve(config_path, target_path, case['question'],
                                           sources=[source['sha256']], section=section)
    except hybrid_retrieval.HybridError as exc:
        raise EvidenceSelectionError(f'Hybrid retrieval failed: {exc}') from None
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        raise EvidenceSelectionError(f'Hybrid retrieval failed ({type(exc).__name__}). '
                                     'Check the local service, target audit and section filter before retrying.') from None
    try:
        if vector_store.digest(target_path) != target_hash:
            raise ValueError('Target changed during evidence selection')
        hits = _verified_hits(result, source, source_text, build, target, section)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise EvidenceSelectionError(f'Could not verify retrieved evidence ({type(exc).__name__}). '
                                     'Retry with the intact audited target and verified source.') from None

    metadata = {
        'case_id': case['id'], 'question': case['question'], 'catalogue_sha256': catalogue_hash,
        'build_uuid': result['build_uuid'], 'filters': result['filters'],
        'hybrid_content_sha256': result['content_sha256'],
        **{field: result[field] for field in _BUILD_HASHES},
    }
    return _select_parts(case, hits, source, metadata)
