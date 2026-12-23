"""Literal cited answers from the in-process fictional evidence selector."""

from pathlib import Path
from uuid import UUID

from . import evidence_selection, learning_embeddings as le

_RECORD_LIMIT = 8192
_HASH_FIELDS = {
    'catalogue_sha256', 'hybrid_content_sha256', 'ready_sha256', 'corpus_sha256',
    'space_sha256', 'audit_sha256',
}
_BINDINGS = _HASH_FIELDS | {'build_uuid', 'filters'}
_CONTEXT = _BINDINGS | {'case_id', 'question'}
_OUTCOME = {'status', 'generation_allowed'}
_CITATION = {
    'id', 'source_label', 'source_sha256', 'inventory_sha256', 'section',
    'chunk_key', 'start', 'end', 'quote',
}
_GAP_MESSAGES = {
    'required_span_missing': 'The search did not return all the policy text needed.',
    'source_does_not_specify': 'See the policy disclosure below.',
    'ambiguous_or_conflicting': 'This question is marked unresolved in the reviewed sample.',
    'budget_exceeded': 'The complete evidence is too large to show.',
}


class CitedAnswerError(ValueError):
    """Answer production stopped before releasing a record or display."""


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected nonblank text')
    value.encode('utf-8')
    return value


def _nonempty_list(value):
    if not isinstance(value, list) or not value:
        raise ValueError('Expected nonempty list')
    return value


def _range(start, end):
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError('Invalid half-open character range')
    return start, end


def _validate_context(outcome, question, section):
    _text(outcome['case_id'])
    if _text(outcome['question']) != _text(question).strip():
        raise ValueError('Question changed')
    build_uuid = _text(outcome['build_uuid'])
    if str(UUID(build_uuid)) != build_uuid:
        raise ValueError('Invalid build UUID')
    for field in _HASH_FIELDS:
        le.hash_value(outcome[field])
    filters = outcome['filters']
    le.keys(filters, {'sources', 'section'}, 'scope')
    sources = _nonempty_list(filters['sources'])
    if len(sources) != 1:
        raise ValueError('Expected one source')
    le.hash_value(sources[0])
    if filters['section'] is not None:
        _text(filters['section'])
    if filters['section'] != section:
        raise ValueError('Section changed')
    return sources[0]


def _validate_citations(citations, source, section):
    ids, ranges = set(), set()
    for citation in _nonempty_list(citations):
        le.keys(citation, _CITATION, 'citation')
        identifier = _text(citation['id'])
        _text(citation['source_label'])
        for field in ('source_sha256', 'inventory_sha256', 'chunk_key'):
            le.hash_value(citation[field])
        if citation['section'] is not None:
            _text(citation['section'])
        start, end = _range(citation['start'], citation['end'])
        if (identifier in ids or (start, end) in ranges
                or citation['source_sha256'] != source
                or (section is not None and citation['section'] != section)
                or len(_text(citation['quote'])) != end - start):
            raise ValueError('Invalid or out-of-scope citation')
        ids.add(identifier)
        ranges.add((start, end))
    return ids, ranges


def _validate_parts(parts, citation_ids):
    part_ids, used = set(), set()
    for part in _nonempty_list(parts):
        le.keys(part, {'id', 'description', 'citation_ids'}, 'answer part')
        identifier = _text(part['id'])
        _text(part['description'])
        links = _nonempty_list(part['citation_ids'])
        distinct = {_text(link) for link in links}
        if identifier in part_ids or len(distinct) != len(links) or not distinct <= citation_ids:
            raise ValueError('Invalid part or citation reference')
        part_ids.add(identifier)
        used.update(distinct)
    if used != citation_ids:
        raise ValueError('Unreferenced citation')


def _disclosure_ranges(gaps):
    part_ids, disclosure = set(), set()
    for gap in _nonempty_list(gaps):
        le.keys(gap, {'part_id', 'reason', 'expected_ranges'}, 'evidence gap')
        part_id = _text(gap['part_id'])
        reason = gap['reason']
        if part_id in part_ids or reason not in ('required_span_missing', 'source_does_not_specify'):
            raise ValueError('Invalid gap reason or part')
        part_ids.add(part_id)
        ranges = set()
        for bounds in _nonempty_list(gap['expected_ranges']):
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError('Invalid expected range')
            pair = _range(*bounds)
            if pair in ranges:
                raise ValueError('Duplicate expected range')
            ranges.add(pair)
        if reason == 'source_does_not_specify':
            disclosure.update(ranges)
    return disclosure


def _bindings(outcome):
    return {field: outcome[field] for field in _BINDINGS}


def _answer_fields(outcome, question, section):
    if not isinstance(outcome, dict):
        raise ValueError('Expected selector outcome')
    status = outcome['status']
    if status not in ('sufficient', 'unsupported_question', 'evidence_gap'):
        raise ValueError('Unknown selector status')
    if outcome['generation_allowed'] is not (status == 'sufficient'):
        raise ValueError('Inconsistent generation permission')
    if status == 'unsupported_question':
        le.keys(outcome, _OUTCOME, 'unsupported question')
        return {'status': status}
    if status == 'evidence_gap' and 'reason' in outcome:
        le.keys(outcome, _OUTCOME | {'case_id', 'reason'}, 'blocked case')
        if outcome['reason'] != 'ambiguous_or_conflicting':
            raise ValueError('Unknown blocked-case reason')
        return {'status': status, 'case_id': _text(outcome['case_id']), 'reason': outcome['reason']}

    source = _validate_context(outcome, question, section)
    fields = {'status': 'answered' if status == 'sufficient' else 'evidence_gap',
              'case_id': outcome['case_id'], 'bindings': _bindings(outcome)}
    if status == 'sufficient':
        le.keys(outcome, _OUTCOME | _CONTEXT | {'schema', 'parts', 'citations', 'content_sha256'},
                'evidence packet')
        if (outcome['schema'] != 'evidence-packet-1'
                or outcome['content_sha256'] != le.content_digest(outcome)):
            raise ValueError('Invalid evidence packet seal')
        ids, _ = _validate_citations(outcome['citations'], source, section)
        _validate_parts(outcome['parts'], ids)
        return dict(fields, question=outcome['question'], packet_sha256=outcome['content_sha256'],
                    answer_parts=outcome['parts'], citations=outcome['citations'])

    expected = _disclosure_ranges(outcome['gaps'])
    shape = _OUTCOME | _CONTEXT | {'gaps'}
    fields['gaps'] = outcome['gaps']
    if expected:
        shape.add('disclosure_citations')
    le.keys(outcome, shape, 'post-retrieval gap')
    if expected:
        disclosures = outcome['disclosure_citations']
        _, actual = _validate_citations(disclosures, source, section)
        if actual != expected:
            raise ValueError('Disclosure ranges do not match the gap')
        fields['disclosure_citations'] = disclosures
    return fields


def _seal_with_budget(fields):
    record = le.seal(dict(fields, schema='fictional-answer-1'))
    if 'citations' not in record and 'disclosure_citations' not in record:
        return record
    size = len(le.canonical(record))
    if size <= _RECORD_LIMIT:
        return record
    budget = {'reason': 'budget_exceeded', 'measured_bytes': size, 'limit_bytes': _RECORD_LIMIT}
    if record['status'] == 'answered':
        return le.seal(dict(schema=record['schema'], status='evidence_gap',
                            case_id=record['case_id'], packet_sha256=record['packet_sha256'], **budget))
    return le.seal(dict({key: value for key, value in record.items() if key != 'disclosure_citations'},
                        budget=budget))


def _quote_block(citation):
    return f"{citation['quote']}\n[{citation['id']}]"


def _gap_blocks(record):
    if 'reason' in record:
        return [_GAP_MESSAGES[record['reason']]]
    part_ids = {}
    for gap in record['gaps']:
        part_ids.setdefault(gap['reason'], []).append(gap['part_id'])
    blocks = []
    for reason, ids in part_ids.items():
        message = _GAP_MESSAGES[reason]
        if reason == 'source_does_not_specify' and 'budget' in record:
            message = 'A policy disclosure was retrieved.'
        if reason == 'required_span_missing':
            message += '\nMissing parts: ' + ', '.join(ids)
        blocks.append(message)
    if 'budget' in record:
        blocks.append('The policy disclosure is too large to show.')
    return blocks


def _render_text(record):
    if record['status'] == 'unsupported_question':
        return 'This question is outside the reviewed sample set.'
    if record['status'] == 'answered':
        citations = record['citations']
        by_id = {citation['id']: citation for citation in citations}
        blocks = []
        for part in record['answer_parts']:
            quotes = [_quote_block(by_id[identifier]) for identifier in part['citation_ids']]
            blocks.append(part['description'] + '\n\n' + '\n\n'.join(quotes))
    else:
        citations = record.get('disclosure_citations', [])
        blocks = _gap_blocks(record)
        if citations:
            blocks.append('Policy disclosure\n\n' + '\n\n'.join(map(_quote_block, citations)))
    if citations:
        sources = []
        for citation in citations:
            section = citation['section'] if citation['section'] is not None else 'No section label'
            sources.append(f"[{citation['id']}] {citation['source_label']}, {section}, "
                           f"[{citation['start']},{citation['end']})")
        blocks.append('Sources\n' + '\n'.join(sources))
    return '\n\n'.join(blocks)


def answer_question(config_path: str | Path, target_path: str | Path, question: str,
                    *, section: str | None = None) -> tuple[dict, str]:
    """Return the sealed record and its plain-text view for one reviewed question."""
    try:
        outcome = evidence_selection.select_evidence(config_path, target_path, question, section=section)
    except evidence_selection.EvidenceSelectionError as exc:
        raise CitedAnswerError(f'Evidence selection stopped: {exc}') from None
    except Exception:
        raise CitedAnswerError('Evidence selection failed unexpectedly. Check the local evidence pipeline.') from None

    try:
        record = _seal_with_budget(_answer_fields(outcome, question, section))
        return record, _render_text(record)
    except (ValueError, TypeError, KeyError):
        raise CitedAnswerError('The evidence outcome could not be verified. '
                               'Retry with an intact local evidence pipeline.') from None
