"""Answer questions over explicitly attached, audited fictional text sources."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

from . import answer_parts, evidence_selection, hybrid_retrieval, learning_embeddings as le
from . import public_policy, vector_builds, vector_search, vector_store


class Attachment(TypedDict):
    document_id: str
    display_name: str
    file_path: str | Path
    source_sha256: str
    target_path: str | Path


class InvalidModelOutput(ValueError):
    """The model returned a response outside the supported answer format."""


class ModelOutputLimit(RuntimeError):
    """The provider stopped before the structured response could complete."""


class AnswerAdapter(Protocol):
    """Supplied by the caller. This module does not choose or provision a model."""

    def metadata(self, stage: str) -> dict:
        """Return the adapter, model and sampling identities for a call."""

    def render(self, stage: str, payload: bytes) -> str:
        """Prepare the complete input locally, including any instructions."""

    def fits(self, stage: str, prompt: str) -> bool:
        """Check capacity locally, accounting for the full input and overhead."""

    def invoke(self, stage: str, prompt: str) -> dict:
        """Use the exact authorized input. Raise InvalidModelOutput for rejected formats."""


_MESSAGES = {
    'attachments_required': 'Attach at least one document.',
    'clarification_needed': 'Restate the question with the detail you want checked.',
    'attachment_unavailable': 'The answer could not be checked against the listed attachments.',
    'evidence_incomplete': 'There is insufficient verified evidence to answer.',
    'input_limit_exceeded': 'The attachments and question exceed the input limit.',
    'answer_blocked': 'This answer could not be verified for delivery.',
    'processing_error': 'The request could not be completed.',
}
_DETAIL_MESSAGES = {
    'request_invalid': 'Check the question and attachment fields, including unique document IDs.',
    'adapter_missing': 'Supply an approved answer adapter.',
    'transcript_invalid': 'Restore the pinned PDF, packet and transcript and use the public document alone.',
    'target_invalid': 'Select an intact audited exact-mode target for each listed attachment.',
    'config_invalid': 'Check the local vector database configuration.',
    'question_too_long': 'Shorten the question and retry.',
    'audit_stale': 'Select a current audit receipt for the target before retrying.',
    'search_failed': 'Check the local search service and the named audited targets before retrying.',
    'evidence_invalid': 'Check that the target and its source inventories are intact.',
    'catalogue_invalid': 'Restore the reviewed catalogue and its source before retrying.',
    'catalogue_changed': 'Use the current reviewed catalogue and resubmit the request.',
    'owner_block': 'The owner must resolve the reviewed block before the listed attachments can be used.',
    'disclosure_only': 'The cited passage records a disclosure and cannot support an answer.',
    'model_failed': 'Check the approved adapter before retrying.',
    'model_output_limit': 'The answer reached the model’s output limit. Try asking one thing at a time.',
    'model_output_invalid': 'This answer format is not supported. Try asking one thing at a time.',
    'target_changed': 'Select the current audited target and retry.',
}
_ANSWER_NOTICE = 'AI generated this answer. Local checks do not verify the accuracy of its claims.'
_PASSAGE_FIELDS = ('chunk_key', 'source_sha256', 'inventory_sha256', 'ordinal',
                   'start', 'end', 'section', 'text')


class _Stop(Exception):
    def __init__(self, code, documents=(), *, step=None, detail=None):
        self.code = code
        self.documents = list(documents)
        self.step = step
        self.detail = detail


@dataclass
class _Target:
    path: Path
    digest: str
    manifest: dict
    prepared: dict
    sources: dict
    documents: list

    def bindings(self):
        return {key: self.manifest[key] for key in ('ready_sha256', 'audit_sha256')} | {
            'build_uuid': self.prepared['build_uuid'],
            'corpus_sha256': self.prepared['corpus_sha256'],
            'space_sha256': self.prepared['space_sha256'],
            'audit_path': self.manifest['audit'],
        }


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected nonempty text')
    value.encode('utf-8')
    return value


def _ref(document):
    return {key: document[key] for key in ('document_id', 'display_name', 'source_sha256')}


def _bind(attachments):
    if not isinstance(attachments, (tuple, list)):
        raise ValueError('Expected ordered attachment list')
    if not attachments:
        raise _Stop('attachments_required')
    documents = []
    ids = set()
    for item in attachments:
        le.keys(item, set(Attachment.__required_keys__), 'attachment')
        document = dict(item)
        for field in ('document_id', 'display_name'):
            value = _text(document[field])
            if not value.isprintable():
                raise ValueError('Expected a printable document identity')
        if document['document_id'] in ids:
            raise ValueError('Duplicate document identity')
        ids.add(document['document_id'])
        le.hash_value(document['source_sha256'])
        for field in ('file_path', 'target_path'):
            if not isinstance(document[field], (str, Path)):
                raise ValueError('Invalid attachment or target path')
        documents.append(document)

    unavailable = []
    texts = {}
    for document in documents:
        try:
            raw = vector_store.path(document['file_path']).read_bytes()
            digest = document['source_sha256']
            if le.sha(raw) != digest:
                raise ValueError('Attachment digest mismatch')
            texts[digest] = raw.decode('utf-8')
        except (OSError, ValueError):
            unavailable.append(_ref(document))
    if unavailable:
        raise _Stop('attachment_unavailable', unavailable)
    return documents, texts


def _targets(documents):
    groups = {}
    invalid = set()
    for document in documents:
        try:
            path = vector_store.path(document['target_path'])
        except (OSError, ValueError):
            invalid.add(document['document_id'])
        else:
            groups.setdefault(path, []).append(document)
    targets, unavailable = [], set()
    for path, group in groups.items():
        try:
            digest = vector_store.digest(path)
            manifest = vector_search.load_target(path)
            prepared, ready, _ = vector_builds.load_build(manifest['ready'])
            if ready is None or manifest['exact'] is not True or prepared['count'] > hybrid_retrieval.BUILD_LIMIT:
                raise ValueError('Expected small audited exact ready build')
            sources = {source['source_sha256']: source for source in prepared['sources']}
            target = _Target(path, digest, manifest, prepared, sources, group)
            targets.append(target)
            for document in group:
                if document['source_sha256'] not in sources:
                    unavailable.add(document['document_id'])
            vector_builds.sources_check(prepared)
        except (OSError, ValueError, TypeError, KeyError):
            invalid.update(document['document_id'] for document in group)
    if invalid:
        affected = invalid | unavailable
        raise _Stop('processing_error', (_ref(doc) for doc in documents if doc['document_id'] in affected),
                    detail='target_invalid')
    if unavailable:
        raise _Stop('attachment_unavailable',
                    (_ref(doc) for doc in documents if doc['document_id'] in unavailable))
    return targets


def _receipt(result, target, digests, *, hybrid):
    schema = 'hybrid-query-1' if hybrid else 'vector-query-1'
    if (result['schema'] != schema or result['status'] != 'ok'
            or result['purpose'] != target.prepared['purpose']
            or result['content_sha256'] != le.content_digest(result)
            or any(result[key] != value for key, value in target.bindings().items())
            or result['filters'] != {'sources': digests, 'section': None}):
        raise ValueError('Query receipt does not match the attachment scope')
    count = result['matched_count']
    settings = result['settings']['semantic'] if hybrid else result['settings']
    if (settings['exact'] is not True or type(count) is not int
            or not 0 <= count <= hybrid_retrieval.BUILD_LIMIT
            or type(result['server_matched_count']) is not int
            or result['server_matched_count'] != count):
        raise ValueError('Query counts or mode are invalid')
    return count


def _target_passages(target, texts, digests, hybrid, exact):
    count = _receipt(exact, target, digests, hybrid=False)
    if (_receipt(hybrid, target, digests, hybrid=True) != count
            or exact['tie_scope'] != 'all-candidates' or len(exact['hits']) != count
            or len(hybrid['hits']) != min(count, hybrid_retrieval.RESULT_LIMIT)):
        raise ValueError('Incomplete query result')
    by_source, by_key = defaultdict(list), {}
    for hit in exact['hits']:
        source = hit['source_sha256']
        if source not in digests or hit['chunk_key'] in by_key:
            raise ValueError('Unexpected or duplicate passage')
        start, end = hit['start'], hit['end']
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(texts[source])
                or hit['text'] != texts[source][start:end]
                or hit['inventory_sha256'] != target.sources[source]['inventory_sha256']):
            raise ValueError('Invalid passage provenance')
        passage = {key: hit[key] for key in _PASSAGE_FIELDS}
        by_source[source].append(passage)
        by_key[hit['chunk_key']] = passage
    ranked = []
    for hit in hybrid['hits']:
        key = hit['chunk_key']
        if key in ranked or by_key[key] != {field: hit[field] for field in _PASSAGE_FIELDS}:
            raise ValueError('Ranked passage is inconsistent with the complete evidence')
        ranked.append(key)
    incomplete = set()
    for digest in digests:
        source = target.sources[digest]
        spans = sorted(by_source[digest], key=lambda hit: hit['start'])
        starts = [hit['start'] for hit in spans]
        ends = [hit['end'] for hit in spans]
        if (not spans or starts != [0, *ends[:-1]]
                or ends[-1] != source['decoded_chars'] or ends[-1] != len(texts[digest])
                or len(spans) != source['count']):
            incomplete.add(digest)
        by_source[digest] = spans
    receipts = target.bindings() | {
        'target_sha256': target.digest,
        'attachment_ids': [doc['document_id'] for doc in target.documents],
        'source_sha256s': digests,
        'hybrid_content_sha256': hybrid['content_sha256'],
        'enumeration_content_sha256': exact['content_sha256'],
        'ranked_chunk_keys': ranked,
    }
    return by_source, incomplete, receipts


def _collect(config_path, cfg, question, targets, documents, texts, receipts):
    available, unavailable = {}, set()
    for target in targets:
        digests = list(dict.fromkeys(doc['source_sha256'] for doc in target.documents))
        try:
            hybrid = hybrid_retrieval.retrieve(config_path, target.path, question, sources=digests)
            exact = vector_search.query(cfg, target.path, question, sources=digests,
                                        top_k=hybrid_retrieval.BUILD_LIMIT)
        except Exception as exc:
            cause = exc.__context__ if isinstance(exc, hybrid_retrieval.HybridError) else exc
            if isinstance(cause, vector_store.QueryContentError):
                raise _Stop('processing_error', step='search', detail='question_too_long') from None
            raise _Stop('processing_error', map(_ref, target.documents), step='search',
                        detail=_audit_detail(cause, 'search_failed')) from None
        try:
            passages, incomplete, receipt = _target_passages(target, texts, digests, hybrid, exact)
        except (KeyError, TypeError, ValueError):
            raise _Stop('processing_error', map(_ref, target.documents), step='evidence',
                        detail='evidence_invalid') from None
        receipts.append(receipt)
        unavailable.update(doc['document_id'] for doc in target.documents
                           if doc['source_sha256'] in incomplete)
        for digest, spans in passages.items():
            available.setdefault(digest, spans)
    if unavailable:
        raise _Stop('attachment_unavailable',
                    (_ref(doc) for doc in documents if doc['document_id'] in unavailable), step='evidence')
    if set(available) != set(texts):
        raise ValueError('Evidence and attachments disagree')

    identities = defaultdict(list)
    for document in documents:
        identities[document['source_sha256']].append(_ref(document))
    ranked_keys = {key for receipt in receipts for key in receipt['ranked_chunk_keys']}
    citations = {}
    for digest in identities:
        for span in available[digest]:
            citation_id = f'c{len(citations) + 1}'
            citations[citation_id] = dict(span, id=citation_id, attachments=identities[digest],
                                          ranked_hit=span['chunk_key'] in ranked_keys)
    return citations


def _audit_detail(error, fallback):
    if isinstance(error, vector_store.VectorError) and str(error).startswith((
            'Audit receipt stale/mismatched', 'Build files changed since audit',
            'Target receipt hash mismatch')):
        return 'audit_stale'
    return fallback


def _invoke(adapter, stage, payload, calls):
    metadata = adapter.metadata(stage)
    le.keys(metadata, {'adapter', 'model', 'sampling'}, 'adapter metadata')
    _text(metadata['adapter'])
    _text(metadata['model'])
    if not isinstance(metadata['sampling'], dict):
        raise ValueError('Invalid sampling settings')
    metadata = le.decode_json(le.canonical(metadata))
    prompt = _text(adapter.render(stage, le.canonical(payload)))
    fits = adapter.fits(stage, prompt)
    if fits is False:
        raise _Stop('input_limit_exceeded')
    if fits is not True:
        raise ValueError('Invalid capacity verdict')
    calls.append(dict(metadata, stage=stage, prompt_sha256=le.sha(prompt.encode('utf-8'))))
    try:
        response = adapter.invoke(stage, prompt)
    except InvalidModelOutput:
        raise _Stop('processing_error', detail='model_output_invalid') from None
    except ModelOutputLimit:
        raise _Stop('processing_error', detail='model_output_limit') from None
    try:
        return le.decode_json(le.canonical(response))
    except (TypeError, ValueError):
        raise _Stop('processing_error', detail='model_output_invalid') from None


def _load_owner_ranges(documents):
    source, _, _, cases, catalogue_digest = evidence_selection._load_catalogue()
    digest = source['sha256']
    affected = [_ref(doc) for doc in documents if doc['source_sha256'] == digest]
    if not affected:
        return None, digest, []
    # Legacy blocks have no verified affected span. Apply them to the source
    # before any of the request's attachments are sent to an adapter.
    if any(case['block'] is not None for case in cases.values()):
        raise _Stop('answer_blocked', affected, detail='owner_block')
    ranges = [bounds for case in cases.values() for part in case['parts']
              if part['kind'] == 'not_specified' for bounds in part['ranges']]
    return catalogue_digest, digest, ranges


def _check_disclosure_ranges(parts, disclosure_only):
    for part in parts:
        for entry in part['entries']:
            if entry['role'] == 'disclosure':
                continue
            if disclosure_only.intersection(entry['citation_ids']):
                raise _Stop('answer_blocked', detail='disclosure_only')


def _check_catalogue(catalogue_digest):
    if catalogue_digest is not None and vector_store.digest(evidence_selection._CATALOGUE) != catalogue_digest:
        raise _Stop('processing_error', detail='catalogue_changed')


def _check_snapshot(cfg, targets, documents, catalogue_digest):
    for target in targets:
        names = [_ref(doc) for doc in target.documents]
        try:
            if vector_store.digest(target.path) != target.digest:
                raise _Stop('processing_error', names, detail='target_changed')
            current = vector_search.load_target(target.path)
            if current != target.manifest:
                raise _Stop('processing_error', names, detail='target_changed')
            vector_search.opened(cfg, current)
        except _Stop:
            raise
        except Exception as exc:
            raise _Stop('processing_error', names, detail=_audit_detail(exc, 'target_changed')) from None
    _bind(documents)
    _check_catalogue(catalogue_digest)


def _attachment_labels(documents):
    counts = Counter(doc['display_name'] for doc in documents)
    return {doc['document_id']: (f"{doc['display_name']} (document {doc['document_id']})"
                                 if counts[doc['display_name']] > 1 else doc['display_name'])
            for doc in documents}


def _format_citation(citation, labels):
    names = ', '.join(labels[doc['document_id']] for doc in citation['attachments'])
    section = f", {citation['section']}" if citation['section'] else ''
    return (f"Source excerpt [{citation['id']}] {names}{section} "
            f"[{citation['start']},{citation['end']})\n{citation['text']}")


def _deliver(parts, question, citations, documents):
    labels = _attachment_labels(documents)
    shared = Counter((part['start'], part['end']) for part in parts)
    selected = {}
    lines = []
    number = 0
    for part in parts:
        part['question'] = question[part['start']:part['end']]
        part['label'] = answer_parts.LABELS[part['outcome']]
        if part.get('calculation_issue') == 'amount_validation_failed':
            part['label'] = ('Part of this answer was removed because an amount could not be validated. '
                             'The remaining findings may be incomplete.')
        elif part.get("calculation_incomplete"):
            part["label"] += " The rate, duration and applicable limits could not all be confirmed, so no total was calculated."
        lines.append(part['question'] + '\n' + part['label'])
        for entry in part['entries']:
            for key in entry['citation_ids']:
                selected[key] = citations[key]
            ids = {doc['document_id'] for key in entry['citation_ids'] for doc in citations[key]['attachments']}
            entry['cited_attachments'] = [_ref(doc) for doc in documents if doc['document_id'] in ids]
            entry['other_attachments'] = [_ref(doc) for doc in documents if doc['document_id'] not in ids]
            names = ', '.join(labels[doc['document_id']] for doc in entry['cited_attachments'])
            marks = ' '.join(f'[{key}]' for key in entry['citation_ids'])
            calculation = entry['calculation']
            if calculation is not None:
                entry['text'] = answer_parts.calculation_text(calculation, names)
            if entry['role'] == 'support':
                number += 1
                entry['scope'] = names if shared[part['start'], part['end']] > 1 else ''
                prefix = f"Under {entry['scope']}: " if entry['scope'] and calculation is None else ''
                lines.append(f"Claim {number}: {prefix}{entry['text']} {marks}\nCited: {names}")
            else:
                heading = {'disclosure': 'Policy disclosure', 'source_term': 'Stated term',
                           'applicability': 'Applicability condition'}[entry['role']]
                lines.append(f'{heading} {marks}\nCited: {names}')
            if entry['other_attachments']:
                lines[-1] += '\nNot cited here: ' + ', '.join(
                    labels[doc['document_id']] for doc in entry['other_attachments'])
    if number:
        lines.insert(0, _ANSWER_NOTICE)
    lines.extend(_format_citation(citation, labels) for citation in selected.values())
    status = answer_parts.status_for(parts)
    result = {'status': status, 'parts': parts, 'citations': list(selected.values()), 'text': '\n\n'.join(lines)}
    if status == 'gap':
        if all(part['outcome'] == 'withheld' for part in parts):
            result.update(reason='local_validation_failed', step='validate')
        else:
            result.update(reason='evidence_incomplete', step='propose')
    elif status == 'clarification':
        result.update(reason='clarification_needed', step='propose')
    return result


def _failure(code, step, detail, affected):
    direct_detail = detail in ('model_output_invalid', 'model_output_limit')
    text = _DETAIL_MESSAGES[detail] if direct_detail else _MESSAGES[code]
    if affected:
        labels = [f"{doc['display_name']} (document {doc['document_id']})" for doc in affected]
        text += '\nAttachments: ' + ', '.join(labels)
    if detail is not None and not direct_detail:
        text += f'\nStep: {step}. {_DETAIL_MESSAGES[detail]}'
    status = {'processing_error': 'error', 'attachments_required': 'clarification'}.get(code, 'gap')
    return {'status': status, 'reason': code, 'step': step, 'detail': detail, 'text': text,
            'affected_attachments': affected, 'parts': [], 'citations': []}


def ask_attached_documents(config_path: str | Path, question: str, *,
                           attachments: list[Attachment] | tuple[Attachment, ...],
                           adapter: AnswerAdapter | None = None) -> dict:
    """Return cited text and structured evidence, or a fixed fail-closed outcome."""
    record = {'schema': 'attached-answer-7', 'validation': 'local', 'attachments': [], 'search_receipts': [],
              'evidence_inventories': [], 'model_calls': []}
    step, detail = 'bind', 'request_invalid'
    public = False
    try:
        question = _text(question)
        documents, texts = _bind(attachments)
        record['attachments'] = [_ref(doc) for doc in documents]
        if public_policy.TEXT_SHA in texts:
            step, detail = 'bind', 'transcript_invalid'
            public = public_policy.select(documents)
            record['provenance'] = public_policy.PROVENANCE.copy()
        if adapter is None:
            raise _Stop('processing_error', detail='adapter_missing')
        step, detail = 'targets', 'target_invalid'
        targets = _targets(documents)
        step, detail = 'search', 'config_invalid'
        cfg = vector_store.config(config_path)
        step, detail = 'restrictions', 'catalogue_invalid'
        catalogue_digest, reviewed_source, disclosure_ranges = _load_owner_ranges(documents)
        step, detail = 'evidence', 'evidence_invalid'
        citations = _collect(config_path, cfg, question, targets, documents, texts, record['search_receipts'])
        if public:
            public_policy.verify_passages(citations.values())
            step, detail = 'recheck', 'transcript_invalid'
            public_policy.select(documents)
            _check_snapshot(cfg, targets, documents, catalogue_digest)
        inventories = {hit['source_sha256']: hit['inventory_sha256'] for hit in citations.values()}
        record['evidence_inventories'] = [
            {'source_sha256': source, 'inventory_sha256': digest} for source, digest in inventories.items()
        ]
        passage_keys = {hit['chunk_key'] for hit in citations.values()}
        ranked_groups = [[key for key in receipt['ranked_chunk_keys'] if key in passage_keys]
                         for receipt in record['search_receipts']]
        disclosure_only = {key for key, hit in citations.items()
                           if hit['source_sha256'] == reviewed_source and any(
                               hit['start'] < end and start < hit['end'] for start, end in disclosure_ranges)}
        payload = {'question': question, 'passages': list(citations.values()),
                   'disclosure_only_ids': sorted(disclosure_only),
                   'ranked_chunk_keys': ranked_groups}
        step, detail = 'propose', 'model_failed'
        proposal = _invoke(adapter, 'propose', payload, record['model_calls'])
        detail = 'model_output_invalid'
        parts = answer_parts.validate_proposal(proposal, question, citations)
        step, detail = 'restrictions', 'catalogue_changed'
        _check_catalogue(catalogue_digest)
        _check_disclosure_ranges(parts.values(), disclosure_only)
        step, detail = 'validate', 'model_output_invalid'
        resolved = answer_parts.resolve_parts(parts, question, citations)
        _check_disclosure_ranges(resolved, disclosure_only)
        step, detail = 'recheck', 'target_changed'
        _check_snapshot(cfg, targets, documents, catalogue_digest)
        if public:
            detail = 'transcript_invalid'
            public_policy.select(documents)
        record.update(_deliver(resolved, question, citations, documents))
    except _Stop as exc:
        record.update(_failure(exc.code, exc.step or step, exc.detail, exc.documents))
    except Exception:
        record.update(_failure('processing_error', step, detail, []))
    if public:
        record['text'] = public_policy.NOTICE + '\n\n' + record['text']
    return le.seal(record)
