"""Read-only citation reports from explicitly selected inspection text."""
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
import re
import sys

import pymupdf

from .citation_geometry import GeometryError, NativePage, _inside, transform_box
from .inspection_artifacts import InspectionError, canonical, digest
from .metadata import _read_inspection, verify_metadata_run
from .page_inspection import MAX_SOURCE_BYTES

REQUEST_SCHEMA = 'source-selection-1'
REPORT_SCHEMA = 'source-citations-1'
ELIGIBILITY = 'not_assessed'
SHA = re.compile(r'[a-f0-9]{64}')
DNS = re.compile(r'(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _positive(value):
    return type(value) is int and value > 0


def _box(value):
    return (isinstance(value, list) and len(value) == 4
            and all(type(v) in (int, float) and -1e9 <= v <= 1e9 for v in value)
            and value[0] < value[2] and value[1] < value[3])


def _request_keys(value, allowed, context, *, strict):
    if strict:
        unknown = value.keys() - allowed
        if unknown:
            name = min(unknown)
            label = json.dumps(name) if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,63}', name) else '<invalid name>'
            raise ValueError(f'{context} has unknown field {label}. Remove it or correct the field name.')


def _region_spec(region, *, strict):
    _require(isinstance(region, dict), 'Expected a region object.')
    _require(_positive(region.get('page')), 'Region page must be a positive integer.')
    channel = region.get('channel')
    _require(channel in ('native', 'poppler', 'ocr'), 'Unknown selection channel.')
    allowed = {'page', 'channel', 'range', 'box'}
    if channel == 'ocr':
        allowed.add('ocr_region')
    _request_keys(region, allowed, 'Selection region', strict=strict)
    span = region.get('range')
    _require(isinstance(span, list) and len(span) == 2
             and all(type(v) is int for v in span) and 0 <= span[0] < span[1],
             'Expected a nonempty half-open character range.')
    _require('box' not in region or _box(region['box']), 'Invalid region box.')
    if channel == 'ocr':
        _require(type(region.get('ocr_region')) is int and region['ocr_region'] >= 0,
                 'OCR selection requires a zero-based OCR region.')


def _request(value, *, strict=True):
    _require(isinstance(value, dict) and value.get('schema') == REQUEST_SCHEMA,
             'Expected a source-selection-1 request.')
    _request_keys(value, {'schema', 'sources', 'items'}, 'Selection request', strict=strict)
    sources, items = value.get('sources'), value.get('items')
    _require(isinstance(sources, list) and sources and isinstance(items, list) and items,
             'The request needs nonempty source and item lists.')
    source_ids, item_ids = set(), set()
    for source in sources:
        _require(isinstance(source, dict) and _string(source.get('id'))
                 and source['id'] not in source_ids, 'Expected unique source IDs.')
        _request_keys(source, {'id', 'pdf', 'inspection_run', 'source_sha256', 'inspection_manifest_sha256',
                               'metadata_run', 'acquisition_records'}, 'Source binding', strict=strict)
        for name in ('pdf', 'inspection_run', 'source_sha256', 'inspection_manifest_sha256'):
            _require(_string(source.get(name)), 'A source binding is missing.')
        for name in ('source_sha256', 'inspection_manifest_sha256'):
            _require(SHA.fullmatch(source[name]), 'Invalid source binding digest.')
        _require('metadata_run' not in source or _string(source['metadata_run']), 'Invalid metadata path.')
        records = source.get('acquisition_records', [])
        _require(isinstance(records, list) and all(_string(p) for p in records),
                 'Acquisition records must be a list of local paths.')
        source_ids.add(source['id'])
    for item in items:
        _require(isinstance(item, dict) and _string(item.get('id'))
                 and item['id'] not in item_ids, 'Expected unique item IDs.')
        item_ids.add(item['id'])
        if item.get('kind') == 'gap':
            _request_keys(item, {'id', 'kind', 'expected_source', 'refers_to'}, 'Gap item', strict=strict)
            _require(_string(item.get('expected_source')) and _string(item.get('refers_to')),
                     'A gap needs an expected source and a referring citation.')
            continue
        _require(item.get('kind') in ('passage', 'cell') and _string(item.get('source'))
                 and item['source'] in source_ids, 'Expected a passage or cell with a declared source.')
        allowed = {'id', 'kind', 'source', 'regions'}
        if item['kind'] == 'cell':
            allowed.add('table')
        _request_keys(item, allowed, 'Citation item', strict=strict)
        regions = item.get('regions')
        _require(isinstance(regions, list) and regions, 'A citation needs ordered regions.')
        for region in regions:
            _region_spec(region, strict=strict)
        if item['kind'] == 'cell':
            _table_spec(item, regions, strict=strict)
    direct_ids = {item['id'] for item in items if item['kind'] != 'gap'}
    _require(all(i['refers_to'] in direct_ids for i in items if i['kind'] == 'gap'),
             'A gap must refer to a passage or cell.')
    return sources, items


def _table_spec(item, regions, *, strict):
    _require(len(regions) == 1 and 'box' in regions[0], 'A cell needs one region with a box.')
    table = item.get('table')
    _require(isinstance(table, dict) and _string(table.get('id')), 'A cell needs a table ID.')
    _request_keys(table, {'id', 'regions', 'row', 'column', 'row_span', 'column_span',
                          'row_headers', 'column_headers', 'notes'}, 'Table context', strict=strict)
    extents = table.get('regions')
    _require(isinstance(extents, list) and extents and all(
        isinstance(r, dict) and _positive(r.get('page')) and _box(r.get('box')) for r in extents),
        'A table needs valid page regions.')
    for extent in extents:
        _request_keys(extent, {'page', 'box'}, 'Table extent', strict=strict)
    _require(len({r['page'] for r in extents}) == len(extents), 'Use one extent per table page.')
    for key in ('row', 'column', 'row_span', 'column_span'):
        _require(_positive(table.get(key, 1 if key.endswith('_span') else None)), 'Invalid table address or span.')
    for axis in ('row_headers', 'column_headers'):
        levels = table.get(axis, [])
        _require(isinstance(levels, list) and all(isinstance(level, list) for level in levels),
                 'Headers must be lists of candidate lists in level order.')
        for level in levels:
            for candidate in level:
                _region_spec(candidate, strict=strict)
                _require('box' in candidate, 'A table header needs a box.')
    notes = table.get('notes', [])
    _require(isinstance(notes, list), 'Notes must be a list.')
    for note in notes:
        _require(isinstance(note, dict), 'Expected a note object.')
        _request_keys(note, {'marker', 'text'}, 'Table note', strict=strict)
        _region_spec(note.get('marker'), strict=strict)
        _region_spec(note.get('text'), strict=strict)


def _supplied_url(value):
    if not isinstance(value, str) or not value.isascii():
        return None
    match = re.fullmatch(r'(https?)://([^/?#]+)/?', value, re.IGNORECASE)
    if match is None:
        return None
    scheme, host = match.groups()
    if (len(host) > 253 or not DNS.fullmatch(host)
            or host.lower().endswith(('.local', '.localhost', '.internal', '.onion'))):
        return None
    return f'{scheme.lower()}://{host.lower()}'


def _acquisition(paths, sha, base):
    records, issues = [], []
    for n, path in enumerate(paths, 1):
        try:
            raw = (base / path).read_bytes()
            record = json.loads(raw)
            _require(isinstance(record, dict) and record.get('schema') == 'source-acquisition-1'
                     and _string(record.get('recorder')) and _string(record.get('retrieved_at')),
                     'Malformed acquisition record.')
            timestamp = datetime.fromisoformat(record['retrieved_at'])
            _require(timestamp.utcoffset() is not None, 'Acquisition timestamp requires an offset.')
        except (OSError, ValueError, TypeError):
            issues.append({'record': n, 'reason': 'unreadable_or_malformed_acquisition_record'})
            continue
        if record.get('source_sha256') != sha:
            issues.append({'record': n, 'reason': 'acquisition_source_mismatch'})
            continue
        url = _supplied_url(record.get('url'))
        if 'url' in record and url is None:
            issues.append({'record': n, 'reason': 'acquisition_url_omitted'})
        records.append({'sha256': digest(raw), 'status': 'unverified_assertion',
                        'recorder': record['recorder'], 'retrieved_at': timestamp.isoformat(), 'url': url})
    distinct = {(r['url'], r['retrieved_at']) for r in records}
    return {'status': ('conflicting_assertions' if len(distinct) > 1 else
                       'unverified_assertion' if records else 'unavailable'),
            'records': records, 'issues': issues}


@dataclass
class Source:
    doc: pymupdf.Document
    pages: dict
    ocr: dict
    run: Path
    binding: dict
    native: dict = field(default_factory=dict)

    def geometry(self, number):
        if number not in self.native:
            try:
                self.native[number] = NativePage(self.doc[number - 1], self.pages[number])
            except GeometryError as exc:
                self.native[number] = exc
            except (ValueError, RuntimeError, KeyError, IndexError, ArithmeticError):
                self.native[number] = GeometryError('unresolved', 'Native geometry could not be attributed.')
        result = self.native[number]
        if isinstance(result, GeometryError):
            raise result
        return result


def _metadata(path, sha, inspection_sha):
    if path is None:
        return {'status': 'unavailable'}
    raw_manifest = (path / 'manifest.json').read_bytes()
    metadata = verify_metadata_run(path)
    if (metadata.get('source_sha256'), metadata.get('inspection_manifest_sha256')) != (sha, inspection_sha):
        raise ValueError('Metadata binding disagrees with the citation source and inspection run.')
    raw = (path / 'metadata.json').read_bytes()
    if (json.loads(raw_manifest) != metadata or digest(raw) != metadata['artifacts']['metadata.json']
            or verify_metadata_run(path) != metadata
            or (path / 'manifest.json').read_bytes() != raw_manifest):
        raise ValueError('Metadata changed during verification.')
    payload = json.loads(raw)
    fields = payload['fields']
    selected = {key: fields[key] for key in
                ('insurer', 'product_name', 'uin', 'document_type', 'stated_edition', 'document_dates', 'internal_version')}
    return {'status': 'available', 'manifest_sha256': digest(raw_manifest),
            'execution_status': payload['execution_status'], 'coverage': payload['coverage'], 'fields': selected}


def _open_sources(specs, base, stack):
    live, results = {}, {}
    for spec in specs:
        src_id = spec['id']
        try:
            path = base / spec['pdf']
            _require(path.is_file(), 'Source must be a readable PDF file.')
            with path.open('rb') as handle:
                raw = handle.read(MAX_SOURCE_BYTES + 1)
            _require(raw.startswith(b'%PDF-') and len(raw) <= MAX_SOURCE_BYTES,
                     'Expected a readable PDF of at most 100 MB.')
            sha = digest(raw)
            _require(sha == spec['source_sha256'], 'Source PDF digest mismatch.')
            doc = stack.enter_context(pymupdf.open(stream=raw, filetype='pdf'))
            _require(not doc.is_encrypted and len(doc), 'Expected an unencrypted nonempty PDF.')
            run = (base / spec['inspection_run']).resolve()
            manifest, inspected, ocr, inspection_sha = _read_inspection(run, sha, len(raw), len(doc))
            _require(inspection_sha == spec['inspection_manifest_sha256'], 'Inspection manifest digest mismatch.')
            metadata = _metadata((base / spec['metadata_run']).resolve() if 'metadata_run' in spec else None,
                                 sha, inspection_sha)
            binding = {'id': src_id, 'status': 'verified', 'source_sha256': sha,
                       'inspection_manifest_sha256': inspection_sha, 'inspection_schema': manifest['schema'],
                       'inspection_producer': manifest['code_identity'], 'inspection_policy': manifest['policy'],
                       'inspection_artifacts': manifest['artifacts'], 'metadata': metadata,
                       'acquisition': _acquisition(spec.get('acquisition_records', []), sha, base)}
            live[src_id] = Source(doc, {p['page']: p for p in inspected['pages']},
                                  {(r['page'], r['region']): r for r in ocr}, run, binding)
            results[src_id] = binding
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
            reason = (str(exc) if type(exc) in (ValueError, InspectionError)
                      and not isinstance(exc, (json.JSONDecodeError, UnicodeError))
                      else 'Unreadable or malformed PDF, inspection run or metadata run.')
            results[src_id] = {'id': src_id, 'status': 'rejected', 'reason': reason,
                               'recovery': 'Supply readable, matching PDF and inspection artifacts.'}
    return live, list(results.values())


def _ocr_text(source, spec):
    number, region = spec['page'], spec['ocr_region']
    entry = source.ocr.get((number, region), {})
    result = {'region': region, 'review_state': entry.get('review_state', 'unavailable'),
              'word_refs': list(range(len(entry.get('words', [])))) if entry.get('words') else None}
    artifact = f'page-{number}-region-{region}-ocr/candidate.txt'
    expected = entry.get('raw_text_sha256')
    if entry.get('status') != 'completed_unreviewed' or not expected:
        return None, None, result
    path = source.run / artifact
    if not path.resolve().is_relative_to(source.run) or not path.is_file():
        return None, None, result
    raw = path.read_bytes()
    if digest(raw) != expected:
        return None, None, result
    return raw.decode('utf-8'), expected, result


def _region(source, spec):
    number, channel = spec['page'], spec['channel']
    start, end = spec['range']
    result = {'page': number, 'range': [start, end], 'channel': channel, 'eligibility': ELIGIBILITY}
    if 'box' in spec:
        result['supplied_box'] = spec['box']
    record = source.pages.get(number)
    if record is None:
        return {**result, 'status': 'unresolved', 'reason': 'Page is outside inspection coverage.'}
    result.update(inspection_status=record['status'], issue_codes=[i.get('code') for i in record['issues']])
    if channel == 'ocr':
        try:
            text, artifact, result['ocr'] = _ocr_text(source, spec)
        except (OSError, UnicodeError):
            return {**result, 'status': 'unresolved', 'reason': 'OCR text artifact is unreadable.'}
    else:
        text = record.get(channel + '_text')
        artifact = source.binding['inspection_artifacts']['pages.json']
    if not isinstance(text, str):
        return {**result, 'status': 'unresolved', 'reason': 'Selected channel has no bound text.'}
    if end > len(text.removesuffix('\f')):
        return {**result, 'status': 'mismatch', 'reason': 'Selection is outside the bound page text.'}
    quote = text[start:end]
    result.update(quote=quote, quote_sha256=digest(quote.encode()), artifact_sha256=artifact)
    if channel != 'native':
        return {**result, 'status': 'page_only', 'reason': 'This channel has no supported character geometry.'}
    try:
        geometry = source.geometry(number)
        result['frame'] = geometry.frame
        glyphs = geometry.locate(start, end)
        result['glyphs'] = [{'span_id': g['span_id'], 'box': g['bbox'],
                             'status': g.get('status', 'unavailable'), 'reasons': g.get('reasons', [])}
                            for g in glyphs]
        if 'box' in spec and (not _inside(spec['box'], geometry.extent)
                              or any(not _inside(g['bbox'], spec['box'], .5) for g in glyphs)):
            return {**result, 'status': 'mismatch', 'reason': 'Supplied box disagrees with source glyphs.'}
        return {**result, 'status': 'located'}
    except GeometryError as exc:
        return {**result, 'status': exc.status, 'reason': str(exc)}


def _overlap(a, b):
    return not (pymupdf.Rect(a) & pymupdf.Rect(b)).is_empty


def _extent_check(source, region):
    if region['status'] != 'located':
        return 'inconsistent' if region['status'] == 'mismatch' else 'asserted_unchecked'
    geometry = source.geometry(region['page'])
    selected = {g['span_id'] for g in region['glyphs']}
    box = region['supplied_box']
    if any(o['span_id'] not in selected and not o['text'].isspace() and _overlap(box, o['bbox'])
           for o in geometry.observations):
        return 'inconsistent'
    if any(code == 'visibility_analysis_incomplete' for code in region['issue_codes']):
        return 'asserted_unchecked'
    return 'geometry_consistent'


def _header_status(source, cell, head, axis, extents):
    if (head['page'] not in extents or not _inside(head['supplied_box'], extents[head['page']])):
        return 'inconsistent'
    if head['status'] == 'mismatch':
        return 'inconsistent'
    if cell['status'] != 'located' or head['page'] != cell['page']:
        return 'asserted_unchecked'
    state = _extent_check(source, head)
    if state != 'geometry_consistent':
        return state
    rotation = source.geometry(cell['page']).rotation
    h = transform_box(head['supplied_box'], rotation)
    c = transform_box(cell['supplied_box'], rotation)
    if axis == 'column_headers':
        valid = h[3] <= c[1] and h[0] <= (c[0] + c[2]) / 2 < h[2]
    else:
        valid = h[2] <= c[0] and h[1] <= (c[1] + c[3]) / 2 < h[3]
    return 'geometry_consistent' if valid else 'inconsistent'


def _table(source, cell, table, clashes):
    extents = {r['page']: r['box'] for r in table['regions']}
    cell_box = cell['supplied_box']
    result = {'id': table['id'], 'supplied_regions': table['regions'], 'relationship': 'asserted',
              'address': {k: table.get(k, 1) for k in ('row', 'column', 'row_span', 'column_span')},
              'axes': {}, 'notes': []}
    state = _extent_check(source, cell)
    if (clashes or cell['page'] not in extents or not _inside(cell_box, extents[cell['page']])
            or any(not 1 <= p <= len(source.doc) or not _inside(box, transform_box(
                source.doc[p-1].rect, source.doc[p-1].derotation_matrix)) for p, box in extents.items())):
        state = 'inconsistent'
    result['cell_extent_status'] = state
    for axis in ('row_headers', 'column_headers'):
        levels = result['axes'][axis] = []
        for specs in table.get(axis) or [[]]:
            heads = [_region(source, spec) for spec in specs]
            states = [_header_status(source, cell, h, axis, extents) for h in heads]
            if any(a['page'] == b['page'] and _overlap(a['supplied_box'], b['supplied_box'])
                   for n, a in enumerate(heads) for b in heads[n+1:]):
                level = 'inconsistent'
            elif not states:
                level = 'missing'
            elif state == 'inconsistent':
                level = 'inconsistent'
            elif state != 'geometry_consistent':
                level = 'asserted_unchecked'
            elif states.count('geometry_consistent') > 1:
                level = 'ambiguous'
            elif all(s in ('geometry_consistent', 'inconsistent') for s in states) and 'geometry_consistent' in states:
                level = 'geometry_consistent'
            elif 'asserted_unchecked' in states:
                level = 'asserted_unchecked'
            else:
                level = 'inconsistent'
            levels.append({'status': level, 'candidates': [{**h, 'context_status': s} for h, s in zip(heads, states)]})
    for spec in table.get('notes', []):
        marker, text = (_region(source, spec[key]) for key in ('marker', 'text'))
        located = (marker['status'] == text['status'] == cell['status'] == 'located'
                   and marker['page'] == cell['page']
                   and all(_inside(g['box'], cell_box) for g in marker['glyphs']))
        result['notes'].append({'status': 'anchors_located' if located else 'unresolved',
                                'relationship': 'asserted', 'marker': marker, 'text': text})
    return result


def _table_clashes(items):
    tables, bad = {}, set()
    for item in items:
        if item['kind'] != 'cell':
            continue
        table = item['table']
        key = item['source'], table['id']
        regions = {r['page']: r['box'] for r in table['regions']}
        if key in tables and regions != tables[key]:
            bad.add(key)
        for other, bounds in tables.items():
            if key[0] == other[0] and other != key and any(
                    p in bounds and _overlap(box, bounds[p]) for p, box in regions.items()):
                bad.update((key, other))
        tables[key] = regions
    return bad


def _citation_id(sha, regions):
    def thousandths(n):
        return int((Decimal(str(n)) * 1000).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    parts = [[sha, r['frame']['version'], r['page'],
              [[thousandths(n) for n in g['box']] for g in r['glyphs']],
              r['channel'], r['quote_sha256']] for r in regions]
    return digest(canonical(parts))


def _has_inspection_issues(regions):
    return any(r.get('issue_codes') or any(g['reasons'] for g in r.get('glyphs', [])) for r in regions)


def build_report(request, base):
    specs, items = _request(request)
    statuses = []
    with ExitStack() as stack:
        sources, bindings = _open_sources(specs, base, stack)
        clashes = _table_clashes(items)
        for item in items:
            result = {'id': item['id'], 'kind': item['kind'], 'eligibility': ELIGIBILITY}
            if item['kind'] == 'gap':
                result.update(status='source_unavailable', expected_source=item['expected_source'],
                              refers_to=item['refers_to'])
            elif item['source'] not in sources:
                result.update(source=item['source'], status='rejected', reason='Required source was rejected.')
            else:
                src = sources[item['source']]
                regions = [_region(src, region) for region in item['regions']]
                present = [r['status'] for r in regions]
                status = next((s for s in ('mismatch', 'ambiguous', 'unresolved', 'page_only') if s in present), 'located')
                related_regions = list(regions)
                result.update(source=item['source'], status=status, regions=regions)
                if status == 'located':
                    result['citation_id'] = _citation_id(src.binding['source_sha256'], regions)
                if item['kind'] == 'cell':
                    table = item['table']
                    context = _table(src, regions[0], table, (item['source'], table['id']) in clashes)
                    result['table_context'] = context
                    levels = [level for axis in context['axes'].values() for level in axis]
                    notes = context['notes']
                    related_regions.extend(r for level in levels for r in level['candidates'])
                    related_regions.extend(n[key] for n in notes for key in ('marker', 'text'))
                    if status == 'located' and (context['cell_extent_status'] != 'geometry_consistent'
                            or any(l['status'] != 'geometry_consistent' for l in levels)
                            or any(n['status'] != 'anchors_located' for n in notes)):
                        result['status'] = 'context_unresolved'
                result['inspection_issues'] = _has_inspection_issues(related_regions)
            statuses.append(result)
    usable = any(r['status'] in {'located', 'page_only', 'context_unresolved'}
                 or any(p['status'] in {'located', 'page_only'} for p in r.get('regions', [])) for r in statuses)
    complete = all(r['status'] == 'located' for r in statuses) and all(s['status'] == 'verified' for s in bindings)
    execution = 'complete' if complete else 'partial' if usable else 'failed'
    return {'schema': REPORT_SCHEMA, 'execution_status': execution, 'eligibility': ELIGIBILITY,
            'sources': bindings, 'items': statuses,
            'items_with_inspection_issues': sum(bool(r.get('inspection_issues')) for r in statuses)}


def run_request(path, output, errors, *, historical=None, report_sha256=None, current=None):
    try:
        request = json.loads(path.read_bytes())
        base = path.resolve().parent
        if historical is not None:
            from .citation_history import UnsupportedHistory, rematch_history, verify_history

            raw = historical.read_bytes()
            _require(digest(raw) == report_sha256, 'Historical report digest mismatch.')
            old = json.loads(raw)
            try:
                report = verify_history(old, request, base)
            except UnsupportedHistory as exc:
                report = {'schema': 'source-citation-integrity-1', 'execution_status': 'partial',
                          'eligibility': ELIGIBILITY, 'integrity': 'unverified', 'reason': str(exc)}
            if current is not None and report['execution_status'] == 'complete':
                report = rematch_history(old, json.loads(current.read_bytes()), current.resolve().parent)
            report['historical_report_sha256'] = report_sha256
        else:
            report = build_report(request, base)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError, IndexError) as exc:
        reason = str(exc) if type(exc) is ValueError else 'Unreadable or malformed source selection request.'
        print(f'Source tagging stopped: {reason}', file=errors)
        return 2
    try:
        if output is None:
            raise OSError('Report output stream is unavailable.')
        payload = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False) + '\n'
        if output.write(payload) != len(payload):
            raise OSError('Short report write.')
        output.flush()
    except (OSError, ValueError):
        print('Source tagging stopped: could not write a complete report.', file=errors)
        if output is not None and output is sys.stdout:
            # Prevent interpreter shutdown from retrying a failed stdout flush.
            try:
                with open(os.devnull, 'wb') as sink:
                    os.dup2(sink.fileno(), output.fileno())
            except (OSError, ValueError):
                pass
        return 2
    return {'complete': 0, 'partial': 1, 'failed': 2}[report['execution_status']]
