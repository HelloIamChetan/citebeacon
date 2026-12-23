"""Integrity and native rematching for externally retained citation reports."""
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path

import pymupdf

from .citation_geometry import transform_box
from .inspection_artifacts import EXPECTED, SCHEMA, digest, file_digest, producer_identity
from .render_visibility import POLICY
from .source_tagging import (ELIGIBILITY, REPORT_SCHEMA, _citation_id, _metadata, _open_sources,
                             _region, _request, _require, _supplied_url)

HISTORICAL_INSPECTION_SCHEMA = 'hidden-text-ocr-2'


class UnsupportedHistory(ValueError):
    pass


def _verified_artifact(run, name, sha):
    relative = Path(name)
    path = run / relative
    _require(not relative.is_absolute() and '..' not in relative.parts
             and path.resolve().is_relative_to(run) and path.is_file(),
             'Missing or unsafe historical artifact.')
    _require(file_digest(path) == sha, 'Historical artifact hash mismatch.')
    return path


def _verify_source(spec, binding, base):
    sha = spec['source_sha256']
    _require(binding['source_sha256'] == sha and file_digest(base / spec['pdf']) == sha,
             'Historical PDF digest mismatch.')
    run = (base / spec['inspection_run']).resolve()
    _require(not (run / 'failure.json').exists(), 'Historical inspection was not published.')
    manifest_raw = (run / 'manifest.json').read_bytes()
    _require(digest(manifest_raw) == spec['inspection_manifest_sha256'] == binding['inspection_manifest_sha256'],
             'Historical inspection manifest hash mismatch.')
    manifest = json.loads(manifest_raw)
    if manifest.get('schema') != HISTORICAL_INSPECTION_SCHEMA:
        raise UnsupportedHistory('Unsupported historical inspection schema.')
    for key in ('schema', 'producer', 'policy'):
        field = 'code_identity' if key == 'producer' else key
        _require(manifest.get(field) == binding['inspection_' + key], 'Historical inspection identity mismatch.')
    hashes = manifest.get('artifacts')
    _require(manifest.get('completion') == 'complete' and manifest.get('source_sha256') == sha
             and isinstance(hashes, dict) and hashes == binding['inspection_artifacts']
             and 'pages.json' in hashes and 'ocr.json' in hashes, 'Historical inspection binding mismatch.')
    for name, wanted in hashes.items():
        _verified_artifact(run, name, wanted)
    pages_raw, ocr_raw = ((run / name).read_bytes() for name in ('pages.json', 'ocr.json'))
    _require(digest(pages_raw) == hashes['pages.json'] and digest(ocr_raw) == hashes['ocr.json'],
             'Historical inspection artifacts changed while reading.')
    pages = {p['page']: p for p in json.loads(pages_raw)['pages']}
    ocr = {(r['page'], r['region']): r for r in json.loads(ocr_raw)}
    if binding['metadata']['status'] == 'available':
        _require(_metadata((base / spec['metadata_run']).resolve(), sha, digest(manifest_raw)) == binding['metadata'],
                 'Historical metadata binding or fields differ.')
    recorded = {}
    for path in spec.get('acquisition_records', []):
        try:
            raw = (base / path).read_bytes()
        except OSError:
            continue
        recorded[digest(raw)] = raw
    for record in binding['acquisition']['records']:
        original = json.loads(recorded[record['sha256']])
        _require(original.get('source_sha256') == sha and record['recorder'] == original['recorder']
                 and record['url'] == _supplied_url(original.get('url'))
                 and record['retrieved_at'] == datetime.fromisoformat(original['retrieved_at']).isoformat()
                 and record['status'] == 'unverified_assertion', 'Historical acquisition binding differs.')
    binaries = manifest['tools']['binaries']
    current = (manifest['schema'] == SCHEMA and manifest['code_identity'] == producer_identity()
               and manifest['policy'] == POLICY
               and manifest['tools']['versions'] == EXPECTED
               and binaries.get('pymupdf') == file_digest(Path(pymupdf.__file__))
               and binaries.get('mupdf_native') == file_digest(Path(pymupdf.mupdf._mupdf.__file__)))
    return run, pages, ocr, hashes, 'current' if current else 'superseded'


def _anchors(item):
    for index, region in enumerate(item.get('regions', [])):
        yield ['regions', index], region
    if 'table_context' in item:
        table = item['table_context']
        for axis, levels in table['axes'].items():
            for index, level in enumerate(levels):
                for number, region in enumerate(level['candidates']):
                    yield [axis, index, number], region
        for index, note in enumerate(table['notes']):
            for key in ('marker', 'text'):
                yield ['notes', index, key], note[key]


def _verify_quote(region, source):
    run, pages, ocr, hashes, _ = source
    if 'quote' not in region:
        _require(region.get('status') not in ('located', 'page_only'), 'Historical quote is missing.')
        return
    page = pages[region['page']]
    channel = region['channel']
    if channel == 'ocr':
        number = region['ocr']['region']
        key = region['page'], number
        name = f'page-{key[0]}-region-{key[1]}-ocr/candidate.txt'
        wanted = ocr[key]['raw_text_sha256']
        _require(wanted == hashes.get(name), 'Historical OCR artifact binding differs.')
        raw = _verified_artifact(run, name, wanted).read_bytes()
        _require(digest(raw) == wanted, 'Historical OCR artifact changed while reading.')
        text = raw.decode('utf-8')
    else:
        _require(channel in ('native', 'poppler'), 'Unsupported historical channel.')
        text, wanted = page[channel + '_text'], hashes['pages.json']
    start, end = region['range']
    _require(type(start) is int and type(end) is int and 0 <= start < end <= len(text.removesuffix('\f'))
             and region['quote'] == text[start:end] and region['artifact_sha256'] == wanted
             and region['quote_sha256'] == digest(region['quote'].encode()),
             'Historical quote does not match its artifact and range.')
    spans = {g['span_id']: g for g in page['observations']}
    if not region.get('glyphs'):
        _require(region['status'] != 'located', 'Located historical quote has no glyphs.')
        return
    _, _, width, height = page['page_rect']
    inverse = pymupdf.Matrix(*{0: (1, 0, 0, 1, 0, 0), 90: (0, -1, 1, 0, 0, width),
                               180: (-1, 0, 0, -1, width, height),
                               270: (0, 1, -1, 0, height, 0)}[page['rotation']])
    for g in region['glyphs']:
        existing = spans[g['span_id']]
        _require(g['reasons'] == existing['reasons'] and g['status'] == existing['status']
                 and g['box'] == transform_box(existing['bbox'], inverse),
                 'Historical glyph label does not match its observation.')


def verify_history(old, request, base):
    if not isinstance(old, dict) or old.get('schema') != REPORT_SCHEMA:
        raise UnsupportedHistory('Unsupported historical citation report schema.')
    # Verify historic reports against the original request contract. New
    # requests, including current rematch requests, use strict field checks.
    specs, items = _request(request, strict=False)
    by_id, results = {}, []
    specs_by_id = {spec['id']: spec for spec in specs}
    _require([s['id'] for s in old['sources']] == [s['id'] for s in specs]
             and [i['id'] for i in old['items']] == [i['id'] for i in items],
             'Historical report does not match the original selection request.')
    for binding, spec in zip(old['sources'], specs):
        sid = binding['id']
        if binding['status'] == 'rejected':
            results.append({'id': sid, 'integrity': 'not_reported', 'currency': 'unavailable'})
            continue
        try:
            _require(binding['status'] == 'verified', 'Unknown historical source status.')
            by_id[sid] = _verify_source(spec, binding, base)
            results.append({'id': sid, 'integrity': 'intact', 'currency': by_id[sid][-1]})
        except UnsupportedHistory as exc:
            results.append({'id': sid, 'integrity': 'unverified', 'reason': str(exc)})
        except (OSError, ValueError, KeyError, AttributeError, TypeError, IndexError):
            results.append({'id': sid, 'integrity': 'failed',
                            'reason': 'Historical source or artifact binding could not be verified.'})
    findings = []
    for old_item, spec in zip(old['items'], items):
        source = old_item.get('source')
        try:
            _require(old_item['kind'] == spec['kind'] and source == spec.get('source')
                     and old_item['eligibility'] == ELIGIBILITY, 'Historical item binding differs.')
            anchors = list(_anchors(old_item))
            if not anchors:
                _require(old_item['status'] in ('source_unavailable', 'rejected'), 'Historical anchors are missing.')
                continue
            _require(source in by_id, 'Historical item source is not verified.')
            primary = old_item['regions']
            _require([(r['page'], r['channel'], r['range']) for r in primary]
                     == [(r['page'], r['channel'], r['range']) for r in spec['regions']],
                     'Historical item ranges differ from the request.')
            for _, region in anchors:
                _verify_quote(region, by_id[source])
            if 'citation_id' in old_item:
                _require(old_item['citation_id'] == _citation_id(specs_by_id[source]['source_sha256'], primary),
                         'Historical citation identity differs.')
        except (OSError, ValueError, KeyError, AttributeError, TypeError, IndexError):
            findings.append({'id': old_item.get('id'), 'reason': 'Historical item binding could not be verified.'})
    status = 'failed' if findings or any(s['integrity'] == 'failed' for s in results) else (
        'partial' if any(s['integrity'] != 'intact' for s in results) else 'complete')
    return {'schema': 'source-citation-integrity-1', 'execution_status': status, 'eligibility': ELIGIBILITY,
            'sources': results, 'issues': findings}


def rematch_history(old, current_request, current_base):
    specs, _ = _request(current_request)
    old_sources = {s['id']: s for s in old['sources']}
    results = []
    with ExitStack() as stack:
        sources, bindings = _open_sources(specs, current_base, stack)
        for item in old['items']:
            for location, previous in _anchors(item):
                sid = item['source']
                result = {'item': item['id'], 'position': location, 'status': 'unresolved',
                          'previous': previous, 'eligibility': ELIGIBILITY}
                try:
                    source = sources[sid]
                    _require(source.binding['source_sha256'] == old_sources[sid]['source_sha256'],
                             'Current PDF bytes differ from the historical PDF.')
                    _require(previous['status'] == 'located' and previous['channel'] == 'native',
                             'Historical selection has no located native geometry.')
                    geometry = source.geometry(previous['page'])
                    _require(previous['frame'] == geometry.frame, 'Historical and current page frames differ.')
                    span = geometry.rematch([g['box'] for g in previous['glyphs']], previous['quote'])
                    replacement = _region(source, {'channel': 'native', 'page': previous['page'], 'range': span})
                    _require(replacement['status'] == 'located', 'Current selection could not be located.')
                    result.update(status='unchanged_text' if replacement['quote'] == previous['quote'] else 'changed_text',
                                  current=replacement)
                except (ValueError, KeyError, IndexError) as exc:
                    result['reason'] = (str(exc) if isinstance(exc, ValueError)
                                        else 'Current source or page is unavailable.')
                results.append(result)
    found = sum(r['status'] != 'unresolved' for r in results)
    status = 'complete' if results and found == len(results) else 'partial' if found else 'failed'
    return {'schema': 'source-citation-rematch-1', 'execution_status': status, 'eligibility': ELIGIBILITY,
            'sources': bindings, 'regions': results}
