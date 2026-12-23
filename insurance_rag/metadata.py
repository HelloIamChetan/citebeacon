"""Local document metadata extraction. Outputs are inspection records only."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import uuid

import pymupdf

from .inspection_artifacts import (EXPECTED, ROOT, SCHEMA, InspectionError, contained_output,
                                   digest, file_digest, finish, producer_identity, write_bytes, write_json)
from .page_inspection import MAX_SOURCE_BYTES
from .render_visibility import POLICY

METADATA_SCHEMA = 'document-metadata-1'
RECEIPT_SCHEMA = 'metadata-receipt-1'
RULES = 'metadata-rules-4'
LOADED_SHA256 = file_digest(Path(__file__))
IST = timezone(timedelta(hours=5, minutes=30))
FIELDS = ('insurer', 'product_name', 'uin', 'document_type', 'stated_edition')
DATE_ROLES = ('effective', 'issue', 'publication', 'revision')
UIN_PATTERN = re.compile(r'\b[A-Z]{3}HL[A-Z]{2}\d{5}V\d{6}\b', re.I | re.ASCII)
HISTORY = re.compile(r'\b(?:formerly(?: known as)?|previously(?: known as)?|supersedes?|superseded|replaces?|earlier|(?:old|prior|former|previous) UIN)\b', re.I)
NON_IDENTITY = re.compile(r'\b(?:disclaimer|does not exist|not applicable|not an insurer|not (?:the|a) current)\b', re.I)
LEGAL_ISSUER = re.compile(r'[A-Za-z][\w &().,-]{2,100}\s(?:Limited|Ltd\.?)', re.I)
ADDRESS = re.compile(r'\b(?:insurance house|building|tower|floor|street|road)\b', re.I)
LABELS = {
    'insurer': r'(?:name of (?:the )?insurer|insurer(?: name)?|issuer(?: name)?|insurance company)',
    'product_name': r'(?:name of (?:the )?(?:product|plan)|product(?: name)?|plan name)',
    'uin': r'(?:product\s+)?(?:U\.?I\.?N\.?|unique identification number|unique identification no\.?)',
    'document_type': r'document type',
    'stated_edition': r'(?:edition|version|revision)(?: (?:number|no\.?))?',
    'effective': r'(?:effective(?: date)?|effective from|date of effect)',
    'issue': r'(?:issue date|date of issue|issued on)',
    'publication': r'(?:publication date|date of publication|published on)',
    'revision': r'(?:revision date|date of revision|revised on)',
}
LABEL_BODY = '(?:' + '|'.join(f'(?P<{name}>{pattern})' for name, pattern in LABELS.items()) + r')\s*[:：–-]'
LABEL = re.compile(r'(?:^|(?<=[|,:;：]))\s*' + LABEL_BODY, re.I)
EMBEDDED_LABEL = re.compile(r'(?<!\w)' + LABEL_BODY, re.I)
TITLE = re.compile(r'^\s*(?P<title>customer information sheet(?:\s*\(CIS\))?|policy wording(?:s)?|'
                   r'policy document|product brochure|brochure|endorsement)\s*$', re.I)
TYPE = {'policy wording': 'policy_wording', 'policy wordings': 'policy_wording',
        'policy document': 'policy_wording', 'brochure': 'brochure',
        'product brochure': 'brochure', 'endorsement': 'endorsement',
        'customer information sheet': 'customer_information_sheet', 'cis': 'customer_information_sheet'}
DATE_ISO = re.compile(r'\d{4}-\d{2}-\d{2}', re.ASCII)
DATE_NUMERIC = re.compile(r'(\d{1,2})([./-])(\d{1,2})\2(\d{4})', re.ASCII)
DATE_WORDS = re.compile(r'(\d{1,2})[ -]+([A-Za-z]+)[ ,\-]+(\d{4})', re.ASCII)
MONTHS = 'january february march april may june july august september october november december'.split()


def _coordinates(value, count: int) -> bool:
    return (isinstance(value, list) and len(value) == count
            and all(type(v) in {int, float} and -1e9 <= v <= 1e9 for v in value))


def _box(value) -> bool:
    return _coordinates(value, 4) and value[0] <= value[2] and value[1] <= value[3]


def _read_inspection(run: Path, sha: str, size: int, page_count: int) -> tuple[dict, dict, list, str]:
    if (run / 'failure.json').exists():
        raise InspectionError('Inspection publication failed. Supply a completed inspection run.')
    raw = (run / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise InspectionError('Malformed inspection manifest.')
    tools = manifest.get('tools')
    if (manifest.get('completion') != 'complete' or manifest.get('schema') != SCHEMA
            or manifest.get('policy') != POLICY or manifest.get('code_identity') != producer_identity()
            or not isinstance(tools, dict) or tools.get('versions') != EXPECTED
            or not isinstance(tools.get('binaries'), dict)
            or tools['binaries'].get('pymupdf') != file_digest(Path(pymupdf.__file__))
            or tools['binaries'].get('mupdf_native') != file_digest(Path(pymupdf.mupdf._mupdf.__file__))):
        raise InspectionError('Incompatible inspection manifest. Rerun inspect-pdf with current pinned tools.')
    if (manifest.get('source_sha256'), manifest.get('byte_length'), manifest.get('page_count')) != (sha, size, page_count):
        raise InspectionError('Inspection does not match the source PDF.')
    hashes = manifest.get('artifacts')
    if not isinstance(hashes, dict) or not {'pages.json', 'ocr.json', 'summary.json', 'reconstruction.html'} <= hashes.keys():
        raise InspectionError('Inspection artifact list is incomplete.')
    blobs = {}
    for name, expected in hashes.items():
        relative = Path(name)
        artifact = run / relative
        if relative.is_absolute() or '..' in relative.parts or not artifact.resolve().is_relative_to(run) or not artifact.is_file():
            raise InspectionError('Unsafe or missing inspection artifact.')
        if name in {'pages.json', 'ocr.json'}:
            blobs[name] = artifact.read_bytes()
            actual = digest(blobs[name])
        else:
            actual = file_digest(artifact)
        if actual != expected:
            raise InspectionError('Inspection artifact hash mismatch. Rerun inspection.')
    report = json.loads(blobs['pages.json'])
    ocr = json.loads(blobs['ocr.json'])
    if not isinstance(report, dict) or not isinstance(ocr, list):
        raise InspectionError('Malformed inspection payload.')
    if {k: v for k, v in report.items() if k != 'pages'} != {
            k: v for k, v in manifest.items() if k not in {'artifacts', 'completion'}}:
        raise InspectionError('Inspection report and manifest disagree.')
    selected, pages = report.get('selected_pages'), report.get('pages')
    if (not isinstance(selected, list) or not selected
            or any(type(n) is not int or not 1 <= n <= page_count for n in selected)
            or len(set(selected)) != len(selected) or not isinstance(pages, list)
            or any(not isinstance(p, dict) for p in pages)
            or [p.get('page') for p in pages] != selected):
        raise InspectionError('Invalid inspection page coverage.')
    coverage = 'all_pages' if selected == list(range(1, page_count + 1)) else 'partial'
    if report.get('coverage') != coverage:
        raise InspectionError('Inspection coverage disagrees with page selection.')
    for page in pages:
        if page.get('status') not in {'clean', 'needs_inspection'} or any(
                not isinstance(page.get(k), list) or any(not isinstance(item, dict) for item in page[k])
                for k in ('issues', 'observations', 'image_regions')):
            raise InspectionError('Malformed inspection page.')
        if page['status'] == 'clean' and (page['issues'] or any(o.get('reasons') for o in page['observations'])):
            raise InspectionError('Inspection page safety status disagrees with observations.')
        if (any(not _box(o.get('bbox')) or not _coordinates(o.get('origin'), 2) for o in page['observations'])
                or any('bbox' in item and not _box(item['bbox']) for item in page['issues'] + page['image_regions'])):
            raise InspectionError(f"Malformed inspection geometry on page {page['page']}. Rerun inspection.")
    status = 'clean' if all(p['status'] == 'clean' for p in pages) else 'needs_inspection'
    if report.get('status') != status:
        raise InspectionError('Inspection report safety status disagrees with pages.')
    regions = {p['page']: len(p['image_regions']) for p in pages}
    seen = set()
    for entry in ocr:
        if not isinstance(entry, dict) or type(entry.get('page')) is not int or type(entry.get('region')) is not int:
            raise InspectionError('Malformed inspection OCR location.')
        key = entry['page'], entry['region']
        if key in seen or not 0 <= key[1] < regions.get(key[0], 0):
            raise InspectionError('OCR region is outside inspection coverage or duplicated.')
        seen.add(key)
        if entry.get('status') == 'completed_unreviewed':
            stem = f'page-{key[0]}-region-{key[1]}-ocr/candidate'
            if (hashes.get(stem + '.txt') != entry.get('raw_text_sha256')
                    or hashes.get(stem + '.tsv') != entry.get('raw_tsv_sha256')
                    or stem + '.txt' not in hashes or stem + '.tsv' not in hashes
                    or not isinstance(entry.get('words'), list)
                    or not entry['words'] or any(not isinstance(w, dict) or not isinstance(w.get('text'), str)
                                                for w in entry['words'])):
                raise InspectionError('Malformed or unbound OCR text and words.')
    return manifest, report, ocr, digest(raw)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _receipt(ledger: Path, source_sha: str, size: int) -> tuple[dict, bytes]:
    ledger.mkdir(parents=True, exist_ok=True)
    lock = ledger / '.lock'
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        path = ledger / f'{source_sha}.json'
        if path.is_symlink():
            raise InspectionError('Unsafe receipt ledger entry.')
        if not path.exists():
            receipt_id = uuid.uuid4().hex
            timestamp = datetime.now(IST).isoformat(timespec='microseconds')
            staged = ledger / f'.pending-{receipt_id}.json'
            write_json(staged, {'schema': RECEIPT_SCHEMA, 'receipt_id': receipt_id, 'source_sha256': source_sha,
                                'byte_length': size, 'received_at': timestamp, 'internal_version': timestamp})
            os.rename(staged, path)
        raw = path.read_bytes()
        item = json.loads(raw)
        if not isinstance(item, dict):
            raise InspectionError('Malformed receipt. Preserve the ledger and inspect it before retrying.')
        stamp = item.get('received_at')
        parsed = datetime.fromisoformat(stamp) if isinstance(stamp, str) else None
        if (item.get('schema') != RECEIPT_SCHEMA or item.get('source_sha256') != source_sha
                or type(item.get('byte_length')) is not int or item['byte_length'] != size
                or not re.fullmatch(r'[0-9a-f]{32}', str(item.get('receipt_id')))
                or parsed is None or parsed.utcoffset() != IST.utcoffset(None)
                or stamp != parsed.isoformat(timespec='microseconds') or item.get('internal_version') != stamp):
            raise InspectionError('Receipt ledger mismatch. Preserve it and investigate before retrying.')
        for directory in (ledger, ledger.parent, ledger.parent.parent):
            _sync_directory(directory)
        return item, raw
    finally:
        os.close(fd)


def _key(text: str) -> str:
    return ' '.join(text.split()).casefold()


def _date(raw: str) -> str | None:
    try:
        if DATE_ISO.fullmatch(raw):
            return date.fromisoformat(raw).isoformat()
        if match := DATE_NUMERIC.fullmatch(raw):
            day, _, month, year = match.groups()
            day, month = int(day), int(month)
            if day <= 12 and month <= 12 and day != month:
                return None
            if month > 12 and day <= 12:
                day, month = month, day
            return date(int(year), month, day).isoformat()
        if match := DATE_WORDS.fullmatch(raw):
            day, name, year = match.groups()
            months = {name: i for i, month in enumerate(MONTHS, 1) for name in (month, month[:3])}
            return date(int(year), months[name.lower()], int(day)).isoformat()
    except (ValueError, KeyError):
        pass
    return None


def _line_candidates(line: str, previous: str, number: int):
    history = HISTORY.search(line)
    historical = (HISTORY.search(previous) and previous.rstrip().endswith(':')
                  and re.fullmatch(r'\s*(?:UIN\s*[:：-]\s*)?\S+\s*', line, re.I))
    context = 'historical' if historical else 'non_identity' if NON_IDENTITY.search(line) else 'current'
    labels = list(LABEL.finditer(line))
    labelled_uins = set()
    for index, label in enumerate(labels):
        field = label.lastgroup
        anchor = label.start(field)
        limit = labels[index + 1].start() if index + 1 < len(labels) else len(line)
        pipe = line.find('|', label.end(), limit)
        if pipe >= 0:
            limit = pipe
        if index + 1 < len(labels) and limit == labels[index + 1].start():
            # Trim the separator that introduced the next recognized label.
            limit -= 1
        start = label.end()
        while start < limit and line[start].isspace():
            start += 1
        raw = line[start:limit].rstrip()
        end = start + len(raw)
        if not raw:
            continue
        segment_context = context
        prefix = line[:anchor]
        if re.search(r'(?:replaces?|superseded|earlier|old|prior|former|previous)\s*[:：,;–-]\s*$', prefix, re.I):
            segment_context = 'historical'
        if EMBEDDED_LABEL.search(raw):
            yield field, None, start, end, 'ambiguous_label_boundary', 0, 'labelled_value', anchor
            continue
        segment_history = HISTORY.search(raw)
        if field == 'insurer' and segment_history:
            former = raw[segment_history.end():].strip(' ():;,')
            if former:
                left = start + raw.index(former, segment_history.end())
                yield field, former, left, left + len(former), 'historical', 0, 'former_name', left
            raw = raw[:segment_history.start()].rstrip(' (,:;-')
            end = start + len(raw)
        if not raw:
            continue
        value = raw
        if field in DATE_ROLES:
            # Clauses with a short year such as 2.1.10 are outside the date grammar.
            if DATE_ISO.fullmatch(raw) or DATE_NUMERIC.fullmatch(raw) or DATE_WORDS.fullmatch(raw):
                value = _date(raw)
                yield field, value, start, end, segment_context if value else 'date_unresolved', 2, 'labelled_date', anchor
        elif field == 'uin':
            token = re.match(r'[A-Za-z0-9][A-Za-z0-9./_-]{0,63}(?![A-Za-z0-9./_-])', raw, re.ASCII)
            if token and not HISTORY.match(raw):
                value = token[0].rstrip('.')
                labelled_uins.add(start)
                yield field, value, start, start + len(value), segment_context, 2, 'labelled_uin', anchor
        else:
            if field == 'document_type':
                value = TYPE.get(_key(raw))
            legal = field == 'insurer' and LEGAL_ISSUER.fullmatch(raw)
            if field == 'insurer' and not legal and ADDRESS.search(raw):
                segment_context = 'address'
            yield field, value, start, end, segment_context if value else 'unsupported_type', 3 if legal else 2, 'labelled_value', anchor
    for token in UIN_PATTERN.finditer(line):
        if token.start() in labelled_uins:
            continue
        disposition = 'historical' if history and token.start() >= history.start() else context
        if disposition == 'current' and line.strip() != token[0]:
            disposition = 'body_reference'
        yield 'uin', token[0], *token.span(), disposition, 1, 'printed_uin', token.start()
    if title := TITLE.fullmatch(line):
        raw = title['title']
        value = TYPE.get(_key(raw).split(' (cis)')[0])
        yield 'document_type', value, *title.span('title'), context, 2, 'document_title', title.start('title')
    if not labels and number == 1 and context == 'current':
        raw = (line[:history.start()] if history else line).strip(' (,:;-')
        if LEGAL_ISSUER.fullmatch(raw) and re.search(r'\binsurance\b', raw, re.I):
            start = line.index(raw)
            yield 'insurer', raw, start, start + len(raw), context, 1, 'cover_issuer', start
            if history and (former := line[history.end():].strip(' ():;,')):
                start = line.index(former, history.end())
                yield 'insurer', former, start, start + len(former), 'historical', 0, 'former_name', start
        if not history and (match := re.fullmatch(r'\s*(?P<name>[^|:]{3,70}?)\s*[|–—-]\s*Policy Wordings?\s*', line, re.I)):
            yield 'product_name', match['name'], *match.span('name'), context, 1, 'cover_product_title', match.start('name')
            offset = line.lower().rindex('policy wording')
            yield 'document_type', 'policy_wording', offset, len(line.rstrip()), context, 1, 'cover_structure', offset


def _positioned_lines(page) -> list:
    runs = []
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text('rawdict', flags=flags)['blocks']:
        for line in block.get('lines', []):
            if tuple(line['dir']) != (1, 0):
                continue
            text, letters = [], []
            previous = None
            spaced = False
            for char in (c for span in line['spans'] for c in span['chars']):
                if char['c'].isspace():
                    spaced = True
                    continue
                if previous is not None:
                    gap = char['bbox'][0] - previous['bbox'][2]
                    if gap > max(8, .8 * (previous['bbox'][3] - previous['bbox'][1])):
                        runs.append((''.join(text), letters))
                        text, letters = [], []
                    elif spaced:
                        text.append(' ')
                        letters.append(None)
                # The character array and normalized text share indices.
                text.extend(char['c'])
                letters.extend([char] * len(char['c']))
                previous, spaced = char, False
            if text:
                runs.append((''.join(text), letters))
    return runs


def _locate(phrase: str, runs: list, *, whole_run: bool = False) -> list:
    normalized = ' '.join(phrase.split())
    if not normalized:
        return []
    pattern = re.compile(r'(?<!\w)' + re.escape(normalized) + (r'(?!\w)' if normalized[-1].isalnum() else ''))
    locations = []
    for text, letters in runs:
        if whole_run and text != normalized:
            continue
        for match in pattern.finditer(text):
            chars = [c for c in letters[match.start():match.end()] if c is not None]
            locations.append(chars)
    return locations


def _positioned_candidates(runs: list, page: int) -> dict:
    """Only index anchored spans that parse as complete candidates in their own run."""
    candidates = defaultdict(list)
    for text, letters in runs:
        for field, value, _, end, context, _, rule, anchor in _line_candidates(text, '', page):
            if context == 'current' and value is not None:
                candidates[field, rule, text[anchor:end]].append(
                    [char for char in letters[anchor:end] if char is not None])
    return candidates


def _visibility(record: dict, letters: list) -> tuple[str, list, list]:
    bbox = pymupdf.Rect(letters[0]['bbox'])
    for char in letters[1:]:
        bbox |= pymupdf.Rect(char['bbox'])
    box = list(bbox)
    if record['status'] == 'clean':
        return 'clear_page', box, []
    # Page-level incomplete analysis cannot establish a visible local candidate.
    if any(i.get('code') == 'visibility_analysis_incomplete' and not i.get('bbox')
           for i in record['issues']):
        return 'visibility_unresolved', box, []
    observations = [o for o in record['observations'] if str(o.get('text', '')).strip()
                    and pymupdf.Rect(o['bbox']).intersects(bbox)]
    if any(o.get('reasons') or o.get('status') != 'visible' for o in observations):
        return 'visibility_unresolved', box, []
    by_text = defaultdict(list)
    for observation in observations:
        if observation.get('span_id'):
            by_text[observation['text']].append(observation)
    ids, used = [], set()
    last_x = -math.inf
    for char in letters:
        x, y = char['origin']
        hits = []
        for obs in by_text[char['c']]:
            ox, oy = obs['origin']
            distance = math.hypot(ox - x, oy - y)
            if (distance <= .75 and ox >= last_x - .1 and obs['span_id'] not in used
                    and pymupdf.Rect(obs['bbox']).intersects(pymupdf.Rect(char['bbox']))):
                hits.append((distance, obs))
        hits.sort(key=lambda entry: entry[0])
        if not hits or (len(hits) > 1 and hits[1][0] - hits[0][0] < .1):
            return 'visibility_unresolved', box, []
        chosen = hits[0][1]
        ids.append(chosen['span_id'])
        used.add(chosen['span_id'])
        last_x = chosen['origin'][0]
    return 'mapped_visible', box, ids


def _stacked_cover_candidates(text: str, positioned: list, record: dict, reference: dict, channel: str):
    """Find a product heading immediately above a centered cover document title."""
    if not _box(record.get('page_rect')):
        return
    left, top, right, bottom = record['page_rect']
    width, height = right - left, bottom - top
    mid = (left + right) / 2
    # A blank line between headings is harmless, but a nonempty intervening line
    # breaks the association. Preserve the original offsets for both lines.
    lines = list(re.finditer(r'(?m)^([^\S\r\n]*)(\S[^\r\n]*)', text))
    for upper, lower in zip(lines, lines[1:]):
        name, heading = upper[2].rstrip(), lower[2].rstrip()
        title = TITLE.fullmatch(heading)
        if not title or TYPE.get(_key(title['title']).split(' (cis)')[0]) not in {
                'policy_wording', 'customer_information_sheet'}:
            continue
        if (not name.isupper() or not 2 <= len(name.split()) <= 8 or len(name) > 70
                or not re.fullmatch(r"[\w][\w .&+'’()-]+", name)
                or TITLE.fullmatch(name) or LEGAL_ISSUER.fullmatch(name)
                or re.search(r'\b(?:SECTION|CHAPTER|ANNEXURE|APPENDIX|DISCLAIMER|SCHEDULE)\b', name)):
            continue
        for name_chars in _locate(name, positioned, whole_run=True):
            name_state, name_box, name_ids = _visibility(record, name_chars)
            for heading_chars in _locate(heading, positioned, whole_run=True):
                heading_state, heading_box, heading_ids = _visibility(record, heading_chars)
                nx, hx = (name_box[0] + name_box[2]) / 2, (heading_box[0] + heading_box[2]) / 2
                nh, hh = name_box[3] - name_box[1], heading_box[3] - heading_box[1]
                gap = heading_box[1] - name_box[3]
                if (heading_box[3] > top + height * .25 or not -.2 * hh <= gap <= 1.6 * hh
                        or not .8 * hh <= nh <= 2.5 * hh or abs(nx - hx) > width * .035
                        or abs(hx - mid) > width * .12):
                    continue
                visible = {'clear_page', 'mapped_visible'}
                state = name_state if name_state in visible and heading_state in visible else 'visibility_unresolved'
                start, title_start = upper.start(2), lower.start(2)
                evidence = dict(reference, page=1, channel=channel, offsets=[start, start + len(name)],
                                anchor_offsets=[start, start + len(name)], page_line_bbox=name_box,
                                heading_offsets=[title_start, title_start + len(heading)], heading_bbox=heading_box)
                if state == 'mapped_visible':
                    evidence['visible_glyph_span_ids'] = name_ids
                    evidence['heading_visible_glyph_span_ids'] = heading_ids
                yield {'value': name, 'text': name, 'context': 'current', 'rule': 'stacked_cover_product_title',
                       'priority': 1, 'visibility': state, 'issues': [] if state in visible else [state],
                       'normalization_key': _key(name), 'evidence': evidence}


def _collect(text: str, number: int, channel: str, reference: dict, positioned: list, record: dict,
             fields: dict, words: list | None = None) -> None:
    field_locations = _positioned_candidates(positioned, number)
    offset = 0
    previous = ''
    for original in text.splitlines(keepends=True):
        line = original.rstrip('\r\n')
        for field, value, begin, end, context, priority, rule, anchor in _line_candidates(line, previous, number):
            if channel == 'ocr':
                locations = [('ocr_unreviewed', [], [])]
            else:
                phrase = line[anchor:end]
                if context == 'current' and value is not None:
                    matches = field_locations.get((field, rule, ' '.join(phrase.split())), ())
                else:
                    # Non-resolving observations can retain a substring locator.
                    matches = _locate(phrase, positioned)
                locations = [_visibility(record, chars) for chars in matches]
                if not locations:
                    locations = [('layout_unresolved', [], [])]
            for state, bbox, glyphs in locations:
                issues = [] if state in {'clear_page', 'mapped_visible'} else [state]
                if field == 'uin' and value and not UIN_PATTERN.fullmatch(value):
                    issues.append('format_unverified')
                evidence = dict(reference, page=number, channel=channel, offsets=[offset + begin, offset + end],
                                anchor_offsets=[offset + anchor, offset + end])
                if bbox:
                    evidence['page_line_bbox'] = bbox
                if glyphs:
                    evidence['visible_glyph_span_ids'] = glyphs
                if words:
                    sought = line[begin:end].split()
                    matches = [i for i in range(len(words) - len(sought) + 1)
                               if [w['text'] for w in words[i:i + len(sought)]] == sought]
                    if len(matches) == 1:
                        evidence['word_indices'] = list(range(matches[0], matches[0] + len(sought)))
                fields[field].append({'value': value, 'text': line[begin:end], 'context': context, 'rule': rule,
                                      'priority': priority, 'visibility': state, 'issues': issues, 'evidence': evidence,
                                      'normalization_key': _key(value) if value is not None else None})
        if line.strip():
            previous = line
        offset += len(original)
    if number == 1 and channel != 'ocr':
        for candidate in _stacked_cover_candidates(text, positioned, record, reference, channel):
            fields['product_name'].append(candidate)


def _resolve(candidates: list, coverage: list) -> dict:
    eligible = [c for c in candidates if c['context'] == 'current' and c['value'] is not None
                and c['visibility'] in {'clear_page', 'mapped_visible'}]
    priority = max((c['priority'] for c in eligible), default=0)
    winners = [c for c in eligible if c['priority'] == priority]
    keys = {c['normalization_key'] for c in winners}
    issues = sorted({i for c in candidates for i in c['issues']}
                    | {c['context'] for c in candidates if c['context'] != 'current'})
    if any(c['normalization_key'] not in keys for c in eligible if c['priority'] < priority):
        issues.append('lower_priority_disagreement')
    if not winners:
        status, value, reason = 'missing', None, 'no_resolvable_candidate'
    elif len(keys) > 1:
        status, value, reason = 'conflicting', None, 'incompatible_candidates_at_winning_priority'
    else:
        status, value, reason = ('explicit' if priority >= 2 or winners[0]['rule'] == 'printed_uin' else 'inferred',
                                 winners[0]['value'], winners[0]['rule'])
    return {'status': status, 'value': value, 'origin': 'document', 'reason': reason, 'issues': issues + coverage,
            'candidates': candidates, 'evidence': [c['evidence'] for c in winners]}


def _fields(doc, run: Path, manifest: dict, report: dict, ocr: list) -> tuple[dict, dict]:
    candidates = defaultdict(list)
    failed = []
    examined = set()
    hashes = manifest['artifacts']
    for record in report['pages']:
        number = record['page']
        examined.add(number)
        try:
            positioned = _positioned_lines(doc[number - 1])
        except (RuntimeError, ValueError):
            failed.append(number)
            positioned = []
        if not all(isinstance(record.get(k), str) for k in ('native_text', 'poppler_text')):
            failed.append(number)
        for channel, key in (('native', 'native_text'), ('poppler', 'poppler_text')):
            if isinstance(record.get(key), str):
                _collect(record[key], number, channel, {'artifact': 'pages.json', 'sha256': hashes['pages.json'],
                                                        'text_field': key}, positioned, record, candidates)
    completed_ocr = set()
    for item in ocr:
        if item.get('status') != 'completed_unreviewed':
            continue
        number, region = item['page'], item['region']
        artifact = f'page-{number}-region-{region}-ocr/candidate.txt'
        raw = (run / artifact).read_bytes()
        if digest(raw) != hashes[artifact]:
            raise InspectionError('OCR input changed during metadata extraction.')
        reference = {'artifact': artifact, 'sha256': hashes[artifact], 'region': region,
                     'region_bbox': item.get('bbox'), 'review_state': 'unreviewed',
                     'engine': {k: item.get(k) for k in ('version', 'model_sha256', 'executable_sha256')}}
        _collect(raw.decode('utf-8'), number, 'ocr', reference, [], {}, candidates, item['words'])
        completed_ocr.add((number, region))
    skipped = sorted(set(range(1, len(doc) + 1)) - examined)
    unavailable = sorted(set(failed) | set(skipped))
    images = [{'page': p['page'], 'region': index, 'role': region.get('role')}
              for p in report['pages'] for index, region in enumerate(p['image_regions'])
              if region.get('role') not in {'decorative_logo', 'decorative_watermark', 'nonvisible_image'}
              and (p['page'], index) not in completed_ocr]
    limitations = ([{'code': 'not_all_pages_examined', 'pages': unavailable}] if unavailable else [])
    if images:
        limitations.append({'code': 'image_regions_not_examined_by_ocr', 'regions': images})
    fields = {name: _resolve(candidates[name], limitations) for name in FIELDS}
    roles = {name: _resolve(candidates[name], limitations) for name in DATE_ROLES}
    statuses = {item['status'] for item in roles.values()}
    dates = {name: item['value'] for name, item in roles.items() if item['value'] is not None}
    fields['document_dates'] = {
        'value': dates or None, 'status': 'conflicting' if 'conflicting' in statuses else 'explicit' if dates else 'missing',
        'origin': 'document', 'reason': 'resolved_by_date_role', 'issues': limitations, 'roles': roles,
        'candidates': [dict(c, date_role=name) for name, item in roles.items() for c in item['candidates']],
        'evidence': [e for item in roles.values() for e in item['evidence']],
    }
    return fields, {'skipped_pages': skipped, 'failed_text_pages': sorted(set(failed)), 'unexamined_images': images}


def _generated(value, reason: str, reference: dict) -> dict:
    return {'value': value, 'status': 'generated', 'origin': 'system', 'reason': reason,
            'issues': [], 'candidates': [], 'evidence': [reference]}


def _verify_metadata_artifacts(run: Path) -> tuple[dict, str]:
    failure = run / 'failure.json'
    if failure.exists() or failure.is_symlink():
        raise InspectionError('Metadata publication failed. Preserve this run and use a fresh output.')
    try:
        manifest_raw = (run / 'manifest.json').read_bytes()
        manifest = json.loads(manifest_raw)
        names = {'receipt.json', 'metadata.json', 'summary.json'}
        if (not isinstance(manifest, dict) or manifest.get('schema') != METADATA_SCHEMA
                or manifest.get('completion') != 'complete'
                or manifest.get('execution_status') not in ('complete', 'partial')
                or not isinstance(manifest.get('artifacts'), dict) or manifest['artifacts'].keys() != names
                or manifest.get('receipt_sha256') != manifest['artifacts']['receipt.json']):
            raise InspectionError('Invalid metadata publication manifest.')
        artifacts = {}
        for name in sorted(names):
            path = run / name
            if path.is_symlink():
                raise InspectionError('Metadata artifact must be a regular file in its run.')
            raw = path.read_bytes()
            if digest(raw) != manifest['artifacts'][name]:
                raise InspectionError('Metadata artifact hash mismatch.')
            artifacts[name] = json.loads(raw)
        receipt, metadata, summary = (artifacts[name] for name in ('receipt.json', 'metadata.json', 'summary.json'))
        if (not all(isinstance(item, dict) for item in (receipt, metadata, summary))
                or receipt.get('schema') != RECEIPT_SCHEMA or receipt.get('source_sha256') != manifest.get('source_sha256')
                or metadata.get('schema') != METADATA_SCHEMA or metadata.get('rules') != manifest.get('rules')
                or metadata.get('execution_status') != manifest['execution_status']
                or summary.get('execution_status') != manifest['execution_status']):
            raise InspectionError('Metadata publication artifacts disagree with the manifest.')
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InspectionError('Incomplete or unreadable metadata publication.') from exc
    if failure.exists() or failure.is_symlink():
        raise InspectionError('Metadata publication failed. Preserve this run and use a fresh output.')
    return manifest, digest(manifest_raw)


def verify_metadata_run(run: Path) -> dict:
    """Verify committed publication and artifact linkage. This confers no evidence approval."""
    manifest, manifest_sha = _verify_metadata_artifacts(run)
    marker = run / 'published.json'
    try:
        if marker.is_symlink() or not marker.is_file():
            raise InspectionError('Metadata publication is uncommitted. Use a fresh output directory.')
        commit = json.loads(marker.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InspectionError('Unreadable metadata publication marker.') from exc
    if commit != {'manifest_sha256': manifest_sha}:
        raise InspectionError('Metadata publication marker does not match the manifest.')
    failure = run / 'failure.json'
    if failure.exists() or failure.is_symlink():
        raise InspectionError('Metadata publication failed. Preserve this run and use a fresh output.')
    return manifest


def extract_metadata(source: Path, inspection_run: Path, output: Path) -> dict:
    source, run = source.resolve(), inspection_run.resolve()
    output = contained_output(output)
    store = ROOT / 'outputs' / 'metadata'
    if not output.is_relative_to(store) or output == store:
        raise InspectionError('Choose a fresh output directory under outputs/metadata/.')
    ledger = contained_output(store / 'receipts')
    if (ledger != store / 'receipts' or ledger.is_relative_to(run)
            or run.is_relative_to(ledger) or source.is_relative_to(ledger)):
        raise InspectionError('Receipt ledger must use its fixed local directory.')
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in (source, run, ledger)):
        raise InspectionError('Choose a fresh output separate from source, inspection and receipt ledger.')
    if output.exists():
        raise InspectionError('Output already exists. Choose a fresh metadata run directory.')
    if not source.is_file() or source.stat().st_size > MAX_SOURCE_BYTES:
        raise InspectionError('Expected a readable PDF of at most 100 MB.')
    with source.open('rb') as handle:
        raw = handle.read(MAX_SOURCE_BYTES + 1)
    if not raw.startswith(b'%PDF-') or len(raw) > MAX_SOURCE_BYTES:
        raise InspectionError('Expected a readable PDF of at most 100 MB.')
    sha = digest(raw)
    with pymupdf.open(stream=raw, filetype='pdf') as doc:
        if doc.is_encrypted or not len(doc):
            raise InspectionError('Supply an authorized, readable and nonempty PDF.')
        manifest, report, ocr, inspection_sha = _read_inspection(run, sha, len(raw), len(doc))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir(exist_ok=False)
        try:
            receipt, receipt_raw = _receipt(ledger, sha, len(raw))
            fields, coverage = _fields(doc, run, manifest, report, ocr)
            receipt_sha = digest(receipt_raw)
            provenance = {'source_sha256': sha, 'byte_length': len(raw), 'page_count': len(doc),
                          'inspection_run': str(run), 'inspection_manifest_sha256': inspection_sha,
                          'inspection_schema': manifest['schema'], 'inspection_status': manifest['status'],
                          'inspection_policy': manifest['policy'], 'inspection_producer': manifest['code_identity'],
                          'inspection_tools': manifest['tools']}
            fields['source_provenance'] = _generated(provenance, 'source_and_inspection_hashes',
                                                     {'inspection_manifest_sha256': inspection_sha})
            fields['internal_version'] = _generated(receipt['internal_version'], 'first_registration_ist',
                                                     {'artifact': 'receipt.json', 'sha256': receipt_sha})
            state = 'partial' if coverage['skipped_pages'] or coverage['failed_text_pages'] else 'complete'
            summary = {'execution_status': state, 'field_counts': dict(Counter(f['status'] for f in fields.values())),
                       'coverage': coverage, 'inspection_status': report['status'], 'output': str(output)}
            if state == 'partial':
                summary['recovery'] = 'Run inspection for all affected pages, then use a fresh metadata output.'
            write_bytes(output / 'receipt.json', receipt_raw)
            write_json(output / 'metadata.json', {'schema': METADATA_SCHEMA, 'rules': RULES, 'fields': fields,
                                                 'execution_status': state, 'coverage': coverage})
            write_json(output / 'summary.json', summary)
            if (file_digest(Path(__file__)) != LOADED_SHA256 or file_digest(source) != sha
                    or file_digest(run / 'manifest.json') != inspection_sha
                    or (run / 'failure.json').exists()
                    or any(file_digest(run / name) != expected for name, expected in manifest['artifacts'].items())):
                raise InspectionError('Source or inspection artifacts changed. Retry with stable inputs.')
            finish(output, {'schema': METADATA_SCHEMA, 'rules': RULES, 'execution_status': state,
                            'source_sha256': sha, 'receipt_sha256': receipt_sha,
                            'inspection_manifest_sha256': inspection_sha,
                            'producer': {'metadata.py': LOADED_SHA256,
                                         'inspection_artifacts.py': file_digest(Path(__file__).with_name('inspection_artifacts.py'))},
                            'geometry_backend': {'version': pymupdf.VersionBind,
                                                 'package_sha256': file_digest(Path(pymupdf.__file__)),
                                                 'native_sha256': file_digest(Path(pymupdf.mupdf._mupdf.__file__))}})
            # finish() has synced the manifest and its directories. Commit only
            # after verifying the artifacts. Rename is the final publication step.
            _, manifest_sha = _verify_metadata_artifacts(output)
            pending = output / 'published.pending.json'
            write_json(pending, {'manifest_sha256': manifest_sha})
            os.rename(pending, output / 'published.json')
        except Exception as exc:
            try:
                write_json(output / 'failure.json', {'completion': 'failed', 'reason': str(exc)[:500],
                                                     'recovery': 'Keep this output and retry in a fresh metadata run.'})
                _sync_directory(output)
            except OSError as marker_error:
                # Preserve the original failure, while making marker write errors visible.
                if not (output / 'failure.json').exists():
                    raise InspectionError(f'Metadata failed and could not mark its output: {marker_error}') from exc
            raise
    return summary
