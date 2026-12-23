"""Verify line-break-only differences against independently positioned words."""
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import re
from xml.etree import ElementTree


LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LAYOUT_POLICY = {
    'method': 'ordered_words_at_matching_positions',
    'box_tolerance_pt': 1,
    'max_words': 5000,
    'max_same_token': 128,
    'max_bbox_bytes': 4_000_000,
    'allowed_split_tokens': r'(?:[0-9]+(?:st|nd|rd|th)|\([A-Za-z]\))',
}
XHTML = '{http://www.w3.org/1999/xhtml}'
COORDS = ('xMin', 'yMin', 'xMax', 'yMax')


def line_break_tokens(text, *, poppler=False):
    if poppler:
        text = text.removesuffix('\f')
    text = text.replace('\r\n', '\n')
    tokens = re.findall(r'[^ \t\n]+', text)
    if any(not char.isprintable() for token in tokens for char in token):
        return None
    return tokens


def positioned_poppler_words(raw, page_rect):
    if len(raw) > LAYOUT_POLICY['max_bbox_bytes'] or b'<!ENTITY' in raw:
        return None
    root = ElementTree.fromstring(raw)
    pages = root.findall(f'./{XHTML}body/{XHTML}doc/{XHTML}page')
    if len(pages) != 1:
        return None
    page = pages[0]
    if any(abs(float(page.attrib[key]) - actual) > .01 or not math.isfinite(float(page.attrib[key]))
           for key, actual in (('width', page_rect.width), ('height', page_rect.height))):
        return None
    return [(word.text or '', tuple(float(word.attrib[key]) for key in COORDS))
            for word in page.iter(f'{XHTML}word')]


def matching_positions(native, poppler):
    tolerance = LAYOUT_POLICY['box_tolerance_pt']
    if not 0 < len(native) <= len(poppler) <= LAYOUT_POLICY['max_words']:
        return None
    for _, (x0, y0, x1, y1) in native + poppler:
        if not all(map(math.isfinite, (x0, y0, x1, y1))) or x0 >= x1 or y0 >= y1:
            return None
    by_word = defaultdict(list)
    for index, (text, box) in enumerate(native):
        by_word[text].append((index, box))
        if len(by_word[text]) > LAYOUT_POLICY['max_same_token']:
            return None

    def candidates(text, box):
        return [i for i, ref in by_word.get(text, ())
                if max(abs(a - b) for a, b in zip(box, ref)) <= tolerance]

    matched = set()
    splits = 0
    index = 0
    while index < len(poppler):
        text, box = poppler[index]
        matches = candidates(text, box)
        split_matches = []
        if index + 1 < len(poppler):
            following, next_box = poppler[index + 1]
            joined = text + following
            if (re.fullmatch(LAYOUT_POLICY['allowed_split_tokens'], joined)
                    and abs(next_box[0] - box[2]) <= tolerance
                    and max(box[1], next_box[1]) < min(box[3], next_box[3])):
                union = (box[0], min(box[1], next_box[1]),
                         next_box[2], max(box[3], next_box[3]))
                split_matches = candidates(joined, union)
        options = matches + split_matches
        if len(options) != 1 or options[0] in matched:
            return None
        matched.add(options[0])
        splits += bool(split_matches)
        index += 2 if split_matches else 1
    if len(matched) != len(native):
        return None
    return {'method': LAYOUT_POLICY['method'], 'words': len(native), 'split_words': splits}


def line_break_evidence(page, native_text, layout_text, read_bbox):
    tokens = line_break_tokens(native_text)
    if (read_bbox is None or not tokens or tokens != line_break_tokens(layout_text, poppler=True)
            or len(tokens) > LAYOUT_POLICY['max_words']
            or page.rotation or page.cropbox != page.mediabox or page.rect.tl != (0, 0)):
        return None
    native = [(word[4], tuple(word[:4])) for word in page.get_text('words', sort=True)]
    if tokens != [word for word, _ in native]:
        return None
    try:
        poppler = positioned_poppler_words(read_bbox(), page.rect)
    except (ElementTree.ParseError, KeyError, ValueError):
        return None
    return matching_positions(native, poppler) if poppler else None
