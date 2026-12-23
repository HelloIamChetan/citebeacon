"""Native inspection quote attribution on the pinned PDF backend."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import pymupdf
from pymupdf.utils import get_sorted_text


class GeometryError(ValueError):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


@dataclass(frozen=True)
class Character:
    text: str
    origin: tuple
    box: tuple
    line: tuple
    cardinal: bool


class _PositionedWords:
    """Carry word positions through the pinned sorter's layout serialization."""

    def __init__(self, page, words):
        self.parent = page
        self._words = words

    def extractWORDS(self, delimiters):
        return self._words.copy()


def _character_words(textpage):
    lines = {}
    for block in textpage.extractRAWDICT()['blocks']:
        for n, line in enumerate(block.get('lines', [])):
            key = (block['number'], n)
            chars = [Character(c['c'], tuple(c['origin']), tuple(c['bbox']), key,
                               tuple(line['dir']) in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                     for span in line['spans'] for c in span['chars']]
            lines[key] = ''.join(c.text for c in chars), chars
    for word in textpage.extractWORDS():
        text, block, line = word[4:7]
        char_line, chars = lines.get((block, line), ('', []))
        offset = char_line.find(text) if text else -1
        candidates = []
        while offset >= 0:
            group = chars[offset:offset + len(text)]
            union = pymupdf.EMPTY_RECT()
            for c in group:
                union |= pymupdf.Rect(c.box)
            if max(abs(a - b) for a, b in zip(word[:4], union)) <= 0.01:
                candidates.append(group)
            offset = char_line.find(text, offset + 1)
        if len(candidates) != 1:
            raise GeometryError('unresolved', 'Native word could not be mapped uniquely to character records.')
        yield word, candidates[0]


def positioned_characters(page, bound_text):
    """Return one positioned character or separator for each bound text offset."""
    textpage = page.get_textpage(flags=pymupdf.TEXTFLAGS_TEXT)
    records, words = [], []
    for word, group in _character_words(textpage):
        if len(records) + len(group) > 0x100000:
            raise GeometryError('unresolved', 'Native character mapping exceeds the supported page size.')
        marker = ''.join(chr(0x10000 + n) for n in range(len(records), len(records) + len(group)))
        records.extend(group)
        words.append((*word[:4], marker, *word[5:]))
    encoded = get_sorted_text(page, textpage=_PositionedWords(page, words))
    chars, used = [], set()
    for mark in encoded:
        index = ord(mark) - 0x10000
        if 0 <= index < len(records) and index not in used:
            chars.append(records[index])
            used.add(index)
        elif mark in ' \n':
            chars.append(None)
        else:
            raise GeometryError('unresolved', 'Native layout did not preserve position markers.')
    decoded = ''.join(c.text if c else mark for c, mark in zip(chars, encoded))
    if len(used) != len(records) or decoded != bound_text:
        raise GeometryError('unresolved', 'Positioned serialization differs from the bound native text.')
    return chars


def _inside(inner, outer, tolerance=0):
    return (inner[0] >= outer[0] - tolerance and inner[1] >= outer[1] - tolerance
            and inner[2] <= outer[2] + tolerance and inner[3] <= outer[3] + tolerance)


def transform_box(box, matrix):
    points = [pymupdf.Point(x, y) * matrix for x in (box[0], box[2]) for y in (box[1], box[3])]
    return [min(p.x for p in points), min(p.y for p in points),
            max(p.x for p in points), max(p.y for p in points)]


class NativePage:
    def __init__(self, page, record):
        expected = (list(page.rect), page.rotation, list(page.cropbox), list(page.mediabox))
        actual = tuple(record.get(k) for k in ('page_rect', 'rotation', 'cropbox', 'mediabox'))
        if actual != expected:
            raise GeometryError('page_only', 'Inspection and PDF page frames could not be reconciled.')
        self.rotation = page.rotation_matrix
        inverse = page.derotation_matrix
        self.extent = transform_box(page.rect, inverse)
        self.frame = {'version': 'crop-local-1', 'extent': self.extent, 'cropbox': expected[2],
                      'mediabox': expected[3], 'rotation': page.rotation,
                      'unit_scale': page.rect.width / (page.cropbox.height if page.rotation % 180 else page.cropbox.width)}
        self.characters = positioned_characters(page, record['native_text'])
        self.observations = []
        self.by_origin = defaultdict(list)
        seen = set()
        for obs in record['observations']:
            key = obs.get('event'), obs.get('glyph')
            if (any(type(v) is not int for v in key) or key in seen
                    or not isinstance(obs.get('text'), str) or not isinstance(obs.get('span_id'), str)):
                raise GeometryError('unresolved', 'Inspection glyph identities are malformed or duplicated.')
            seen.add(key)
            origin = pymupdf.Point(*obs['origin']) * inverse
            box = transform_box(obs['bbox'], inverse)
            index = len(self.observations)
            self.observations.append({**obs, 'origin': list(origin), 'bbox': box})
            self.by_origin[obs['text'], math.floor(origin.x), math.floor(origin.y)].append(index)
        # A glyph counted at two page offsets cannot identify either occurrence,
        # even when a request selects only one of them.
        self.matches = [self._glyph_candidates(char) for char in self.characters]
        self.candidate_offsets = Counter(index for candidates in self.matches for index in candidates)

    def _glyph_candidates(self, char):
        if char is None or char.text.isspace():
            return ()
        x, y = char.origin
        char_box = pymupdf.Rect(char.box)
        candidates = []
        for ix in range(math.floor(x - .5), math.floor(x + .5) + 1):
            for iy in range(math.floor(y - .5), math.floor(y + .5) + 1):
                for index in self.by_origin.get((char.text, ix, iy), ()):
                    obs = self.observations[index]
                    ox, oy = obs['origin']
                    if (abs(x - ox) <= .5 and abs(y - oy) <= .5
                            and not (char_box & pymupdf.Rect(obs['bbox'])).is_empty):
                        candidates.append(index)
        return tuple(candidates)

    def locate(self, start, end):
        result = []
        last_by_line_event = {}
        for offset in range(start, end):
            c = self.characters[offset]
            if c is None or c.text.isspace():
                continue
            if not c.cardinal or len(c.text) != 1:
                raise GeometryError('unresolved', 'Selected native character has unsupported direction or mapping.')
            candidates = self.matches[offset]
            if not candidates:
                raise GeometryError('unresolved', 'A selected character has no matching inspection glyph.')
            if len(candidates) != 1 or self.candidate_offsets[candidates[0]] != 1:
                raise GeometryError('ambiguous', 'Selected characters do not have unique inspection glyphs.')
            index = candidates[0]
            obs = self.observations[index]
            event = (c.line, obs['event'])
            if obs['glyph'] <= last_by_line_event.get(event, -1):
                raise GeometryError('unresolved', 'Selected glyph order disagrees with native character order.')
            if not _inside(obs['bbox'], self.extent):
                raise GeometryError('unresolved', 'A selected glyph lies outside the page crop.')
            last_by_line_event[event] = obs['glyph']
            result.append(obs)
        if not result:
            raise GeometryError('unresolved', 'Selection has no attributable glyphs.')
        return result

    def rematch(self, old_boxes, old_quote):
        """Find a unique current selection using only the historic page and boxes."""
        positions = [i for i, c in enumerate(self.characters) if c and not c.text.isspace()]
        candidates = []
        leading = len(old_quote) - len(old_quote.lstrip())
        trailing = len(old_quote) - len(old_quote.rstrip())
        for index, start in enumerate(positions):
            if (pymupdf.Rect(self.characters[start].box) & pymupdf.Rect(old_boxes[0])).is_empty:
                continue
            after = index + len(old_boxes) - 1
            if after >= len(positions):
                break
            end = positions[after] + 1
            try:
                observed = self.locate(start, end)
            except GeometryError:
                continue
            if any(max(abs(a - b) for a, b in zip(g['bbox'], old)) > .5
                   for g, old in zip(observed, old_boxes)):
                continue
            low, high = start - leading, end + trailing
            if (low < 0 or high > len(self.characters)
                    or any(c and not c.text.isspace() for c in self.characters[low:start] + self.characters[end:high])):
                continue
            candidates.append([low, high])
            if len(candidates) > 1:
                break
        if len(candidates) != 1:
            raise GeometryError('unresolved', 'Historical boxes do not identify a unique current selection.')
        return candidates[0]
