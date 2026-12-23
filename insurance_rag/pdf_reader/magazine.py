"""Match independent print lines, keeping an evidence boundary at every omission."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
import unicodedata
from xml.etree import ElementTree

import pymupdf as pdf

from ..extractor_layout import XHTML, positioned_poppler_words
from .layout import Skip, Unsafe, disclosure, editorial, mapped, partition


def expand(text):
    return "".join(unicodedata.normalize("NFKD", c) if "\ufb00" <= c <= "\ufb06"
                   else " " if c.isspace() else c for c in text)


@dataclass
class Line:
    block: int
    index: int
    words: list
    box: pdf.Rect
    horizontal: bool = True

    @property
    def text(self):
        return " ".join(t for t, _ in self.words)


def make_line(block, index, words):
    rect = pdf.Rect()
    for _, box in words:
        rect |= pdf.Rect(box)
    return Line(block, index, words, rect)


def views(page, bbox):
    # Neither extractor's page-wide serialization defines reading order.
    native = defaultdict(list)
    # Unmapped character IDs are font indices, not Unicode. A guessed
    # character can be printable (including a plausible letter or digit).
    flags = pdf.TEXTFLAGS_WORDS & ~pdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
    textpage = page.get_textpage(flags=flags)
    for x, y, r, b, text, block, line, _ in textpage.extractWORDS():
        native[block, line].append((expand(text), (x, y, r, b)))
    primary = [make_line(*key, words) for key, words in native.items()]
    directions = {(block["number"], i): line["dir"]
                  for block in textpage.extractDICT()["blocks"]
                  for i, line in enumerate(block.get("lines", []))}
    for row in primary:
        direction = directions.get((row.block, row.index))
        row.horizontal = bool(direction and direction[0] > .9999 and abs(direction[1]) < .001)
    # Check size, entities, page count and frame before walking the same XML.
    bbox = re.sub(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]", b"&#xfffd;", bbox)
    peers = positioned_poppler_words(bbox, page.mediabox)
    if peers is None:
        raise Skip("Unsupported word frame")
    crop = page.cropbox
    other = []
    cursor = 0
    for i, node in enumerate(ElementTree.fromstring(bbox).iter(XHTML+"line")):
        words = []
        for _ in node.iter(XHTML+"word"):
            text, box = peers[cursor]
            cursor += 1
            if pdf.Rect(box).intersects(crop):
                words.append((expand(text), tuple((pdf.Rect(box) & crop) -
                              (crop.x0, crop.y0, crop.x0, crop.y0))))
        if words:
            other.append(make_line(i, 0, words))
    if cursor != len(peers):
        raise Skip("Incomplete line mapping")
    for line in primary + other:
        for text, box in line.words:
            if not text or not all(map(math.isfinite, box)) or pdf.Rect(box).is_empty:
                raise Skip("Unsupported word coordinates or text")
    return primary, other


CALL = re.compile(r"^(?:subscribe (?:now|today|at)|order now|buy now|scan to (?:subscribe|order))\b")


def promotions(lines, page):
    rows = [(" ".join(line.text.casefold().split()), line) for line in lines]
    all_text = " ".join(t for t, _ in rows)
    if (any(t.startswith("mutual fund investments are subject") for t, _ in rows)
            and ("scheme related documents" in all_text or "riskometer" in all_text)):
        raise Skip("Advertisement only")
    return [line for t, line in rows if CALL.match(t) and line.box.y0 < page.height*.95]


def panel(rect, views, leads):
    """Find a common outer gutter before a CTA panel, never cut through copy."""
    flat = [line for lines in views for line in lines if rect.height*.05 < line.box.y0 < rect.height*.95]
    candidates = []
    for axis in (0, 1):
        extent = rect[axis+2]
        low = min(line.box[axis] for line in leads)
        if low < extent*.48:
            continue
        # A footer cannot prevent the side panel cut. A small running head
        # may stay on the editorial side but must not cross the gutter.
        right = 0
        gaps = []
        for line in sorted(flat, key=lambda line: line.box[axis]):
            start = line.box[axis]
            if start > low:
                break
            if start-right >= 6 and right and (start+right)/2 >= extent*.35:
                gaps.append((start-right, (right+start)/2))
            right = max(right, line.box[axis+2])
        if not gaps:
            continue
        width, cut = max(gaps)
        frame = pdf.Rect(rect)
        frame[axis] = cut
        parts = [[l for l in rows if frame.contains(l.box) and l.box.y0 < rect.height*.95]
                 for rows in views]
        if min(map(len, parts)) < 2:
            continue
        # Token splitting inside discarded copy can differ. Verify the
        # panel membership against positioned glyph runs on both sides.
        if any(not any(peer.box.intersects(line.box) for peer in parts[1-i])
               for i, part in enumerate(parts) for line in part):
            continue
        candidates.append((width, frame))
    if not candidates or (len(candidates) == 2 and candidates[0][0] == candidates[1][0]):
        raise Skip("Advertisement without a clear boundary")
    return max(candidates, key=lambda pair: pair[0])[1]


def words(lines):
    return [word for line in lines for word in line.words]


def filter_promotions(rect, views, excluded):
    leads = [promotions(lines, rect) for lines in views]
    if not any(leads):
        return views
    if not all(leads):
        raise Skip("Extractors disagree on advertisement boundaries")
    box = panel(rect, views, leads[0]+leads[1])
    excluded.append(["advertisement", list(box)])
    return [[line for line in lines if line.box.y0 >= rect.height*.95 or not box.contains(line.box)]
            for lines in views]


def paired(line, index):
    """Return Poppler vertical position only for a complete matching line."""
    seen = []
    right = -math.inf
    for word, box in line.words:
        if not word.isprintable() or "\ufffd" in word or box[0] < right-1 or (seen and box[0]-right >= 14):
            return None
        options = [(i, j, other) for i, j, other in index.get(word, ())
                   if abs(other[0]-box[0]) <= 1 and abs(other[2]-box[2]) <= 1
                   and min(other[3], box[3]) > max(other[1], box[1])]
        if len(options) != 1:
            return None
        i, j, peer = options[0]
        if seen and (i != seen[-1][0] or j != seen[-1][1]+1 or peer[0] < seen[-1][2][2]-1):
            return None
        seen.append((i, j, peer))
        right = box[2]
    return min(other[1] for _, _, other in seen)


def prose(line):
    return len(re.findall(r"[A-Za-z]{2,}", line.text)) >= 3


def continues(prev, line, y, previous_y):
    a, b = prev.box, line.box
    return (prev.block == line.block and prev.index+1 == line.index
            and prose(prev) and prose(line) and previous_y < y
            and abs(a.x0-b.x0) <= a.height and .75 <= b.height/a.height <= 1.35
            and .5*a.height < b.y0-a.y0 < 1.9*a.height)


def runs(primary, other, rect, excluded):
    by_text = defaultdict(list)
    for i, row in enumerate(other):
        for j, (word, box) in enumerate(row.words):
            by_text[word].append((i, j, box))
    fragments = []
    prev = None
    for line in primary:
        y = paired(line, by_text)
        if (not line.horizontal or y is None or line.box.y0 >= rect.height*.95
                or not re.search("[a-zA-Z]{2}", line.text)):
            excluded.append(["line", list(line.box)])
            prev = None
            continue
        if prev and continues(prev, line, y, previous_y):
            fragments[-1].append(line)
        else:
            fragments.append([line])
        prev, previous_y = line, y
    if not fragments:
        raise Skip("No verified article text")
    if len(fragments) > 2000:
        raise Skip("Too many text regions")
    # Distinct blocks stay independent even if a heading spans several columns.
    regions, parts, cursor = [], [], 0
    for group in fragments:
        value = "\n".join(l.text for l in group)
        regions.append([cursor, cursor+len(value)])
        parts.append(value)
        cursor += len(value)+1
    return "\n".join(parts), regions


def extract(page, bbox, visible, excluded):
    primary, other = views(page, bbox)
    native = words(primary)
    if not native:
        raise Skip("No supported text")
    observed = Counter()
    for char, count in visible.items():
        for c in expand(char):
            if not c.isspace():
                observed[c] += count
    chars = Counter(c for word, _ in native for c in word if not c.isspace())
    if chars - observed:
        raise Unsafe("Extracted text lacks visible paint")
    if chars != observed:
        raise Skip("Incomplete word coverage")
    magazine = len(native) >= 40 and len(primary) >= 6
    primary, other = filter_promotions(page.rect, [primary, other], excluded)
    if not magazine:
        def clean(lines):
            return mapped(words([l for l in lines if l.box.y0 < page.rect.height*.95]), page.rect)
        for line in primary:
            if line.box.y0 >= page.rect.height*.95:
                excluded.append(["line", list(line.box)])
        a, b = clean(primary), clean(other)
        if not a:
            raise Skip("No supported text")
        a, b = editorial(page, a, b, excluded)
        if any(kind == "image" and any(pdf.Rect(box).intersects(w[1]) for w in a)
               for kind, box in excluded):
            raise Skip("Image and text cannot be separated")
        return (*partition(a, b), False)
    if any(disclosure(l.text) for l in primary+other):
        # Use the existing boxed disclosure checks. Never recover a failed boundary.
        editorial(page, words(primary), words(other), excluded, grouped=(primary, other))
        boxes = [pdf.Rect(b) for k, b in excluded if k == "advertisement"]
        primary, other = [[l for l in lines if not any(r.intersects(l.box) for r in boxes)]
                          for lines in (primary, other)]
    primary = remove_pitches(primary, other, excluded)
    return (*runs(primary, other, page.rect, excluded), True)


PITCH_OBJECT = {"magazine", "journal", "newsletter", "edition", "print",
                "digital", "plan", "service", "advisor"}
URL = re.compile(r"\b(?:www\.|https?://)", re.I)


def following(line, rows):
    """First line below this one in the same lane, without crossing a heading."""
    options = [l for l in rows if 0 < l.box.y0-line.box.y0 <= 2*line.box.height
               and abs(l.box.x0-line.box.x0) <= 2*line.box.height
               and .65 <= l.box.height/line.box.height <= 1.4]
    return min(options, key=lambda l: l.box.y0, default=None)


def inline_pitch(rows):
    found = []
    for line in rows:
        m = re.search(r"\bsubscribe\s+to\b", line.text, re.I)
        if not m:
            continue
        after = line.text[m.end():].strip()
        child = following(line, rows)
        tail = after + (" "+child.text if child else "")
        if re.match(r"\s*the (?:view|idea|theory)\b", tail, re.I):
            continue
        block = " ".join(l.text for l in rows if l.block == line.block)
        if (PITCH_OBJECT.intersection(re.findall("[a-z]+", tail.lower())[:5])
                or URL.search(block) or re.search(r"\boffer\b", block, re.I)):
            found.append((line, None if after else child))
    return found


def remove_pitches(primary, other, excluded):
    native, peers = inline_pitch(primary), inline_pitch(other)
    if not native and not peers:
        return primary
    if len(native) != len(peers) or any(
            sum(line.box.intersects(l.box) for l, _ in peers) != 1 for line, _ in native):
        raise Skip("Extractors disagree on subscription boundaries")
    blocks = {line.block for line, _ in native}
    extra = {id(child) for _, child in native if child}
    for i, row in enumerate(primary):
        if not URL.search(row.text):
            continue
        # Work back by at most one block, never across another column.
        prior = primary[i-1] if i else None
        if prior and following(prior, primary) is row:
            for block in {prior.block, row.block}:
                if any(l.block == block and re.search(r"\boffers\b", l.text, re.I) for l in primary):
                    blocks.update({block, row.block})
    remaining = []
    for line in primary:
        if line.block in blocks or id(line) in extra:
            excluded.append(["advertisement", list(line.box)])
        else:
            remaining.append(line)
    return remaining
