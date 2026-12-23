"""PDF19 print admission. All geometry after mapping is crop-relative, in points."""
from collections import Counter
import math
import time

import numpy as np
import pymupdf as pdf

from .. import render_visibility as paint
from ..inspection_artifacts import canonical, digest
from ..page_inspection import poppler_extract

POLICY = "print-columns-8"
MAX_PAGES = 4096
TIMEOUT = "Page processing timed out"
RESOURCE = "Page processing limit exceeded"
CRASH = "Page worker stopped unexpectedly"
OCR_FAILURE = "On-device text recognition failed"
RETRYABLE = {TIMEOUT, RESOURCE, CRASH, OCR_FAILURE}


def skipped(number, reason):
    return {"page": number, "skip": reason, "excluded": []}


STRONG_LABELS = {"advertisement", "advertisements", "paid advertisement",
                 "advertorial", "sponsored content", "paid content", "paid promotion"}
ATTRIBUTIONS = {"sponsored by", "brought to you by", "paid partnership with"}
LABELS = STRONG_LABELS | ATTRIBUTIONS | {
    "advertisement feature", "promotional feature", "sponsored", "sponsored feature",
    "paid partnership", "partner content", "brand promotion", "in association with",
    "presented by",
}


class Unsafe(ValueError):
    """A visibility failure rules out the entire page, even outside the affected region."""


class Skip(ValueError):
    """Visibility is known, but the page cannot supply prose."""


def visible_interior(page, obs, events):
    # The seed policy stops at clipping. Measure the remaining ink against
    # the same background and thresholds, strictly inside the displayed crop.
    event = events[obs["event"]]
    glyph = event.glyphs[obs["glyph"]]
    region = page.rect & pdf.Rect(glyph.bbox)
    if obs.get("paint_members") or event.kind != "fill_text":
        return False
    x, y, r, b = region
    box = (math.ceil(x * paint.SCALE), math.ceil(y * paint.SCALE),
           math.floor(r * paint.SCALE), math.floor(b * paint.SCALE))
    if box[2] <= box[0] or box[3] <= box[1]:
        return False
    core = paint.reference_core(glyph, box)
    if not core.any():
        return False
    for other in events:
        for item in other.glyphs:
            if item is not glyph and pdf.Rect(item.bbox).intersects(region) and item.text:
                if (core & paint.reference_core(item, box)).any():
                    return False
    actual = paint.render(page, box, expected_events=len(events))[0][core]
    back = paint.render(page, box, [event.index], expected_events=len(events))[0][core]
    delta = np.abs(actual.astype(np.int16) - back).max(axis=1)
    a, b = paint.luminance(actual), paint.luminance(back)
    ratio = (np.maximum(a, b) + .05) / (np.minimum(a, b) + .05)
    return (np.mean(delta >= paint.POLICY["pixel_delta"]) >= paint.POLICY["visible_fraction"]
            and np.mean(ratio >= paint.POLICY["contrast"]) >= paint.POLICY["contrast_fraction"])


def visibility(page, excluded):
    result = paint.analyze(page)
    if any("glyph" not in issue and issue["code"] != "image_only_content_region"
           for issue in result["issues"]):
        raise Unsafe("Visibility could not be verified")
    events = None
    clipped = False
    visible = Counter()
    for obs in result["observations"]:
        if obs["status"] == "spacing_only":
            continue
        box = pdf.Rect(obs["bbox"])
        if (not all(map(math.isfinite, obs["bbox"])) or box.is_empty or box.is_infinite
                or "visibility_analysis_incomplete" in obs["reasons"]):
            raise Unsafe("Unmeasurable glyph")
        if not page.rect.intersects(box):
            excluded.append(["outside", list(box)])
            continue
        if obs["reasons"] == ["text_outside_page_bounds"]:
            if events is None:
                events = paint.collect(page, time.monotonic() + paint.PAGE_SECONDS)
            if not visible_interior(page, obs, events):
                raise Unsafe("Unverified clipped text")
            clipped = True
        elif obs["status"] != "visible":
            raise Unsafe("Hidden, overlapping or unverified text")
        visible[obs["text"]] += 1
    for image in result["image_regions"]:
        if image["role"] == "image_only_content_region":
            excluded.append(["image", image["bbox"]])
    return clipped, visible


def mapped(words, crop, dx=0, dy=0):
    result = []
    for text, box in words:
        if (not all(map(math.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]
                or not text or not text.isprintable()):
            raise Skip("Unsupported word coordinates or text")
        rect = pdf.Rect(box) + (dx, dy, dx, dy)
        if rect.intersects(crop):
            result.append((text, tuple((rect & crop) - (crop.x0, crop.y0, crop.x0, crop.y0))))
    return result


def lines(words):
    rows = []
    for word in sorted(words, key=lambda w: (w[1][1], w[1][0])):
        if rows and word[1][1] < max(w[1][3] for w in rows[-1]):
            if abs(word[1][1] - rows[-1][0][1][1]) > 2:
                raise Skip("Ambiguous line order")
            rows[-1].append(word)
        else:
            rows.append([word])
    for row in rows:
        row.sort(key=lambda w: w[1][0])
        if any(b[1][0] < a[1][2] - 1 for a, b in zip(row, row[1:])):
            raise Skip("Overlapping words")
    return rows


def disclosure(text):
    """Return the normalized label only for a complete disclosure segment."""
    text = " ".join(text.split())
    label = text.casefold()
    if label in {"ad", "promotion"}:
        return label
    if label.endswith((":", "-", "–", "—", ".", "|")):
        label = label[:-1].rstrip()
    if label in LABELS:
        return label
    for prefix in ATTRIBUTIONS:
        if label.startswith((prefix + " ", prefix + ":")):
            name = text[len(prefix):].lstrip().removeprefix(":").split()
            if 1 <= len(name) <= 5 and all(w.isalpha() and w[0].isupper() for w in name):
                return prefix
    return None


def segments(words):
    for row in lines(words):
        start = 0
        for i, (_, box) in enumerate(row):
            if i + 1 == len(row) or row[i+1][1][0] - box[2] >= 14:
                part = row[start:i+1]
                bounds = pdf.Rect(part[0][1])
                for _, rect in part[1:]:
                    bounds |= pdf.Rect(rect)
                yield " ".join(w[0] for w in part), bounds
                start = i + 1


def ad_boxes(words, frames, grouped=None):
    found = {}
    previous = []
    rows = segments(words) if grouped is None else ((l.text, l.box) for l in sorted(grouped, key=lambda l: l.box.y0))
    for text, box in rows:
        label = disclosure(text)
        if label:
            enclosing = [r for r in frames if r.contains(box)]
            above = [(line, r) for line, r in previous
                     if r.x0 < box.x1 and box.x0 < r.x1
                     and (not enclosing or any(f.contains(r) for f in enclosing))]
            if label not in STRONG_LABELS and above:
                line, prior = max(above, key=lambda pair: pair[1].y1)
                if not line.endswith((".", "!", "?")) and box.y0 - prior.y1 <= box.height:
                    previous.append((text, box))
                    continue
            if len(enclosing) != 1:
                raise Skip("Advertisement without a clear boundary")
            found.setdefault(tuple(enclosing[0]), []).append(text)
        previous.append((text, box))
    return found


def editorial(page, native, other, excluded, grouped=(None, None)):
    frames = {tuple(pdf.Rect(item[1]) & page.rect)
              for drawing in page.get_drawings() if drawing["type"] in {"s", "f", "fs"}
              for item in drawing["items"] if item[0] == "re"}
    frames = [pdf.Rect(r) for r in sorted(frames)]
    boxes = ad_boxes(native, frames, grouped[0])
    if boxes != ad_boxes(other, frames, grouped[1]):
        raise Skip("Extractors disagree on advertisement boundaries")
    for coords, labels in boxes.items():
        frame = pdf.Rect(coords)
        if any(frame.intersects(pdf.Rect(b)) for b in boxes if b != coords):
            raise Skip("Ambiguous advertisement boundaries")
        inside = []
        outside = []
        for words in (native, other):
            ad, article = [], []
            for word in words:
                rect = pdf.Rect(word[1])
                if frame.contains(rect):
                    ad.append(word)
                elif (frame + (-1, -1, 1, 1)).intersects(rect):
                    raise Skip("Advertisement overlaps article text")
                else:
                    article.append(word)
            inside.append(ad)
            outside.append(article)
        # Reject a frame enclosing only the disclosure, e.g. a label badge.
        if len(inside[0]) <= sum(len(label.split()) for label in labels):
            raise Skip("Advertisement copy has no clear boundary")
        # Check the two word sets against the same box before dropping them.
        partition(inside[0], inside[1])
        excluded.append(["advertisement", list(coords)])
        native, other = outside
    if not native:
        raise Skip("Advertisement only")
    return native, other


def partition(native, other):
    # Shared whitespace spanning the full text height. Recheck for
    # residual split lines so a crossing headline cannot erase a gutter.
    cuts = []
    right = 0
    for _, box in sorted(native + other, key=lambda w: w[1][0]):
        if right and box[0] - right >= 14:
            cuts.append((box[0] + right) / 2)
        right = max(right, box[2])
    if len(cuts) > 2:
        raise Skip("Ambiguous column order")
    text, regions = "", []
    for left, right in zip([-math.inf] + cuts, cuts + [math.inf]):
        def column(words):
            return lines([w for w in words if left < w[1][0] < right])
        rows, peers = column(native), column(other)
        if not rows or len(rows) != len(peers):
            raise Skip("Extractors disagree on rows")
        if cuts and len(rows) < 2:
            raise Skip("Ambiguous column order")
        start = len(text) + bool(text)
        for row, peer in zip(rows, peers):
            if any(b[1][0] - a[1][2] >= 14 for a, b in zip(row, row[1:])):
                raise Skip("Ambiguous column order")
            if len(row) != len(peer):
                raise Skip("Extractors disagree on words")
            for (word, a), (token, b) in zip(row, peer):
                if (word != token or abs(a[0]-b[0]) > 1 or abs(a[2]-b[2]) > 1
                        or min(a[3], b[3]) <= max(a[1], b[1])):
                    raise Skip("Extractors disagree on positioned text")
            text += ("\n" if text else "") + " ".join(w[0] for w in row)
        regions.append([start, len(text)])
    return text, regions


def inspect_page(raw, page):
    excluded = []
    number = page.number + 1
    entry = dict(page=number, excluded=excluded)
    clipped, visible = visibility(page, excluded)
    try:
        media, crop = page.mediabox, page.cropbox
        if clipped:
            raise Skip("Text crosses the crop edge")
        if (page.rotation or media.x0 or media.y0 or not media.contains(crop)
                or abs(crop.width-page.rect.width) > .01 or abs(crop.height-page.rect.height) > .01):
            raise Skip("Unsupported page frame")
        from .magazine import extract
        bbox = poppler_extract(raw, str(number), "-bbox-layout")
        text, regions, magazine = extract(page, bbox, visible, excluded)
        if magazine:
            entry["magazine"] = True
        entry.update(text=text, regions=regions, sha=digest(canonical([text, regions, excluded, magazine, False])))
    except Skip as error:
        entry["skip"] = str(error)
    return entry
