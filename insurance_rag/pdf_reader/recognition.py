"""Recover editorial print from visible pixels without using the PDF text layer as evidence."""
import json
import math
import re
import subprocess

import numpy as np
import pymupdf as pdf

from ..inspection_artifacts import canonical, digest
from ..render_visibility import luminance
from .layout import disclosure, OCR_FAILURE, skipped
from .magazine import CALL

STRONG = ("riskometer", "scheme related documents", "terms apply", "conditions apply",
          "scan to invest", "scan to know", "scan the qr", "qr code", "download the app",
          "download now", "invest now", "apply now", "subscribe to", "call now",
          "toll free", "new fund offer", "missed call", "contact your distributor")
WEAK = ("know more", "risk factors", "market risks", "mutual fund investments")


def commercial(lines):
    normalized = []
    url = False
    for text in lines:
        folded = text.casefold().strip()
        term = " ".join(re.findall("[a-z0-9]+", folded))
        if disclosure(text) or disclosure(term) or CALL.match(term):
            return True
        if re.match(r"^(?:https?://|www\.)", folded):
            url = True
        normalized.append(term)
    body = " " + " ".join(" ".join(normalized).split()) + " "
    compact = body.replace(" ", "")
    if any(" "+term+" " in body for term in STRONG) or any(
            term in compact for term in ("riskometer", "schemerelateddocuments")):
        return True
    if " investor education " in body and " awareness " in body:
        return True
    if " introducing " in body and sum(" "+term+" " in body
            for term in ("premium", "world class", "range of", "series")) >= 2:
        return True
    signals = int(url or " visit www " in body)
    for term in WEAK:
        if " "+term+" " in body or term.replace(" ", "") in compact:
            signals += 1
    return signals >= 2


def readable(rgb, box, scale):
    x, y, r, b = map(round, box)
    height = b-y
    if height < max(12, 4*scale) or r <= x:
        return False
    # Suppress recognition of faint overlays, even at high OCR confidence.
    strip = luminance(rgb[y:b, x:r])
    count = max(1, round((r-x)/height))
    width = (r-x)//count
    tiles = strip[:, :count*width].reshape(height, count, width)
    lo, hi = np.percentile(tiles, (5, 95), axis=(0, 2))
    return np.mean((hi+.05)/(lo+.05) >= 1.5) >= .8


def continues(first, second):
    a, b = first[1], second[1]
    return (all(len(re.findall("[A-Za-z]{2,}", t)) >= 3 for t, _ in (first, second))
            and abs(a.x0-b.x0) <= a.height and min(a.x1, b.x1) > max(a.x0, b.x0)
            and 1/1.3 <= b.height/a.height <= 1.3
            and .65*a.height <= b.y0-a.y0 <= 1.8*a.height)


def transcript(number, pix, scale, rows, tiny=()):
    if type(rows) is not list or len(rows) > 2000:
        raise ValueError
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    lines = []
    for row in rows:
        t, confidence = row["text"].strip(), row["confidence"]
        x, y, r, b = row["box"]
        if not (0 <= confidence <= 1 and -.001 <= x < r <= 1.001 and -.001 <= y < b <= 1.001
                and 0 < len(t) <= 4096 and t.isprintable()):
            raise ValueError
        rect = pdf.Rect(max(x, 0)*pix.width, max(y, 0)*pix.height,
                        min(1, r)*pix.width, min(1, b)*pix.height)
        lines.append((t, rect, confidence))
    if commercial(t for t, _, _ in lines):
        return skipped(number, "Advertisement or promotional text")
    groups, excluded, kept = [], [], []
    previous = None
    for t, rect, confidence in lines:
        if (confidence < .8 or rect.y0 >= .95*pix.height or not re.search("[A-Za-z]{2}", t)
                or any(rect.intersects(box) for box in tiny)
                or not readable(rgb, rect, scale)):
            excluded.append(["line", [f/scale for f in rect]])
            previous = None
            continue
        if previous and continues(previous, (t, rect)):
            groups[-1].append(t)
        else:
            groups.append([t])
        kept.append((t, rect))
        previous = (t, rect)
    parts = ["\n".join(g) for g in groups]
    text = "\n".join(parts)
    count = len(text.split())
    cover = any(s.casefold().strip(" |") == "cover story" for g in groups for s in g)
    title = []
    if not ((count >= 40 and len(kept) >= 6) or (cover and count >= 7)):
        large = [box for _, box in kept if box.height >= pix.height*.02]
        if (not 5 <= count <= 20 or len(large) < 2 or min(b.y0 for b in large) > pix.height*.2
                or sum(len(t.split()) for t, b, _ in lines if b.y0 < pix.height*.95) > 24
                or any(re.search(r"(?i)www\.|https?://", t) for t, _, _ in lines)):
            return skipped(number, "Not enough readable editorial text in image")
        # The parent needs separate lines to retain only the corroborated title.
        parts = [t for t, _ in kept]
        title = [[f/scale for f in box] for _, box in kept]
    if len(text) > 120000:
        raise ValueError
    regions, pos = [], 0
    for part in parts:
        regions.append([pos, pos+len(part)])
        pos += len(part)+1
    identity = [text, regions, excluded, True, True]
    return dict(page=number, text=text, regions=regions, excluded=excluded, magazine=True,
                ocr=True, sha=digest(canonical(identity + [title] if title else identity)),
                **({"title": title} if title else {}))


def recover(page, failed):
    number = page.number+1
    raw = page.get_text("text")
    if len(raw.split()) < 40 and not any(
            (page.rect & pdf.Rect(info["bbox"])).get_area() >= page.rect.get_area()/3
            for info in page.get_image_info()):
        return failed
    tiny = []
    for span in page.get_texttrace():
        if span["type"] == 3 or span["opacity"] <= .1:
            return failed
        if span["size"] < 4:
            box = pdf.Rect(span["bbox"])
            if page.rotation or box.is_empty or box.is_infinite or not all(map(math.isfinite, box)):
                return failed
            tiny.append(box+(-2, -2, 2, 2))
    if commercial(raw.splitlines()):
        return skipped(number, "Advertisement or promotional text")
    scale = min(4, 2599/max(page.rect.width, page.rect.height))
    if not math.isfinite(scale) or scale <= 0:
        return failed
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB,
                          alpha=False, annots=True)
    try:
        result = subprocess.run(["recognize", str(pix.width), str(pix.height)],
                                input=pix.samples, capture_output=True, check=True, timeout=35)
        if len(result.stdout) > 1_000_000:
            raise ValueError
        return transcript(number, pix, scale, json.loads(result.stdout),
                          [box*pdf.Matrix(scale, scale) for box in tiny])
    except (ValueError, TypeError, KeyError, AttributeError, OSError, subprocess.CalledProcessError):
        return skipped(number, OCR_FAILURE)
