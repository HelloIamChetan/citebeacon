"""Sandboxed financial crop reader. No paths or PDF bytes go to Vision."""
import base64
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import re

from ..inspection_artifacts import EXPECTED, canonical, digest
from .worker import sandboxed


def main():
    if not sandboxed() or os.environ["PATH"] != str(Path(sys.executable).parent):
        raise RuntimeError("Missing isolation")
    for kind, limit in [(resource.RLIMIT_CPU, 240), (resource.RLIMIT_FSIZE, 0),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)]:
        resource.setrlimit(kind, (limit, limit))
    import numpy
    import pymupdf as pdf
    from ..ligatures import LIGATURE_POLICY
    from .layout import MAX_PAGES, POLICY, Skip
    from .parse_worker import observe

    if (pdf.VersionBind, pdf.VersionFitz, numpy.__version__) != tuple(
            EXPECTED[k] for k in ("pymupdf", "mupdf", "numpy")):
        raise RuntimeError("Unexpected PDF tools")
    raw = sys.stdin.buffer.read(50_000_001)
    n = int(sys.argv[1])
    if not raw.startswith(b"%PDF-") or len(raw) > 50_000_000 or sys.argv[2] != "inspect":
        raise ValueError("Invalid verification request")
    with pdf.open(stream=raw, filetype="pdf") as doc:
        if doc.needs_pass or doc.is_repaired or doc.metadata.get("encryption") or not 1 <= n <= len(doc) <= MAX_PAGES:
            raise ValueError("Unsupported PDF")
        LIGATURE_POLICY["max_document_pages"] = MAX_PAGES
        sys.stdout.buffer.write(canonical(dict(count=len(doc), source=digest(raw), policy=POLICY, page=n)) + b"\n")
        sys.stdout.buffer.flush()
        try:
            page = doc[n - 1]
            if page.number != n - 1 or page.first_widget:
                return {"gap": "unsupported_page"}
            details = dict(page=n, vision=False)
            observe(page, details)
            return recover(page, details)
        except (Skip, ValueError, RuntimeError, OSError, subprocess.SubprocessError, pdf.mupdf.FzErrorBase):
            return {"gap": "financial_render_or_ocr_failed"}


def runs(active):
    import numpy as np
    edges = np.diff(np.r_[0, active, 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def marks(rgb, text, gutter):
    """Inspect the print independently of OCR. Reject touching or unclear glyphs."""
    import numpy as np
    lum = rgb.astype(float).mean(axis=2)
    bg = np.median(rgb.reshape(-1, 3), axis=0)
    if bg.mean() < 180 or np.ptp(bg) > 25:
        return "background"
    ink = lum <= bg.mean() - 60
    if ink[int(.1*len(ink)):int(.9*len(ink)), :gutter].sum() >= 3:
        return "sign_gutter"
    if np.any(np.ptp(rgb[ink], axis=1) > 25):
        return "colour"
    parts = runs(ink.any(axis=0))
    if len(parts) != len(text):
        return "extra_or_joined_marks"
    boxes = []
    for left, right in parts:
        ys = np.where(ink[:, left:right])[0]
        boxes.append((left, ys.min(), right, ys.max()+1))
    digits = [b for b, ch in zip(boxes, text) if ch.isdigit()]
    height = np.median([b[3]-b[1] for b in digits])
    base = np.median([b[3] for b in digits])
    if height < 15:
        return "small"
    for (x, y, r, d), ch in zip(boxes, text):
        w, h = (r-x)/height, (d-y)/height
        centre = (base-(d+y)/2)/height
        if ch.isdigit() and (not .8 <= h <= 1.2 or abs(d-base) > .16*height
                             or len(runs(ink[y:d, x:r].any(axis=1))) != 1):
            return "digit_or_superscript"
        if ch == "." and not (.04 <= w <= .35 and .04 <= h <= .35 and -.04 <= centre <= .25
                              and .55 <= w/h <= 1.65):
            return "decimal"
        if ch in "-−" and not (.2 <= w <= 1.3 and h <= .21 and w/h >= 2 and .22 <= centre <= .75):
            return "minus"
    return "clear"


def masked(page, region, scale, masks):
    import pymupdf as pdf
    matrix = pdf.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, clip=region, annots=False, alpha=False)
    if pix.n != 3 or not 0 < min(pix.width, pix.height) <= max(pix.width, pix.height) <= 2600:
        raise ValueError("Unsupported crop")
    for box in masks:
        if box.intersects(region):
            pix.set_rect((box * matrix).irect & pix.irect, (255, 255, 255))
    return pix


def check_print(page, word, box, masks):
    import numpy as np
    import pymupdf as pdf
    match = re.fullmatch(r"(?:FY)?([-−]?[0-9]+(?:\.[0-9]+)?%?)[.,;:!?]?", word)
    if not match:
        return {"status": "grouping" if re.search(r"\d,\d", word) else "format"}
    value = match[1]
    if word.startswith("FY") and not value.isdigit():
        return {"status": "period_format"}
    width = box.width / (len(word) - .5 * word.count("."))
    region = pdf.Rect(box.x0 - .8*width, box.y0, box.x1 + .15*width, box.y1)
    if not page.rect.contains(region) or any(b.intersects(region) for b in masks):
        return {"status": "clipped"}
    pix = masked(page, region, 10, masks)
    data = pix.samples
    rgb = np.frombuffer(data, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return dict(status=marks(rgb, word, max(1, int(box.x0*10)-pix.x)), crop=digest(data),
                box=list(region))


def ocr_band(page, area, masks):
    pix = masked(page, area, 4.4, masks)
    data = pix.samples
    result = subprocess.run(["recognize", str(pix.width), str(pix.height)], input=data,
                            capture_output=True, timeout=30, check=True)
    words = json.loads(result.stdout)
    for w in words:
        x, y, r, d = w["box"]
        if not (0 <= x < r <= 1 and 0 <= y < d <= 1 and 0 <= w["confidence"] <= 1):
            continue
        w["box"] = [(pix.x+x*pix.width)/4.4, (pix.y+y*pix.height)/4.4,
                    (pix.x+r*pix.width)/4.4, (pix.y+d*pix.height)/4.4]
        w["crop"] = digest(data)
        yield w


def recover(page, details):
    import pymupdf as pdf
    from ..render_visibility import analyze
    from .parse_worker import positioned, clean, PERSONAL
    from .magazine import expand
    rect = page.rect
    route = details.get("route", "native")
    if route not in ("native", "native_mismatch", "dense_layout") or rect.width > 590 or rect.height > 1000:
        return {"gap": "unsupported_geometry_or_route"}
    image = digest(base64.b64decode(details["image"], validate=True)) if "image" in details else None
    # The parser appends number-only lines to its prose omissions AFTER
    # freezing the image masks. Reproduce the image boundary independently.
    excluded, rows = [], []
    for line in positioned(page):
        if line.box.y0 >= rect.height*.95 or PERSONAL.search(line.text):
            excluded.append(["line", list(line.box)])
        elif rect.intersects(line.box):
            rows.append(line)
    rows = clean(page, rows, excluded)
    if details["excluded"][:len(excluded)] != excluded:
        return {"gap": "mask_drift"}
    masks = [pdf.Rect(b) for _, b in excluded]
    glyphs = []
    for g in analyze(page)["observations"]:
        if g["status"] == "spacing_only":
            continue
        b = pdf.Rect(g["bbox"])
        if g["status"] != "visible" or g["size"] < 4 or g["opacity"] <= .1 or g["paint_kind"] == "ignore_text":
            masks.append(b)
        else:
            glyphs.append(((b.x0+b.x1)/2, (b.y0+b.y1)/2, expand(g["text"])))
    padding = 4*max(rect.width, rect.height)/1900
    masks = [b+(-padding, -padding, padding, padding) for b in masks]
    w, h = rect.width, rect.height
    masks.extend(pdf.Rect(b) for b in [(0,0,w,.051*h), (0,.949*h,w,h), (0,0,.051*w,h), (.949*w,0,w,h)])
    words = []
    for line in rows:
        for text, coords in line.words:
            box = pdf.Rect(coords)
            if not line.horizontal or not rect.contains(box) or any(b.intersects(box) for b in masks):
                continue
            chars = sorted((x, t) for x, y, t in glyphs if box.x0 <= x < box.x1 and box.y0 <= y < box.y1)
            if "".join(t for _, t in chars) != text:
                continue
            words.append(dict(text=text, box=list(box), line=[line.block, line.index]))
    targets = [word for word in words if re.search("[0-9]", word["text"])]
    if len(targets) > 600 or len(words) > 1800:
        return {"gap": "word_limit"}
    # Cover numeric rows and nearby headings, with overlapping bands for paragraphs.
    bands = []
    for word in sorted(targets, key=lambda a: a["box"][1]):
        y = word["box"][1]
        if not bands or y+45 > bands[-1][1]:
            bands.append((max(0, y-150), min(h, y+290)))
    ocr = []
    for low, high in bands:
        ocr.extend(ocr_band(page, pdf.Rect(0, low, w, high), masks))
    for word in words:
        x, y, r, d = word["box"]
        def aligned(other):
            a, b, c, e = other["box"]
            return (min(r, c)-max(x, a) >= .55*max(r-x, c-a)
                    and min(d, e)-max(y, b) >= .5*min(d-y, e-b))
        hits = [v for v in ocr if aligned(v)]
        if hits and all(v["text"] == word["text"] for v in hits) and len({v["crop"] for v in hits}) == len(hits):
            hit = max(hits, key=lambda v: v["confidence"])
            if hit["confidence"] >= .95:
                word["ocr"] = hit
        if re.search("[0-9]", word["text"]):
            word["print"] = check_print(page, word["text"], pdf.Rect(word["box"]), masks)
    return dict(image=image, route=route, words=words, bands=len(bands), ocr_words=len(ocr))


if __name__ == "__main__":
    sys.stdout.buffer.write(canonical(main()))
