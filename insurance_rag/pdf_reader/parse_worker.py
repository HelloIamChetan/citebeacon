"""Isolated PyMuPDF observations or a masked image for one fallback."""

from collections import defaultdict, Counter
import base64
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from xml.etree.ElementTree import ParseError

from ..inspection_artifacts import EXPECTED, canonical, digest
from .worker import sandboxed

CTA = {
    "buy now",
    "order now",
    "subscribe now",
    "subscribe today",
    "apply now",
    "invest now",
    "shop now",
    "download now",
    "call now",
    "scan to invest",
    "scan to subscribe",
}
CONTACT = re.compile(r"(?:call|toll free|whatsapp|order at)\s*:?\s*([+()\d -]+)", re.I)
MONTHS = "January February March April May June July August September October November December".split()


def mask_visual(page, ads):
    import numpy as np
    import pymupdf as pdf

    scale = 512 / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), annots=False, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    visible = np.ones(rgb.shape[:2], dtype=bool)
    images = np.zeros_like(visible)

    def mark(array, box, value):
        rect = (page.rect & pdf.Rect(box)) * pdf.Matrix(scale, scale)
        if not rect.is_empty:
            x, y, r, b = rect.irect
            array[y:b, x:r] = value

    for image in page.get_image_info():
        mark(images, image["bbox"], True)
    for box in ads:
        mark(visible, box, False)
    area = int(visible.sum())
    if not area:
        raise ValueError("No visible area")
    return dict(
        image=round(int((images & visible).sum()) / area, 5),
        ink=round(int(((rgb.min(axis=2) < 175) & visible).sum()) / area, 5),
    )


def main():
    n = int(sys.argv[1])
    if not sandboxed() or (n and sys.argv[2] != "inspect"):
        raise RuntimeError("Isolated inspection required")
    for kind, limit in [
        (resource.RLIMIT_CPU, 240),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 64),
    ]:
        resource.setrlimit(kind, (limit, limit))
    import numpy
    import pymupdf as pdf
    from ..ligatures import LIGATURE_POLICY
    from ..render_visibility import AnalysisIncomplete
    from .layout import POLICY, MAX_PAGES, RESOURCE, TIMEOUT, Skip

    if (
        os.environ["PATH"] != str(Path(sys.executable).parent)
        or pdf.VersionBind != EXPECTED["pymupdf"]
        or pdf.VersionFitz != EXPECTED["mupdf"]
        or numpy.__version__ != EXPECTED["numpy"]
    ):
        raise RuntimeError("Unexpected PDF tools")
    raw = sys.stdin.buffer.read(50_000_001)
    if not raw.startswith(b"%PDF-") or len(raw) > 50_000_000:
        return canonical({"error": "invalid"})
    try:
        opened = pdf.open(stream=raw, filetype="pdf")
    except (ValueError, RuntimeError, pdf.mupdf.FzErrorBase):
        return canonical({"error": "invalid"})
    with opened as doc:
        if doc.needs_pass or doc.metadata.get("encryption"):
            return canonical({"error": "encrypted"})
        if doc.is_repaired or not 1 <= len(doc) <= MAX_PAGES or not 0 <= n <= len(doc):
            return canonical({"error": "unsupported"})
        if not n:
            return canonical(dict(count=len(doc), source=digest(raw), policy=POLICY))
        LIGATURE_POLICY["max_document_pages"] = MAX_PAGES
        marker = dict(count=len(doc), source=digest(raw), policy=POLICY, page=n)
        sys.stdout.buffer.write(canonical(marker) + b"\n")
        sys.stdout.buffer.flush()
        details = dict(page=n, vision=False)
        try:
            page = doc.load_page(n - 1)
            if page.number != n - 1:
                raise ValueError
            observe(page, details)
            return canonical(details)
        except Skip as error:
            reason = str(error)
        except (subprocess.TimeoutExpired, TimeoutError):
            reason = TIMEOUT
        except (MemoryError, pdf.mupdf.FzErrorLimit):
            reason = RESOURCE
        except (
            ValueError,
            RuntimeError,
            LookupError,
            ArithmeticError,
            pdf.mupdf.FzErrorBase,
            ParseError,
            AnalysisIncomplete,
            subprocess.CalledProcessError,
        ):
            reason = "Page could not be read or checked"
        return canonical(
            dict(
                page=n,
                vision=details["vision"],
                skip=reason,
                width=details.get("width"),
                height=details.get("height"),
                visual=details.get("visual"),
            )
        )


PERSONAL = re.compile(r"(?i)subscription copy|licensed to|subscriber id|\S+@\S+\.\w+")


def positioned(page):
    import pymupdf as pdf
    from .magazine import expand, make_line

    tp = page.get_textpage(flags=pdf.TEXTFLAGS_WORDS & ~pdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE)
    words = defaultdict(list)
    for x, y, r, d, text, b, l, _ in tp.extractWORDS():
        words[b, l].append((expand(text), (x, y, r, d)))
    directions = {
        (b["number"], i): line["dir"]
        for b in tp.extractDICT()["blocks"]
        for i, line in enumerate(b.get("lines", []))
    }
    for key, group in words.items():
        line = make_line(*key, group)
        line.horizontal = directions.get(key, (0, 0))[0] > 0.9999
        yield line


def clean(page, rows, excluded):
    import pymupdf as pdf
    from .layout import disclosure, Skip
    from .magazine import promotions, inline_pitch, following, URL
    from .recognition import commercial

    rect = page.rect
    frames = []
    leads = promotions(rows, rect)
    for line in rows:
        if not disclosure(line.text) and line.text.casefold().rstrip(".!") not in CTA:
            continue
        boxes = {
            tuple(item[1] & rect)
            for drawing in page.get_drawings()
            for item in drawing["items"]
            if item[0] == "re" and item[1].contains(line.box)
        }
        if len(boxes) != 1:
            raise Skip("Unresolved commercial invitation")
        frames.append(pdf.Rect(next(iter(boxes))))
    leads = [l for l in leads if not any(f.contains(l.box) for f in frames)]
    if leads:
        gaps = []
        for axis in (0, 1):
            low = min(l.box[axis] for l in leads)
            if low < rect[axis + 2] * 0.48:
                continue
            end = 0
            for line in sorted(rows, key=lambda l: l.box[axis]):
                start = line.box[axis]
                if start > low:
                    break
                cut = (end + start) / 2
                if end and start - end >= 6 and cut >= rect[axis + 2] * 0.35:
                    frame = pdf.Rect(rect)
                    frame[axis] = cut
                    if sum(frame.contains(l.box) for l in rows) >= 2:
                        gaps.append((start - end, frame))
                end = max(end, line.box[axis + 2])
        if not gaps or sum(w == max(v for v, _ in gaps) for w, _ in gaps) != 1:
            raise Skip("Advertisement without a clear boundary")
        frames.append(max(gaps, key=lambda g: g[0])[1])
    for frame in frames:
        if any(frame.intersects(l.box) and not frame.contains(l.box) for l in rows):
            raise Skip("Advertisement overlaps text")
        excluded.append(["advertisement", list(frame)])
        rows = [l for l in rows if not frame.contains(l.box)]
    pitches = inline_pitch(rows)
    if pitches:
        remove = {l.block for pair in pitches for l in pair if l}
        for prior, line in zip(rows, rows[1:]):
            if (
                URL.search(line.text)
                and following(prior, rows) is line
                and any(
                    re.search(r"\boffers\b", l.text, re.I)
                    for l in rows
                    if l.block in (line.block, prior.block)
                )
            ):
                remove.update((line.block, prior.block))
        excluded.extend(["advertisement", list(l.box)] for l in rows if l.block in remove)
        rows = [l for l in rows if l.block not in remove]
    if (not rows and excluded and any(k == "advertisement" for k, _ in excluded)) or commercial(
        [l.text for l in rows]
    ):
        raise Skip("Advertisement or promotional text")
    return rows


def raster(page, masks):
    import pymupdf as pdf
    from .layout import Skip

    scale = 1900 / max(page.rect.width, page.rect.height)
    matrix = pdf.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, annots=False, alpha=False)
    w, h = pix.width, pix.height
    for area in [(0, 0, w, 0.05 * h), (0, 0.95 * h, w, h), (0, 0, 0.05 * w, h), (0.95 * w, 0, w, h)]:
        pix.set_rect(pdf.Rect(area).irect, (255, 255, 255))
    for coords in masks:
        box = pdf.Rect(coords) * matrix
        if box.is_empty or box.is_infinite or not all(map(math.isfinite, box)):
            raise Skip("Invalid mask")
        if box.intersects(pix.irect):
            pix.set_rect((box + (-3, -3, 3, 3)).irect, (255, 255, 255))
    for quality in (91, 78, 62):
        data = pix.tobytes("jpeg", jpg_quality=quality)
        if len(data) < 690000:
            return base64.b64encode(data).decode("ascii")
    raise Skip("Masked page too large")


def observe(page, details):
    import pymupdf as pdf
    from .. import render_visibility as paint
    from .layout import Skip
    from .magazine import continues, expand
    from .figure_observations import native

    rect = page.rect
    details.update(width=rect.width, height=rect.height)
    if page.rotation or rect.is_empty or rect.is_infinite or page.first_annot is not None:
        raise Skip("Unsupported geometry or annotations")
    excluded = []
    rows = []
    for l in positioned(page):
        if l.box.y0 >= rect.height * 0.95 or PERSONAL.search(l.text):
            excluded.append(["line", list(l.box)])
        elif rect.intersects(l.box):
            rows.append(l)
    rows = clean(page, rows, excluded)
    visual = mask_visual(page, [box for k, box in excluded if k == "advertisement"])
    words = sum(len(l.words) for l in rows)
    if any(CONTACT.fullmatch(l.text) for l in rows) and words < 80 and max(visual.values()) >= 0.55:
        raise Skip("Sparse graphic with commercial contact")
    if any(s["type"] == 3 or s["opacity"] <= 0.1 for s in page.get_texttrace()):
        raise Skip("Hidden text or visibility could not be verified")
    analysis = paint.analyze(page)
    masks = [box for _, box in excluded]
    glyphs = defaultdict(Counter)
    uncertain = False
    for g in analysis["observations"]:
        if g["status"] == "spacing_only":
            continue
        box = pdf.Rect(g["bbox"])
        if not rect.intersects(box):
            continue
        if g["paint_kind"] == "ignore_text" or g["opacity"] <= 0.1:
            raise Skip("Hidden text or visibility could not be verified")
        if g["size"] < 4 or g["status"] != "visible":
            if box.y0 < 0.95 * rect.height:
                uncertain = True
                if g["size"] < 4 or "low_contrast_text" in g["reasons"]:
                    masks.append(list(box))
            continue
        x, y = g["origin"]
        glyphs[int(y // 4), int(x // 4)].update(expand(g["text"]))
    lines = []
    prev = None
    numeric = 0
    for l in rows:
        if not rect.contains(l.box) or not l.text.isprintable() or "�" in l.text:
            uncertain = True
            continue
        for word, (x, y, r, d) in l.words:
            visible = Counter()
            for i in range(int(y // 4), int(d // 4) + 1):
                for j in range(int((x - 1) // 4), int((r + 1) // 4) + 1):
                    visible.update(glyphs.get((i, j), {}))
            if Counter(word) - visible:
                uncertain = True
        if not l.horizontal or not re.search("[a-zA-Z]{2}", l.text):
            numeric += bool(re.fullmatch(r"[+−–↑↓()₹$`%.,0-9/ -]+", l.text))
            excluded.append(["line", list(l.box)])
            prev = None
            continue
        lines.append(
            dict(
                text=l.text,
                box=list(l.box),
                start_run=not prev or not continues(prev, l, l.box.y0, prev.box.y0),
            )
        )
        prev = l
    details.update(visual=visual, excluded=excluded, cover=False)
    if words < 10 and visual["image"] >= 0.33:
        route = "image_only"
    elif uncertain or not lines:
        if not rows and visual["image"] < 0.33:
            raise Skip("No supported text")
        route = "native_mismatch"
    elif numeric >= 10 and not {"company", "industry", "score"}.issubset(
        {line.text.casefold() for line in rows}
    ):
        route = "dense_layout"
    else:
        details.update(method="native", lines=lines)
        if not any(k == "advertisement" for k, _ in excluded):
            parts = native(rect, rows)
            if len(canonical(parts)) < 450000:
                details["components"] = parts
        return
    details.update(route=route, image=raster(page, masks))


if __name__ == "__main__":
    sys.stdout.buffer.write(main())
