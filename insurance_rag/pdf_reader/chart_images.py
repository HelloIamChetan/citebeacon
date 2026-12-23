"""Masked offline previews of charts, for discovery only."""
import base64
from collections import defaultdict
import json
import re
from typing import NamedTuple

import numpy as np
import pymupdf

from ..inspection_artifacts import canonical, digest, file_digest
from . import isolation, verification
from .chunks import require


class Box(NamedTuple):
    left: int
    top: int
    right: int
    bottom: int


class Gap(ValueError):
    """The layout cannot be isolated without guessing."""


def check(ok, reason):
    if not ok:
        raise Gap(reason)


def unique(items, reason):
    matches = list(items)
    check(len(matches) == 1, reason)
    return matches[0]


def key(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def heading(grid):
    return re.split(r" [—–-] ", grid["title"] or "", maxsplit=1)[0].strip()


def separators(rgb):
    """Find horizontal printed rules on the masked 1900-pixel raster."""
    dark = rgb.max(axis=2) < 215
    width = dark.shape[1]
    result = []
    for y in np.flatnonzero(dark.sum(axis=1) >= width / 5):
        edges = np.flatnonzero(np.diff(np.r_[False, dark[y], False]))
        for a, b in edges.reshape(-1, 2).tolist():
            if b-a < width / 5:
                continue
            if any(r.bottom == y and abs(r.left-a) < 4 and abs(r.right-b) < 4 for r in result[-4:]):
                continue
            result.append(Box(a, int(y), b, int(y)+1))
    return result


def fiscal(grid, anchors, rules):
    title = key(heading(grid))
    h = unique((b for t, b in anchors if key(t) == title), "missing or ambiguous heading")
    top = unique((r for r in rules if 8 <= h.top-r.top <= 55 and
                  r.left-12 <= h.left and h.right <= r.right+12), "missing upper rule")
    years = set(re.findall(r"\bFY[0-9]{2,4}\b", grid_text(grid), re.I))
    periods = [(t, b) for t, b in anchors if t in years and h.bottom < b.top
               and h.left-12 <= b.left < top.right]
    check(len(set(t for t, _ in periods)) >= 2, "missing period labels")
    end = min(b.bottom for _, b in periods)
    lower = unique((r for r in rules if abs(r.left-h.left) <= 12 and
                    4 <= r.top-end <= 100 and r.right <= top.right+12), "missing lower rule")
    labels = [(t, b) for t, b in periods if b.right <= lower.right+12 and b.top < lower.top]
    check(len({t for t, _ in labels}) >= 2 and all(b.bottom < lower.top-3 for _, b in labels),
          "insufficient periods inside panel")
    check(h.right <= lower.right+10, "title crosses panel")
    return [Box(lower.left-10, top.top+5, lower.right+10, lower.top-4)]


def price(grid, anchors, rules):
    rows = grid["rows"]
    check(len(rows) == 3 and key(rows[-1][0]["text"]) == "dates", "unsupported untitled chart")
    legends = []
    for row in rows[:2]:
        name = key(row[0]["text"].split()[0])
        check(len(name) >= 3 and name.isalpha(), "missing legend")
        legends.append(unique((b for t, b in anchors if t.strip().startswith("•") and key(t).startswith(name)), "ambiguous legend"))
    check(legends[0] != legends[1] and abs(legends[0].top-legends[1].top) <= 10, "misaligned legends")
    dates = re.findall(r"[A-Za-z]+ [0-9]{4}", rows[-1][1]["text"] or "")
    check(len(dates) == 2, "missing date span")
    a, b = [unique((box for t, box in anchors if key(t) == key(date)), "ambiguous date") for date in dates]
    check(a.right < b.left and abs(a.top-b.top) <= 10, "misaligned dates")
    bottom = unique((r for r in rules if 0 < r.top-max(a.bottom, b.bottom) <= 45
                     and abs(r.left-a.left) <= 12 and abs(r.right-b.right) <= 12), "missing date rule")
    top = unique((r for r in rules if 8 <= min(l.top for l in legends)-r.top <= 50
                  and abs(r.left-bottom.left) <= 12 and max(l.right for l in legends) <= r.right
                  and .4 <= (r.right-r.left)/(bottom.right-bottom.left) <= .85), "missing inset rule")
    values = {v.strip() for row in rows[:2] for v in (row[1]["text"] or "").split(";")}
    hits = [(t, box) for t, box in anchors if t in values and re.fullmatch(r"[0-9,.]+", t)
            and bottom.left <= box.left and box.right <= bottom.right and box.bottom < a.top
            and (box.left >= top.right or box.top > top.top)]
    rising = [box for _, box in hits if box.left >= top.right and box.top < top.top]
    check(len({t for t, _ in hits}) >= 4 and len(rising) >= 2, "insufficient price labels")
    return [Box(bottom.left-10, top.top+5, bottom.right+8, bottom.top-4),
            Box(top.right, min(r.top for r in rising)-85, bottom.right+8, top.top+5)]


def wide_panel(grid, anchors, rules, rgb):
    """Isolate a single wide series, including panels with a shared fiscal axis."""
    height, width = rgb.shape[:2]
    title = key(heading(grid))
    h = unique((b for t, b in anchors if title and key(t) == title), "ambiguous wide heading")
    check(h.left < width/3, "offset heading")
    wide = [r for r in rules if abs(r.left-h.left) < 14 and r.right-r.left >= width/2]
    years = set(re.findall(r"\bFY[0-9]{2,4}\b", grid_text(grid)))
    periods = [(t, b) for t, b in anchors if t in years and h.bottom < b.top < h.bottom+420]
    values = {cell["text"] for row in grid["rows"] for cell in row[1:]}
    numbers = [(t, b) for t, b in anchors if t in values and re.fullmatch(r"[0-9,.]+", t)
               and h.bottom < b.top < h.bottom+340]
    start = h.top
    if len({t for t, _ in periods}) >= 2 and not any(40 < r.top-h.bottom < 160 for r in wide):
        end = min(b.bottom for _, b in periods)
        row = [(t, b) for t, b in periods if abs(b.bottom-end) <= 8]
        check(len({t for t, _ in row}) >= 2, "unaligned periods")
        base = unique((r for r in wide if 0 < r.top-end < 40), "missing wide boundary")
        check(all(base.left <= b.left and b.right <= base.right+12 for _, b in row),
              "periods outside panel")
        check(not any(h.bottom < r.top < end-60 for r in wide), "intervening panels")
        bottom = max(b.bottom for _, b in row)
    else:
        # A row of printed values directly above a baseline. Never extend
        # through neighbouring plots to reach their shared date labels.
        # A stacked bar can have a legend above and padding below the values.
        candidates = [r for r in wide if 40 < r.top-h.bottom < 320 and
                      sum(0 <= r.top-b.bottom < 65 for _, b in numbers) >= 3]
        base = unique((r for r in candidates if not any(0 < r.top-p.top <= 3 for p in candidates)),
                      "missing or ambiguous row baseline")
        row = [(t, b) for t, b in numbers if 0 <= base.top-b.bottom < 65
               and base.left <= b.left and b.right <= base.right]
        check(len({t for t, _ in row}) >= 3 and
              max(b.bottom for _, b in row)-min(b.bottom for _, b in row) <= 10 and
              max(b.right for _, b in row)-min(b.left for _, b in row) > width/3,
              "missing printed value row")
        bottom = base.bottom
        # When a legend identifies every segment, start there to exclude
        # any intervening editorial subtitle. Keep the title as metadata.
        legends = [(t, b) for t, b in anchors if h.bottom < b.top < min(b.top for _, b in row)
                   and base.left-8 <= b.left and b.right <= base.right+8 and "•" in t]
        if legends:
            legend = key(" ".join(t for t, b in sorted(legends, key=lambda item: item[1].left)))
            check(max(b.top for _, b in legends)-min(b.top for _, b in legends) <= 8
                  and legend == "".join(key(r[0]["text"] or "") for r in grid["rows"]),
                  "ambiguous segment legend")
            start = min(b.top for _, b in legends)
    left, right = base.left-12, base.right+12
    check(0 <= left < h.left and h.right < right <= width, "wide heading outside panel")
    def blank(y, step):
        for offset in range(4, 41):
            pos = y+step*offset
            if 1 <= pos < height-1 and rgb[pos-1:pos+2, left:right].min() >= 190:
                return pos
        raise Gap("no clear panel boundary")
    return [Box(left, blank(start, -1), right, blank(bottom, 1))]


def grid_text(grid):
    return " ".join(c["text"] or "" for row in [grid["columns"], *grid["rows"]] for c in row)


def metadata(grid):
    columns = [c["text"] or "" for c in grid["columns"]]
    rows = grid["rows"]
    labels = [row[0]["text"] or "" for row in rows]
    series = [s for s in labels if key(s) not in ("periods", "dates", "subtitle") and "note" not in s.lower()]
    if columns[0] in ("Financial year", "Year"):
        series = columns[1:]
    text = grid_text(grid)
    periods = list(dict.fromkeys(re.findall(r"\bFY[0-9]{2,4}\b|[A-Z][a-z]+ [0-9]{4}", text)))
    axis_only = columns in (["Series", "Units / labels"], ["Series", "Value / labels"])
    axes = [row[1]["text"] for row in rows if axis_only and row[1]["text"] and key(row[0]["text"]) != "periods"]
    kind = "chart"
    if axis_only:
        kind = "bar and line chart" if any("cr" in s for s in axes) and "%" in text else "line chart"
    elif "Dates" in labels and not grid["title"]:
        kind = "price history line chart"
    elif columns[0] == "Geography" and "%" in grid["title"]:
        kind = "geographic breakdown"
    units = []
    if "%" in text + (grid["title"] or ""):
        units.append("%")
    if "₹" in text + (grid["title"] or ""):
        units.append("₹ thousand crore" if re.search(r"['’]000\s*cr", text) else "₹")
    title = heading(grid) or " / ".join(series[:2]) or "Untitled chart"
    return dict(title=title, kind=kind, series=series, periods=periods, units=units,
                axis_labels=axes, labels_only=axis_only)


def description(info):
    fields = [info["title"], info["kind"]]
    for k in ("series", "periods", "units", "axis_labels"):
        if info[k]:
            fields.append(k.replace("_", " ").capitalize() + " · " + ", ".join(info[k]))
    if info["labels_only"]:
        fields.append("Scale labels only. Individual data points are not printed.")
    elif info.get("rule") == "wide-panel-1":
        fields.append("Masked preview and transcription may both lack leading digits. "
                      "Withhold readings with obscured digits. Never reconstruct them.")
    return "\n".join(fields)


def crop(rgb, regions, lines, prose):
    height, width = rgb.shape[:2]
    left, top = min(r.left for r in regions), min(r.top for r in regions)
    right, bottom = max(r.right for r in regions), max(r.bottom for r in regions)
    check(0 <= left < right <= width and 0 <= top < bottom <= height, "out of bounds")
    keep = np.zeros((height, width), dtype=bool)
    for r in regions:
        check(r.left < r.right and r.top < r.bottom, "empty region")
        keep[r.top:r.bottom, r.left:r.right] = True
    for text, box in lines:
        if len(key(text)) >= 12 and key(text) in prose:
            check(not keep[box.top:box.bottom, box.left:box.right].any(), "article text inside crop")
    interior = keep.copy()
    for axis in (0, 1):
        for shift in (-1, 1):
            interior &= np.roll(keep, shift, axis)
    check(not (rgb[keep & ~interior] < 190).any(), "ink crosses crop edge")
    pixels = np.full((bottom-top+24, right-left+24, 3), 255, dtype=np.uint8)
    pixels[12:-12, 12:-12][keep[top:bottom, left:right]] = rgb[keep]
    h, w = pixels.shape[:2]
    png = pymupdf.Pixmap(pymupdf.csRGB, w, h, pixels.tobytes(), False).tobytes("png")
    return png, w, h


def read_render(raw, header, workers, page):
    data, _ = isolation.run(raw, page["page"], manifest=header, parser=True, expected_worker=workers["parser"])
    result = json.loads(data)
    check(result.get("route") == page["route"] and result.get("image"), "render unavailable")
    jpeg = base64.b64decode(result["image"], validate=True)
    require(digest(jpeg) == page["api"]["image_sha256"], "Masked chart render changed")
    pix = pymupdf.Pixmap(jpeg)
    w, h = pix.width, pix.height
    check(pix.n == 3 and max(w, h) == 1900, "unsupported masked render size")
    reading, proof = verification.read_page(raw, header, workers["ocr"], page)
    check(reading is not None, proof.get("gap", "missing OCR"))
    require(digest(pix.samples) == proof["pixels"], "Chart OCR pixel mismatch")
    lines = [(l["text"], Box(*(round(v*scale) for v, scale in zip(l["box"], (w,h,w,h)))), l["confidence"])
             for l in reading.lines]
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, 3), lines, proof


def process_page(raw, header, workers, page, charts, dest):
    check(page["method"] == "openai_vision", "unsupported native chart")
    cls = page["classification"]
    check(cls["label"] == "editorial" and cls["action"] == "keep_editorial" and not cls["regions"]
          and not page["prior_ad"] and "corroborated_cover_only" not in page["flags"], "excluded layout")
    require(all(c["image_sha256"] == page["api"]["image_sha256"] for c, _ in charts),
            "Chart source image mismatch")
    check(any((heading(c["grid"]) and len(c["grid"]["columns"]) >= 3) or
              len(re.findall(r"\bFY[0-9]{2,4}\b", grid_text(c["grid"]))) >= 2 or
              (not heading(c["grid"]) and "Dates" in grid_text(c["grid"])) for c, _ in charts),
          "no supported fiscal panel or price inset")
    rgb, lines, proof = read_render(raw, header, workers, page)
    anchors = [(t, b) for t, b, score in lines if score >= .8]
    rules = separators(rgb)
    prose = key(" ".join(b["text"] for b in page["blocks"] if b["type"] in ("paragraph", "credit")))
    groups = defaultdict(list)
    for c, info in charts:
        groups[key(heading(c["grid"]))].append((c, info))
    proposals = []
    for title, group in groups.items():
        try:
            by_ref = {c["grid"]["ref"]: c["grid"] for c, _ in group}
            main = [grid for grid in by_ref.values() if grid["columns"][0]["text"] != "Label"]
            grid = unique(main, "ambiguous chart records")
            check(len(by_ref) == 1 or (title and len(by_ref) == 2 and any(
                g["columns"][0]["text"] == "Label" and any(key(r[0]["text"]) == "subtitle" for r in g["rows"])
                for g in by_ref.values())), "ambiguous shared title")
            rule = "fiscal-panel-1" if title else "price-inset-1"
            try:
                regions = fiscal(grid, anchors, rules) if title else price(grid, anchors, rules)
            except Gap:
                if not title:
                    raise
                regions = wide_panel(grid, anchors, rules, rgb)
                rule = "wide-panel-1"
            png, w, h = crop(rgb, regions, [(t, b) for t, b, _ in lines], prose)
            proposals.append((group, regions, png, w, h, rule))
        except Gap as exc:
            for _, info in group:
                info["gap"] = str(exc)
    for group, regions, png, w, h, rule in proposals:
        if any(verification.overlap(a, b) for other, boxes, *_ in proposals if other is not group
               for a in regions for b in boxes):
            for _, info in group:
                info["gap"] = "overlapping charts"
            continue
        sha = digest(png)
        path = dest / (sha+".png")
        if not path.exists():
            with path.open("xb") as out:
                out.write(png)
        require(not path.is_symlink() and file_digest(path) == sha, "Chart image write failed")
        primary = next(info for c, info in group if c["grid"]["columns"][0]["text"] != "Label")
        for c, info in group:
            if c["grid"]["columns"][0]["text"] == "Label":
                for field in ("kind", "periods", "series", "units"):
                    info[field] = primary[field]
            info.update(png=sha, width=w, height=h, boxes=regions, workers=workers, proof=proof,
                        rule=rule)


def extract(folder, identity, selected, dest):
    active, doc, _, raw = verification.inputs(folder)
    require(identity == active, "Changed chart export")
    workers = dict(parser=doc["recipe"]["worker"], ocr=isolation.bundle(verify=True)[1])
    header = dict(count=len(doc["pages"]), source=doc["source_sha256"], policy=isolation.POLICY)
    pages = defaultdict(list)
    result = {}
    for c in selected:
        if c["type"] == "chart" and c["grid"]:
            info = dict(metadata(c["grid"]), chunk_id=c["chunk_id"], ref=c["grid"]["ref"],
                        page=c["pdf_page"], page_digest=c["page_digest"], image=c["image_sha256"])
            result[c["ordinal"]] = info
            pages[c["pdf_page"]].append((c, info))
    for n, charts in pages.items():
        try:
            process_page(raw, header, workers, doc["pages"][n-1], charts, dest)
        except (Gap, isolation.PageFailure) as exc:
            for _, info in charts:
                info["gap"] = str(exc)
    return result, workers


def validate(folder, c, info):
    require((info["chunk_id"], info["ref"], info["page"], info["page_digest"], info["image"]) ==
            (c["chunk_id"], c["grid"]["ref"], c["pdf_page"], c["page_digest"], c["image_sha256"]),
            "Chart metadata mismatch. Rebuild with --charts.")
    if "png" in info:
        sha = info["png"]
        require(re.fullmatch("[a-f0-9]{64}", sha) and info["proof"]["image"] == info["image"],
                "Chart binding mismatch. Rebuild with --charts.")
        path = folder / (sha+".png")
        require(not path.is_symlink() and path.is_file() and file_digest(path) == sha,
                "Missing or changed chart. Rebuild with --charts.")
        return path


def search_text(record, info):
    if not info:
        return record["text"]
    summary = description(info)
    return summary if info["labels_only"] else summary + "\n" + record["text"]
