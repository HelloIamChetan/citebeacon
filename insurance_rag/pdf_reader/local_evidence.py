"""Adjudicate local evidence on a single page. Never alter the saved parse."""
from collections import Counter
import re

from .figures import SIGNED
from .verification import clean, overlap, terminal, RISK, UNSAFE

LABELS = {"title", "subtitle", "heading", "category"}
MARK = re.compile(r"[*†‡§⁰¹²³⁴⁵⁶⁷⁸⁹]|(?:^|\s)[+−–↑↓-](?=\s|$)|\[|\]")
NUMBER = r"(?:\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SCALE = r"(?:crores?|lakhs?|million|billion|trillion|thousand|cr)"
LITERAL = re.compile(
    rf"(?<![\w.,+−–↑↓₹$%-])(?:FY\d{{2,4}}|(?:19|20)\d\d(?![.,]\d|%| {SCALE})|"
    rf"[+−–↑↓-]?(?:[₹$£€]{NUMBER}(?: {SCALE})?|{NUMBER}(?:%| per cent| percent| {SCALE})))"
    r"(?!\w|[.,]\d|[-–/])", re.I)
UNIT = re.compile(r"%|₹|\$|£|€|\b(?:crores?|lakhs?|million|billion|percent|bps)\b", re.I)


def box_in_page(box, page):
    return [v * page[k] for v, k in zip(box, ("width", "height") * 2)]


def sentence_block(chunk, sentence, page):
    offset = 0
    for part in chunk["slices"]:
        stop = offset + part["end"] - part["start"]
        if offset <= sentence["start"] and sentence["end"] <= stop:
            block = next(b for b in page["blocks"] if b["id"] == part["block"])
            return block, part["start"] + sentence["start"] - offset
        offset = stop + 1
    return None, None


def boundary(reading, path):
    i, j = path[0]
    if len(reading.prev.get(i, [])) > 1:
        return False
    before = reading.words[i][:j]
    if not before and i in reading.prev:
        prior = reading.prev[i][0]
        if prior in reading.bad:
            return False
        before = reading.words[prior]
    if before and not terminal(before[-1]):
        return False
    k, n = path[-1]
    after = reading.words[k][n+1:]
    if not after and k in reading.next:
        after = reading.words[reading.next[k]]
    return not after or bool(re.match(r"""["'“(]?[A-Z0-9]""", after[0]))


def isolated(reading, path):
    ids = set(dict(path))
    for i in ids:
        box = reading.lines[i]["box"]
        if min(box[:2]) <= 0 or max(box[2:]) >= 1:
            return False
        rect = box_in_page(box, reading.page)
        if any(overlap(rect, b) for _, b in reading.page["excluded"]):
            return False
        pad = (box[3] - box[1]) * .5
        band = [box[0]-pad, box[1]+pad/2, box[2]+pad, box[3]-pad/2]
        if any(k not in ids and overlap(band, other["box"]) for k, other in enumerate(reading.lines)):
            return False
    return True


def positioned(block, start, text, path, reading):
    """Every native token must have a matching OCR line at its printed location."""
    for match, (i, _) in zip(re.finditer(r"\S+", text), path, strict=True):
        rect = box_in_page(reading.lines[i]["box"], reading.page)
        if not any(line["start"] <= start + match.start() and start + match.end() <= line["end"]
                   and line["box"] and overlap(line["box"], rect) for line in block["lines"]):
            return False
    return True


def refine_sentence(chunk, sentence, reading):
    if "local_page_text" in sentence:
        return
    text = chunk["text"][sentence["start"]:sentence["end"]]
    path = reading.find(text)
    if not path or not boundary(reading, path) or not isolated(reading, path):
        return
    block, start = sentence_block(chunk, sentence, reading.page)
    if not block or block["type"] != "paragraph":
        return
    native = chunk["method"] == "native"
    if native and not positioned(block, start, text, path, reading):
        return
    flags = sorted(UNSAFE.intersection(chunk["quality_flags"]))
    if flags:
        # A local window must include both neighbouring sentence boundaries
        # when the paragraph as a whole cannot be recovered.
        offset = start - block["start"]
        body = block["text"]
        if not reading.find(body):
            before, after = body[:offset].split(), body[offset+len(text):].split()
            if not before or not terminal(before[-1]) or not after:
                return
            window = " ".join([*before[-3:], text, *after[:3]])
            if not reading.find(window):
                return
    local = " ".join(reading.lines[i]["text"].split()[j] for i, j in path)
    if MARK.search(local) or local.count("(") != local.count(")"):
        return
    risky = RISK.search(local)
    if risky and any(line["confidence"] < .95 for line in sentence["lines"]):
        return
    if re.search(r"\d|[%₹$£€]", local):
        if re.search(r"\d\s*[-–−/]\s*\d|\(\s*\d|[₹$£€]\s+\d", local):
            return
        spans = [dict(start=m.start(), end=m.end(), text=m.group()) for m in LITERAL.finditer(local)]
        if not spans or re.search(r"\d|[%₹$£€]", LITERAL.sub("", local)):
            return
        sentence["literals"] = spans
        if not native:
            sentence.update(status="numeric_agreement", sign_unverified=True)
            return
        sentence["native_number"] = True
    elif risky and not native and re.search(r"\b(?:hundred|million|billion|crores?|lakhs?|percent|per cent)\b", local, re.I):
        return
    sentence.update(local_page_text=local, status="local_page_text", block=block["id"], page_warnings=flags)


def label(chunk, reading):
    if chunk["type"] not in LABELS:
        return None
    path = reading.find(chunk["text"])
    if not path or not reading.aligned(chunk, path) or not isolated(reading, path):
        return None
    last, j = path[-1]
    lines = [reading.lines[i] for i in dict(path)]
    if path[0][1] or j+1 != len(reading.words[last]) or min(x["confidence"] for x in lines) < .9:
        return None
    return dict(text=" ".join(x["text"] for x in lines), lines=lines)


def link_labels(group, rows):
    titles = [(c, r) for c, r in zip(group, rows) if c["type"] == "title"]
    if len(titles) != 1:
        return
    title, anchor = titles[0]
    article = title["article"]
    if not article or not anchor.get("label_wording") or title.get("inferred_article"):
        return
    if clean(article["fields"]["title"]["value"] or "") != clean(title["text"]):
        return
    top = anchor["label_wording"]["lines"][0]["box"]
    for chunk, row in zip(group, rows):
        if (not row.get("label_wording") or not chunk["article"] or chunk.get("inferred_article")
                or chunk["article"]["id"] != article["id"] or chunk["pdf_page"] not in article["pages"]):
            continue
        kind = chunk["type"]
        field = article["fields"].get(kind)
        if field and clean(field["value"] or "") != clean(chunk["text"]):
            continue
        box = row["label_wording"]["lines"][0]["box"]
        if kind != "title":
            if min(top[2], box[2]) <= max(top[0], box[0]):
                continue
            if kind == "category":
                if not 0 < top[1]-box[1] < .18:
                    continue
            elif box[1] < top[3] or (kind == "subtitle" and box[1]-top[3] > .15):
                continue
        row["article_link"] = dict(article=article["id"], title=title["chunk_id"],
                                   field=field["id"] if field else None)


def centre(line, axis):
    box = line["box"]
    return (box[axis] + box[axis+2]) / 2


def table_cells(chunk, reading, grids):
    grid = chunk["grid"]
    hits, reasons = [], Counter()
    columns = grid["columns"]
    labels = [cell.get("text") for cell in columns]
    by_text = {}
    for i, line in enumerate(reading.lines):
        by_text.setdefault(clean(line["text"]), []).append(i)

    def unique(text):
        matches = by_text.get(clean(text or ""), [])
        if len(matches) == 1 and matches[0] not in reading.bad:
            item = reading.lines[matches[0]]
            if item["confidence"] >= .95:
                return item
        return None

    title = unique(grid.get("title"))
    headers = [unique(t) for t in labels[1:]]
    all_rows = [r for g in grids if g["ref"] == grid["ref"] for r in g["rows"]]
    signed = {j for r in all_rows for j, cell in enumerate(r) if SIGNED.match(cell.get("text") or "")}
    for ri, cells in enumerate(grid["rows"], grid["row_start"]):
        row = unique(cells[0].get("text"))
        for j, cell in enumerate(cells[1:], 1):
            if cell["status"] != "read" or cell.get("kind") != "number":
                reasons["unread_or_non_numeric"] += 1
                continue
            header, value = headers[j-1], unique(cell["text"])
            if not (title and header and row and value):
                reasons["missing_or_nonunique_box"] += 1
                continue
            h = value["box"][3] - value["box"][1]
            x, y = centre(value, 0), centre(value, 1)
            if not (title["box"][3] <= header["box"][1] < header["box"][3] < y
                    and row["box"][2] < value["box"][0]
                    and abs(centre(row, 1)-y) <= .5*h and abs(centre(header, 0)-x) <= h):
                reasons["misaligned"] += 1
                continue
            previous = {clean(r[j]["text"] or "") for r in all_rows[:ri]}
            extra = [other for other in reading.lines if other not in (header, value, title, row)
                     and other["box"][0] <= centre(header, 0) <= other["box"][2]
                     and title["box"][3] < centre(other, 1) < y
                     and (centre(other, 1) < header["box"][3] or clean(other["text"]) not in previous)]
            if extra or not isolated(reading, [(by_text[clean(cell["text"])][0], 0)]):
                reasons["ambiguous_header_path_or_marks"] += 1
                continue
            hit = dict(row=ri, column=j, title=title, row_label=row, header=header, value=value,
                       status="cell_agreement", sign_unverified=cell.get("sign_unverified") is not False)
            hits.append(hit)
            if chunk["method"] != "native" or hit["sign_unverified"]:
                reasons["sign_or_native_evidence_missing"] += 1
                continue
            dependencies = [(cells[0], row), (columns[j], header), (cell, value)]
            if any(c["status"] != "read" or not any(e.get("box") and overlap(
                    e["box"], box_in_page(line["box"], reading.page)) for e in c["evidence"])
                   for c, line in dependencies):
                reasons["unpositioned_cell"] += 1
                continue
            if (grid["notes"] or not UNIT.search(row["text"]+" "+header["text"])
                    or len(set(labels)) != len(labels) or not all(headers)
                    or any(centre(a, 0) >= centre(b, 0) for a, b in zip(headers, headers[1:]))
                    or any(MARK.search(a["text"]) for a in (title, header, row, value))
                    or (j in signed and not SIGNED.match(cell["text"]))
                    or not re.fullmatch(rf"(?:[+−–↑↓-]?{NUMBER}|\({NUMBER}\))%?", cell["text"])):
                reasons["unit_sign_notes_or_headers"] += 1
                continue
            hit["status"] = "native_cell"
    return hits, dict(reasons)


def refine(group, rows, reading):
    if not reading:
        return
    grids = [c["grid"] for c in group if c["grid"]]
    for chunk, row in zip(group, rows, strict=True):
        if chunk["type"] == "table" and chunk["grid"]:
            row["cells"], row["cell_gaps"] = table_cells(chunk, reading, grids)
        wording = label(chunk, reading)
        if wording:
            row["label_wording"] = wording
        for sentence in row["sentences"]:
            refine_sentence(chunk, sentence, reading)
        accepted = [s["local_page_text"] for s in row["sentences"] if "local_page_text" in s]
        row["eligible"] = len(accepted)
        row["all_text_eligible"] = bool(accepted and row["status"] == "whole"
                                        and clean(" ".join(accepted)) == clean(chunk["text"]))
    link_labels(group, rows)
