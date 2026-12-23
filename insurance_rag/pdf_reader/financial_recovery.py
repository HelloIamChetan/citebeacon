"""Offline supplement to a saved Phase 2.5 comparison. Original evidence stays immutable."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tempfile

from . import verification as v, local_evidence, refine_verification
from .chunks import require
from .figures import SIGNED
from ..inspection_artifacts import canonical, digest, file_digest


def centre(word, axis):
    return (word["box"][axis] + word["box"][axis+2])/2


def bounds(words):
    return [min(w["box"][i] for w in words) for i in (0, 1)] + [
        max(w["box"][i] for w in words) for i in (2, 3)]


def supported(words):
    return all(w.get("ocr", {}).get("text") == w["text"] and w["ocr"]["confidence"] >= .95 for w in words)


def phrase(words, text, multiline=False):
    """One occurrence in positioned order. Neither substring nor fuzzy matching."""
    tokens = (text or "").split()
    if not tokens:
        return []
    found = []
    for i, w in enumerate(words):
        if w["text"] != tokens[0]:
            continue
        span = words[i:i+len(tokens)]
        if [a["text"] for a in span] != tokens:
            continue
        left = min(a["box"][0] for a in span)
        for a, b in zip(span, span[1:]):
            h = a["box"][3]-a["box"][1]
            if a["line"] == b["line"]:
                if not -.15*h <= b["box"][0]-a["box"][2] <= h:
                    break
            elif not (multiline and 0 < centre(b, 1)-centre(a, 1) < 1.8*h
                      and b["box"][0]-left <= 1.5*h):
                break
        else:
            found.append(span)
    return found[0] if len(found) == 1 else []


def sentence_check(words, chunk, s, page):
    text = chunk["text"][s["start"]:s["end"]]
    span = phrase(words, text, True)
    if not span:
        return "no_unique_native_sentence"
    if not supported(span):
        return "word_ocr"
    for w in span:
        if not any(v.overlap(w["box"], local_evidence.box_in_page(line["box"], page)) for line in s["lines"]):
            return "sentence_position"
        if re.search("[0-9]", w["text"]):
            status = w["print"]["status"]
            if status != "clear":
                return status
    return dict(start=s["start"], end=s["end"], words=span, literals=s["literals"])


def header_row(words, title, cols):
    """Require a unique ordered header row, even when its words recur in prose."""
    top = bounds(title)
    anchors = []
    first = cols[0]["text"].split()[0]
    for start in words:
        if start["text"] != first or not 0 < start["box"][1]-top[3] <= 80:
            continue
        band = [w for w in words if abs(w["box"][1]-start["box"][1]) <= 4]
        headers = [phrase(band, c["text"]) for c in cols]
        if not all(headers) or any(not supported(span) for span in headers):
            continue
        boxes = [bounds(span) for span in headers]
        if any(a[2] >= b[0] for a, b in zip(boxes, boxes[1:])):
            continue
        if headers[0][0] is start:
            anchors.append(headers)
    return anchors[0] if len(anchors) == 1 else []


def table_anchor(words, grid):
    if grid["notes"]:
        return "notes"
    title = phrase(words, grid.get("title"))
    if not title or not supported(title):
        return "title"
    cols = grid["columns"][1:]
    if not cols or any(c["status"] != "read" for c in cols):
        return "column_status"
    headers = header_row(words, title, cols)
    if not headers:
        return "header_path"
    boxes = [bounds(part) for part in headers]
    if any(a[2] >= b[0] for a, b in zip(boxes, boxes[1:])):
        return "header_order"
    top = bounds(title)
    if any(not 0 < b[1]-top[3] <= 80 or abs(b[1]-boxes[0][1]) > 4 for b in boxes):
        return "header_geometry"
    # A prose deck spanning the title margin may precede the column headers.
    # A second tier or an unassigned unit line cannot be disambiguated.
    between = defaultdict(list)
    for w in words:
        if top[3] < centre(w, 1) < min(b[1] for b in boxes) and top[0]-2 <= centre(w, 0) <= boxes[-1][2]+10:
            between[tuple(w["line"])].append(w)
    for line in between.values():
        deck = " ".join(w["text"] for w in line)
        if (len(line) < 5 or not supported(line) or abs(bounds(line)[0]-top[0]) > 5
                or not re.fullmatch(r"[a-zA-Z ,.'’!?-]+", deck) or local_evidence.UNIT.search(deck)):
            return "extra_header_or_note"
    return title, headers


def cell_check(words, anchor, grid, rows, i, j):
    cell = rows[i][j]
    text = cell.get("text") or ""
    if cell["status"] != "read" or cell.get("kind") != "number":
        return "unread_or_non_numeric"
    if "," in text:
        return "grouping"
    if not re.fullmatch(r"[-−]?[0-9]+(?:\.[0-9]+)?%?", text):
        return "format"
    if not SIGNED.match(text) and any(SIGNED.match(r[j].get("text") or "") for r in rows):
        return "mixed_sign"
    if isinstance(anchor, str):
        return anchor
    title, headers = anchor
    label = rows[i][0]
    header = headers[j-1]
    column = grid["columns"][j]["text"]
    if label["status"] != "read":
        return "row_status"
    if not local_evidence.UNIT.search(label["text"]+" "+column):
        return "unit"
    row = phrase(words, label["text"])
    if not row or not supported(row):
        return "row_label"
    a, b = bounds(row), bounds(header)
    x, y = (b[0]+b[2])/2, (a[1]+a[3])/2
    if a[0] >= bounds(headers[0])[0] or a[2] > bounds(headers[0])[0] or a[1] <= b[3]:
        return "row_geometry"
    h = a[3]-a[1]
    hits = [w for w in words if abs(centre(w, 1)-y) < .6*h and abs(centre(w, 0)-x) < 1.35*h]
    if len(hits) != 1 or hits[0]["text"] != text:
        return "intersection"
    value = hits[0]
    if not supported(hits):
        return "value_ocr"
    status = value.get("print", {}).get("status", "missing_marks")
    if status != "clear":
        return status
    # Every intervening numeric row must reproduce that column's printed order.
    above = sorted((w for w in words if abs(centre(w, 0)-x) < 1.35*h and
                    b[3] < centre(w, 1) < y-.6*h), key=lambda w: centre(w, 1))
    if [w["text"] for w in above] != [r[j].get("text") for r in rows[:i]] or not supported(above):
        return "competing_header_or_row"
    if any(local_evidence.MARK.search(w["text"]) for w in title+header+row):
        return "footnote"
    return dict(grid=grid["ref"], row=i, column=j, title=title, header=header, label=row, value=value)


def assess(group, reading, page):
    words = reading.get("words", [])
    grids = defaultdict(list)
    for c, old in group:
        if c["grid"]:
            grids[c["grid"]["ref"]].extend(c["grid"]["rows"])
    decisions = []
    for c, old in group:
        errors, cells, sentences = Counter(), [], []
        grid = c["grid"]
        if grid:
            anchor = table_anchor(words, grid)
            prior = {(a["row"], a["column"]) for a in old.get("cells", [])}
            for i, row in enumerate(grid["rows"], grid["row_start"]):
                for j in range(1, len(row)):
                    hit = ("previous" if (i, j) in prior else reading.get("gap") or
                           cell_check(words, anchor, grid, grids[grid["ref"]], i, j))
                    if isinstance(hit, str):
                        errors[hit] += 1
                    else:
                        cells.append(hit)
        for s in old["sentences"]:
            if s["status"] != "numeric_agreement":
                continue
            hit = reading.get("gap") or sentence_check(words, c, s, page)
            if isinstance(hit, str):
                errors[hit] += 1
            else:
                sentences.append(hit)
        decisions.append(dict(chunk_id=c["chunk_id"], ordinal=c["ordinal"], role=c["role"], type=c["type"],
                              page=c["pdf_page"], route=page["route"] or "native",
                              previous=bool(old["eligible"] or old.get("label_wording") or old["table_values"]),
                              cells=cells, sentences=sentences, withheld=dict(errors)))
    return decisions


def load(folder, baseline):
    identity, doc, records, raw = v.inputs(folder)
    root = v.parse.HOME / "verification"
    require(baseline.resolve().parent == root.resolve() and not root.is_symlink(), "Invalid comparison location")
    manifest = (baseline / "manifest.json").read_bytes()
    m = json.loads(manifest)
    require(m["recipe"] == "local-evidence-2" and m["source"] == doc["source_sha256"]
            and m["chunk_manifest"] == identity and m["parse_id"] == doc["parse_id"]
            and m["worker"] == v.isolation.bundle(verify=True)[1], "Wrong comparison or helper")
    for mod in (v, local_evidence, refine_verification):
        file = Path(mod.__file__)
        require(m["code"][file.name] == file_digest(file), "Comparison recipe drift")
    data = (baseline / "verification.jsonl").read_bytes()
    require(digest(data) == m["artifacts"]["verification.jsonl"]
            and file_digest(baseline / "report.md") == m["artifacts"]["report.md"], "Changed baseline")
    rows = [json.loads(line) for line in data.splitlines()]
    selected = [c for c in records if c["role"] in ("review_only", "passage")]
    require(m["totals"] == {k: refine_verification.summary([r for r in rows if r["role"] == k])
                            for k in ("review_only", "passage")}, "Baseline totals changed")
    groups = defaultdict(list)
    for c, old in zip(selected, rows, strict=True):
        require(all(old[k] == c[k] for k in ("chunk_id", "role", "ordinal", "type", "page_digest",
                                              "pdf_page", "text_digest", "metadata_digest")), "Changed membership")
        if c["type"] == "table" and c["grid"] or any(s["status"] == "numeric_agreement" for s in old["sentences"]):
            groups[c["pdf_page"]].append((c, old))
    return digest(manifest), m, doc, raw, groups


def results(rows):
    hits = [r for r in rows if r["cells"] or r["sentences"]]
    return dict(cells=sum(len(r["cells"]) for r in hits), table_chunks=sum(bool(r["cells"]) for r in hits),
                sentences=sum(len(r["sentences"]) for r in hits),
                sentence_chunks=sum(bool(r["sentences"]) for r in hits),
                new_chunks=sum(not r["previous"] for r in hits), existing_enriched=sum(r["previous"] for r in hits))


def report(rows, totals, pages):
    lines = ["# Local financial recovery", "",
             "A verified cell requires its row, column, title, unit, native glyphs, crop OCR and mark check.",
             "Unsigned values attest printed digits only. No positive polarity, calculation or complete table is implied.",
             "This supplement leaves the reader and earlier verification unchanged.", "",
             f"Pages targeted {len(pages)} · gaps {sum('gap' in p for p in pages.values())}", "",
             "| Measure | Review only | Passage |", "|---|---:|---:|"]
    for key, value in totals["review_only"].items():
        lines.append(f"| {key.replace('_', ' ').capitalize()} | {value} | {totals['passage'][key]} |")
    lines.extend(["", "## Per chunk", "", "| Chunk | PDF page | Cells | Sentences | First reason per withheld item |",
                  "|---:|---:|---:|---:|---|"])
    for row in rows:
        gaps = ", ".join(f"{k} {n}" for k, n in sorted(row["withheld"].items()))
        lines.append(f"| {row['ordinal']} | {row['page']} | {len(row['cells'])} | {len(row['sentences'])} | {gaps} |")
    return "\n".join(lines).encode()


def export(folder, baseline):
    identity, m, doc, raw, groups = load(folder, baseline)
    worker = v.isolation.bundle(financial=True)[1]
    header = dict(count=len(doc["pages"]), source=m["source"], policy=v.isolation.POLICY)
    rows, pages = [], {}
    for n, group in sorted(groups.items()):
        page = doc["pages"][n-1]
        require(page["page"] == n and page["status"] in ("ready", "partial"), "Invalid page")
        try:
            data, _ = v.isolation.run(raw, n, financial=True, manifest=header, expected_worker=worker)
            reading = json.loads(data)
        except v.isolation.PageFailure:
            reading = {"gap": "worker_failed"}
        if "gap" not in reading:
            require(reading["image"] == m["pages"][str(n)]["image"] == (page["api"] or {}).get("image_sha256")
                    and reading["route"] == (page["route"] or "native"), "Page identity drift")
        pages[str(n)] = {k: val for k, val in reading.items() if k != "words"}
        pages[str(n)]["reading_digest"] = digest(canonical(reading))
        decisions = assess(group, reading, page)
        rows.extend(decisions)
        print(n, results(decisions), dict(sum((Counter(d["withheld"]) for d in decisions), Counter())), flush=True)
    require(load(folder, baseline)[0] == identity and v.isolation.bundle(financial=True)[1] == worker,
            "Inputs changed during recovery")
    keys = [(r["page"], a["grid"], a["row"], a["column"]) for r in rows for a in r["cells"]]
    require(len(keys) == len(set(keys)), "Duplicate cell")
    totals = {role: results([r for r in rows if r["role"] == role]) for role in ("review_only", "passage")}
    files = {"report.md": report(rows, totals, pages),
             "recovery.jsonl": b"".join(canonical(r)+b"\n" for r in rows)}
    files["manifest.json"] = v.parse.encoded(dict(recipe="financial-recovery-1", baseline=identity,
        source=m["source"], parse_id=m["parse_id"], worker=worker, code=file_digest(Path(__file__)),
        pages=pages, totals=totals, artifacts={k: digest(val) for k, val in files.items()}))
    root = v.parse.HOME / "verification"
    dest = Path(tempfile.mkdtemp(dir=root, prefix=".building-"))
    for name, val in files.items():
        with (dest/name).open("xb") as stream:
            stream.write(val)
        require(file_digest(dest/name) == digest(val), "Failed recovery write")
    target = root / dest.name.removeprefix(".building-")
    dest.rename(target)
    return target, totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chunks", type=Path)
    cli.add_argument("baseline", type=Path)
    args = cli.parse_args()
    try:
        print(export(args.chunks, args.baseline))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        cli.error(f"Recovery withheld. Check the active export, matching comparison and signed helpers. {error}")
