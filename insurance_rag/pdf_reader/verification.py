"""Offline Phase 2.5. Compare an active chunk export with visible Apple Vision text."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tempfile

from ..inspection_artifacts import canonical, digest, file_digest
from . import chunks, isolation, parse
from .chunks import require

RECIPE = "local-page-text-1"
QUOTES = str.maketrans("‘’“”", "''\"\"")
END = re.compile(r"""[.!?]["']?$""")
ABBR = re.compile(r"(?i)\b(?:[a-z]|mr|mrs|ms|dr|prof|vs|inc|ltd|co|no|fig|etc|e\.g|i\.e)\.$")
RISK = re.compile(r"(?i)[^a-z\s.,'\"!?;:()]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
                  r"\w*teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion|crores?|lakhs?|rupees?|"
                  r"dollars?|per cent|percent|half|quarter|twice|double|triple|minus|plus|negative|positive)\b")
UNSAFE = {"incomplete_transcription", "possible_chart_or_table", "figure_unresolved",
          "unverified_relationships", "omitted_lines"}


def clean(text):
    return " ".join(text.translate(QUOTES).split())


def terminal(word):
    return END.search(word) and not ABBR.search(word)


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


class Reading:
    """Token positions retain line identity. Never concatenate the page in OCR order."""

    def __init__(self, lines: list, page: dict):
        self.page = page
        self.lines = lines
        self.words = []
        self.starts = defaultdict(list)
        self.next = {}
        self.prev = {}
        self.bad = set()
        require(isinstance(lines, list) and 0 < len(lines) <= 2000, "Missing OCR")
        for i, line in enumerate(lines):
            box, confidence = line["box"], line["confidence"]
            require(len(box) == 4 and all(type(v) in (int, float) and 0 <= v <= 1
                    for v in [*box, confidence]) and box[0] < box[2] and box[1] < box[3]
                    and isinstance(line["text"], str) and line["text"].strip(), "Invalid OCR")
            words = clean(line["text"]).split()
            self.words.append(words)
            for j, word in enumerate(words):
                self.starts[word].append((i, j))
            if confidence < 0.80:
                self.bad.add(i)
        for i, line in enumerate(lines):
            a = line["box"]
            h = a[3] - a[1]
            below = []
            for k, other in enumerate(lines):
                b = other["box"]
                if i == k or min(a[2], b[2]) <= max(a[0], b[0]):
                    continue
                height = b[3] - b[1]
                gap = b[1] - a[3]
                if overlap(a, b) and min(a[3], b[3]) - max(a[1], b[1]) > .35 * min(h, height):
                    self.bad.update((i, k))
                if b[1] > a[1] and gap <= 1.1 * max(h, height):
                    below.append((gap, k, height))
            if below:
                gap, k, height = min(below)
                if (.65 <= height / h <= 1.55 and gap >= -.35 * max(h, height)
                        and abs(lines[k]["box"][0] - a[0]) <= 2 * max(h, height)):
                    self.next[i] = k
                    self.prev.setdefault(k, []).append(i)

    def find(self, text: str):
        words = clean(text).split()
        if not words:
            return None
        found = []
        for i, j in self.starts[words[0]]:
            path = []
            for word in words:
                if j == len(self.words[i]):
                    if i not in self.next:
                        break
                    i, j = self.next[i], 0
                    if len(self.prev[i]) != 1:
                        break
                if self.words[i][j] != word:
                    break
                path.append((i, j))
                j += 1
            else:
                found.append(path)
                if len(found) > 1:
                    return None
        if not found or any(i in self.bad for i, _ in found[0]):
            return None
        return found[0]

    def aligned(self, chunk, path):
        if chunk["method"] != "native":
            return True
        width, height = self.page["width"], self.page["height"]
        for i in dict(path):
            a, b, c, d = self.lines[i]["box"]
            rect = [a*width, b*height, c*width, d*height]
            if not any(s["box"] and overlap(rect, s["box"]) for s in chunk["slices"]):
                return False
        return True

    def evidence(self, chunk, start, end, path):
        ids = list(dict(path))
        result = dict(start=start, end=end, lines=[
            dict(index=i, box=self.lines[i]["box"], confidence=self.lines[i]["confidence"]) for i in ids])
        text = clean(chunk["text"][start:end])
        i, j = path[0]
        before = self.words[i][:j]
        if not before and i in self.prev:
            before = self.words[self.prev[i][0]]
        if chunk["type"] != "prose":
            reason = "wording_only"
        elif UNSAFE.intersection(chunk["quality_flags"]):
            reason = "layout_or_completeness"
        elif len(path) < 8 or not re.match("[A-Z]", text) or not terminal(text):
            reason = "short_or_incomplete"
        elif RISK.search(text):
            reason = "quantity_or_symbol"
        elif (before and not terminal(before[-1])) or len(self.prev.get(i, ())) > 1:
            reason = "uncertain_start"
        else:
            result["local_page_text"] = " ".join(self.lines[k]["text"].split()[n] for k, n in path)
            reason = "local_page_text"
        result["status"] = reason
        return result


def check(chunk, reading, gap=None):
    row = {k: chunk[k] for k in ("chunk_id", "ordinal", "pdf_page", "page_digest", "role", "type",
                                 "method", "text_digest", "metadata_digest")}
    row.update(status="unresolved", sentences=[], reason=gap or "no_unique_aligned_match")
    if reading is None:
        return row
    if chunk["grid"]:
        grid = chunk["grid"]
        row["reason"] = "grid_associations_unverified"
        row["cell_matches"] = [[r, c] for r, cells in enumerate([grid["columns"], *grid["rows"]], -1)
                               for c, cell in enumerate(cells) if cell["status"] == "read"
                               and cell["text"] and cell.get("sign_unverified") is False
                               and reading.find(cell["text"])]
        return row
    text = chunk["text"]
    full = reading.find(text)
    if full and reading.aligned(chunk, full):
        row.update(status="whole", reason="wording_matched",
                   whole=reading.evidence(chunk, 0, len(text), full)["lines"])
    if chunk["type"] != "prose":
        return row
    start = 0
    for token in re.finditer(r"\S+", text):
        if not terminal(token.group()):
            continue
        end = token.end()
        start += len(text[start:end]) - len(text[start:end].lstrip())
        part = text[start:end]
        path = reading.find(part)
        if path and reading.aligned(chunk, path) and len(path) >= 8 and re.match("[A-Z]", part):
            row["sentences"].append(reading.evidence(chunk, start, end, path))
            if row["status"] != "whole":
                row.update(status="partial", reason="sentence_matched")
        start = end
    return row


def source_folder(job):
    require(re.fullmatch("[0-9a-f]{32}", job), "Invalid parse job")
    roots = (parse.ROOT, parse.ROOT / "pymupdf-vision", parse.ROOT / "ingest" / job)
    candidates = [root / job for root in roots if (root / job).is_dir()]
    require(len(candidates) == 1 and candidates[0].resolve() == candidates[0],
            "Missing, ambiguous or linked parse job")
    return candidates[0]


def inputs(folder):
    folder = folder.resolve()
    require(folder.parent == (parse.HOME / "chunks").resolve(), "Select a local chunk export")
    raw = (folder / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    receipt = manifest["receipt"]
    require(re.fullmatch("[0-9a-f]{32}", receipt["job"]) and manifest["recipe"] in (chunks.RECIPE, chunks.ENTITY_RECIPE),
            "Invalid job or chunk recipe")
    source = source_folder(receipt["job"])
    doc, active = chunks.load_bundle(source)
    require(active == receipt, "Wrong parse receipt")
    for name in ("chunks.jsonl", "chunks.md", "chunk_metadata.json", "chunking_report.json"):
        require(file_digest(folder / name) == manifest["artifacts"][name], "Changed chunk artifact")
    records, _ = chunks.build(doc, recipe=manifest["recipe"])
    require(digest(b"".join(canonical(c) + b"\n" for c in records)) == manifest["artifacts"]["chunks.jsonl"],
            "Reconstructed chunks differ")
    pdf = (source / "original.pdf").read_bytes()
    require(digest(pdf) == receipt["source"], "Changed PDF")
    return digest(raw), doc, records, pdf


def read_page(pdf, header, worker, page):
    try:
        data, _ = isolation.run(pdf, page["page"], manifest=header, verify=True, expected_worker=worker)
    except isolation.PageFailure:
        return None, {"gap": "page_worker_failed"}
    try:
        response = json.loads(data)
        if "gap" in response:
            return None, {"gap": "render_or_ocr_failed"}
        expected = page["api"]["image_sha256"] if page["method"] == "openai_vision" else None
        if response["image"] != expected:
            return None, {"gap": "image_mismatch"}
        reading = Reading(response["lines"], page)
        return reading, dict(pixels=response["pixels"], image=expected, ocr=digest(data))
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError):
        return None, {"gap": "invalid_or_empty_ocr"}


def counts(rows):
    totals = Counter(r["status"] for r in rows)
    totals["records"] = len(rows)
    totals["local_page_text"] = sum(bool(r["eligible"]) for r in rows)
    totals["sentences"] = sum(r["eligible"] for r in rows)
    totals["all_text_eligible"] = sum(r["all_text_eligible"] for r in rows)
    return dict(totals)


def report(rows, pages):
    lines = ["# Local verification", "",
             "Whole and partial measure wording agreement. Partial requires a matching sentence of eight or more words.",
             "Evidence counts only chunks with qualifying local prose. No authorship, figures or grids approved.",
             "These are offline results. Original records and answer eligibility are unchanged.", "",
             "| Group | Records | Whole | Partial | Unresolved | Evidence chunks | Evidence sentences | All text eligible |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("role", "type", "method"):
        for value in sorted({r[key] for r in rows}):
            group = [r for r in rows if r[key] == value and (key == "role" or r["role"] == "review_only")]
            if group:
                label = value if key == "role" else "Review only · " + value
                stats = Counter(counts(group))
                lines.append(f"| {label} | " + " | ".join(str(stats[k]) for k in
                             ("records", "whole", "partial", "unresolved", "local_page_text",
                              "sentences", "all_text_eligible")) + " |")
    lines.extend(["", f"Pages checked {len(pages)} · gaps {sum('gap' in p for p in pages.values())}",
                  "", "## Chunk decisions", "",
                  "| Chunk | Page | Role | Type | Wording | Evidence sentences | Details |",
                  "|---:|---:|---|---|---|---:|---|"])
    for r in rows:
        details = ", ".join(sorted({s["status"] for s in r["sentences"]})) or r["reason"]
        lines.append(f"| {r['ordinal']} | {r['pdf_page']} | {r['role']} | {r['type']} | "
                     f"{r['status']} | {r['eligible']} | {details} |")
    return "\n".join(lines).encode()


def export(folder: Path):
    identity, doc, records, pdf = inputs(folder)
    worker = isolation.bundle(verify=True)[1]
    header = dict(count=len(doc["pages"]), source=doc["source_sha256"], policy=isolation.POLICY)
    selected = defaultdict(list)
    for c in records:
        if c["role"] in ("review_only", "passage"):
            selected[c["pdf_page"]].append(c)
    rows, pages = [], {}
    for n, group in sorted(selected.items()):
        page = doc["pages"][n - 1]
        require(page["page"] == n and page["status"] in ("ready", "partial"), "Invalid page membership")
        reading, receipt = read_page(pdf, header, worker, page)
        pages[str(n)] = receipt
        for c in group:
            row = check(c, reading, receipt.get("gap"))
            accepted = [s["local_page_text"] for s in row["sentences"] if "local_page_text" in s]
            row["eligible"] = len(accepted)
            row["all_text_eligible"] = bool(accepted and row["status"] == "whole"
                                            and clean(" ".join(accepted)) == clean(c["text"]))
            rows.append(row)
        print("Page", n, receipt.get("gap", "checked"), flush=True)
    require(inputs(folder)[0] == identity and isolation.bundle(verify=True)[1] == worker,
            "Inputs changed during verification")
    totals = {role: counts([r for r in rows if r["role"] == role]) for role in ("review_only", "passage")}
    artifacts = {"verification.jsonl": b"".join(canonical(r) + b"\n" for r in rows),
                 "report.md": report(rows, pages)}
    manifest = dict(recipe=RECIPE, verifier=file_digest(Path(__file__)), worker=worker, chunk_manifest=identity,
                    source=header["source"], parse_id=doc["parse_id"], totals=totals, pages=pages,
                    artifacts={k: digest(v) for k, v in artifacts.items()})
    root = parse.HOME / "verification"
    require(not root.is_symlink(), "Invalid output directory")
    root.mkdir(mode=0o700, exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=root, prefix=".building-"))
    for name, data in {**artifacts, "manifest.json": parse.encoded(manifest)}.items():
        with (dest / name).open("xb") as out:
            out.write(data)
        require(file_digest(dest / name) == digest(data), "Verification write failed")
    target = root / dest.name.removeprefix(".building-")
    dest.rename(target)
    return target, totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    try:
        output, summary = export(cli.parse_args().folder)
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        cli.error(f"Verification withheld. Check the active export, signed helper and output folder. {exc}")
    print(output, summary)
