"""Recheck a local magazine and compare evidence against its first verification."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import tempfile

from . import verification as v, local_evidence
from .chunks import require
from ..inspection_artifacts import canonical, digest, file_digest


def baseline(folder, identity, doc, worker, selected):
    require(folder.resolve().parent == (v.parse.HOME / "verification").resolve(), "Select a local baseline")
    raw = (folder / "manifest.json").read_bytes()
    m = json.loads(raw)
    require(m["worker"] == worker and m["recipe"] == v.RECIPE and m["chunk_manifest"] == identity
            and m["source"] == doc["source_sha256"] and m["parse_id"] == doc["parse_id"]
            and m["verifier"] == file_digest(Path(v.__file__)), "Baseline environment or input drift")
    data = (folder / "verification.jsonl").read_bytes()
    require(digest(data) == m["artifacts"]["verification.jsonl"]
            and file_digest(folder / "report.md") == m["artifacts"]["report.md"], "Changed baseline output")
    rows = [json.loads(line) for line in data.splitlines()]
    require([r["chunk_id"] for r in rows] == [c["chunk_id"] for c in selected]
            and set(m["pages"]) == {str(c["pdf_page"]) for c in selected}
            and m["totals"] == {role: v.counts([r for r in rows if r["role"] == role])
                               for role in ("passage", "review_only")}, "Baseline membership or totals changed")
    return digest(raw), m, rows


def compare_page(group, reading, receipt, saved, previous):
    require(all(receipt.get(k) == saved.get(k) for k in ("image", "pixels", "gap")),
            "Page image or worker drift. Comparison withheld.")
    rows = []
    for c in group:
        row = v.check(c, reading, receipt.get("gap"))
        accepted = [s["local_page_text"] for s in row["sentences"] if "local_page_text" in s]
        row["eligible"] = len(accepted)
        row["all_text_eligible"] = bool(accepted and row["status"] == "whole"
                                        and v.clean(" ".join(accepted)) == v.clean(c["text"]))
        rows.append(row)
    require(rows == previous, f"Baseline evidence drift on page {group[0]['pdf_page']}. Comparison withheld.")
    local_evidence.refine(group, rows, reading)
    for r, old in zip(rows, previous):
        r["before"] = old["eligible"]
        r["new_sentences"] = r["eligible"] - old["eligible"]
        r["numbers"] = sum(len(s["literals"]) for s in r["sentences"] if s.get("native_number"))
        r["table_values"] = sum(cell["status"] == "native_cell" for cell in r.get("cells", []))
    return rows


def summary(rows):
    before = {r["chunk_id"] for r in rows if r["before"]}
    after = {r["chunk_id"] for r in rows if r["eligible"]}
    tables = {r["chunk_id"] for r in rows if r["table_values"]}
    labels = {r["chunk_id"] for r in rows if r.get("label_wording")}
    return dict(records=len(rows), prose_before=len(before), prose_after=len(after),
                retained=len(before & after), added=len(after-before), lost=len(before-after),
                sentences_before=sum(r["before"] for r in rows), sentences_after=sum(r["eligible"] for r in rows),
                full_prose=sum(r["all_text_eligible"] for r in rows),
                pages=len({r["pdf_page"] for r in rows if r["eligible"]}),
                numeric_chunks=sum(bool(r["numbers"]) for r in rows),
                native_literals=sum(r["numbers"] for r in rows),
                numeric_agreement_sentences=sum(s["status"] == "numeric_agreement" for r in rows for s in r["sentences"]),
                label_wording=len(labels), article_links=sum("article_link" in r for r in rows),
                table_chunks=len(tables), native_cells=sum(r["table_values"] for r in rows),
                aligned_cells=sum(len(r.get("cells", [])) for r in rows),
                distinct_with_evidence=len(after | tables | labels))


def report(rows, totals, changed):
    lines = ["# Phase 2.5 · Local evidence comparison", "",
             "The same OCR readings reproduced the first decisions. Counts measure evidence coverage.",
             "A supported sentence does not establish a whole article. Labels describe visible wording only.",
             "Financial evidence requires positioned native text. Image-only figures remain diagnostic.",
             "Original roles and reader eligibility are unchanged.", "",
             "| Measure | Review only | Passage candidates |", "|---|---:|---:|"]
    for k, value in totals["review_only"].items():
        lines.append(f"| {k.replace('_', ' ').capitalize()} | {value} | {totals['passage'][k]} |")
    lines.extend(["", "Numeric chunks overlap prose. Article links are a subset of labels.",
                  "Aligned cells include any admitted cells. No chart values or authors inferred.",
                  f"OCR byte digests differing with identical prior decisions · {len(changed)}", "",
                  "## Review-only evidence by type", "", "| Type | Records | Prose | Label wording | Links | Table values |",
                  "|---|---:|---:|---:|---:|---:|"])
    review = [r for r in rows if r["role"] == "review_only"]
    for kind in sorted({r["type"] for r in review}):
        s = summary([r for r in review if r["type"] == kind])
        lines.append(f"| {kind} | {s['records']} | {s['prose_after']} | {s['label_wording']} | "
                     f"{s['article_links']} | {s['native_cells']} |")
    lines.extend(["", "## Per-chunk evidence", "", "| Chunk | PDF page | Role | Type | Sentences before → after | Evidence or gap |",
                  "|---:|---:|---|---|---:|---|"])
    for r in rows:
        details = [k for k in ("label_wording", "article_link", "numbers", "table_values") if r.get(k)]
        details.extend(sorted({s["status"] for s in r["sentences"]}))
        details.extend(sorted(r.get("cell_gaps", {})))
        lines.append(f"| {r['ordinal']} | {r['pdf_page']} | {r['role']} | {r['type']} | "
                     f"{r['before']} → {r['eligible']} | {', '.join(details) or r['reason']} |")
    return "\n".join(lines).encode()


def export(folder, original):
    identity, doc, records, pdf = v.inputs(folder)
    worker = v.isolation.bundle(verify=True)[1]
    selected = [c for c in records if c["role"] in ("review_only", "passage")]
    base, m, previous = baseline(original, identity, doc, worker, selected)
    header = dict(count=len(doc["pages"]), source=doc["source_sha256"], policy=v.isolation.POLICY)
    groups = defaultdict(list)
    for c in selected:
        groups[c["pdf_page"]].append(c)
    rows, pages, changed = [], {}, []
    for n, group in sorted(groups.items()):
        page = doc["pages"][n-1]
        require(page["page"] == n and page["status"] in ("ready", "partial"), "Invalid page membership")
        reading, receipt = v.read_page(pdf, header, worker, page)
        saved = m["pages"][str(n)]
        pages[str(n)] = receipt
        if saved.get("ocr") != receipt.get("ocr"):
            changed.append(n)
        rows.extend(compare_page(group, reading, receipt, saved, previous[len(rows):len(rows)+len(group)]))
        print("Checked", n, flush=True)
    require(v.inputs(folder)[0] == identity and v.isolation.bundle(verify=True)[1] == worker
            and baseline(original, identity, doc, worker, selected)[0] == base, "Inputs changed during verification")
    totals = {role: summary([r for r in rows if r["role"] == role]) for role in ("review_only", "passage")}
    files = {"report.md": report(rows, totals, changed),
             "verification.jsonl": b"".join(canonical(r) + b"\n" for r in rows)}
    manifest = dict(recipe="local-evidence-2", baseline=base, worker=worker, chunk_manifest=identity,
                    source=header["source"], parse_id=doc["parse_id"], pages=pages, totals=totals,
                    changed_ocr_digests=changed, artifacts={k: digest(data) for k, data in files.items()},
                    code={p.name: file_digest(p) for p in map(Path, (__file__, local_evidence.__file__, v.__file__))})
    files["manifest.json"] = v.parse.encoded(manifest)
    root = v.parse.HOME / "verification"
    require(not root.is_symlink(), "Invalid output root")
    dest = Path(tempfile.mkdtemp(dir=root, prefix=".building-"))
    for name, data in files.items():
        with (dest/name).open("xb") as stream:
            stream.write(data)
        require(file_digest(dest/name) == digest(data), "Write failed")
    target = root / dest.name.removeprefix(".building-")
    dest.rename(target)
    return target, totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chunks", type=Path)
    cli.add_argument("baseline", type=Path)
    args = cli.parse_args()
    try:
        result, totals = export(args.chunks, args.baseline)
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        cli.error(f"Comparison withheld. Check matching local exports and helper. {exc}")
    print(result, totals)
