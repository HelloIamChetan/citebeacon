"""Offline Phase 2 export from the current standalone page-parse-3 receipt."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

from ..chunking import CHUNKER, COUNTING_METHOD, chunk_text, token_count, verify_coverage
from ..inspection_artifacts import canonical, digest, file_digest
from . import entities, parse

TARGET = 256
RECIPE = dict(chunker=CHUNKER, counting=COUNTING_METHOD, target=TARGET,
              partition="magazine-2", metadata="editorial-join-1")
ENTITY_RECIPE = dict(RECIPE, partition="magazine-entities-1", metadata="editorial-entities-1")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def load_bundle(folder: Path) -> tuple[dict, dict]:
    root = parse.ROOT.resolve()
    folder = folder.resolve()
    require(folder.is_relative_to(root), "Select a local parse under outputs/pdf-reader/parses")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    raw = (folder / "manifest.json").read_bytes()
    require(receipt["job"] == folder.name and digest(raw) == receipt["manifest"], "Wrong parse receipt")
    manifest = json.loads(raw)
    data = (folder / "document.json").read_bytes()
    artifacts = manifest["artifacts"]
    require(digest(data) == artifacts["document.json"], "Document digest mismatch")
    for name in ("metadata.json", "document.md", "usage.json"):
        require(file_digest(folder / name) == artifacts[name], f"Changed parse artifact {name}")
    doc = json.loads(data)
    version = doc["version"]
    require(doc["schema"] == "page-parse-3" and len(version) == 64
            and all(c in "0123456789abcdef" for c in version), "Unsupported parse version")
    pointer = folder.parent / (version + ".json")
    require(json.loads(pointer.read_bytes()) == receipt, "Select the active parse for this version")
    require(all(doc[k] == manifest[k] for k in
                ("schema", "collection", "version", "source_sha256", "parse_id", "recipe"))
            and file_digest(folder / "original.pdf") == receipt["source"] == doc["source_sha256"]
            and receipt["parse"] == doc["parse_id"] == parse.ed.identity(
                "parse", {k: v for k, v in doc.items() if k != "parse_id"})
            and manifest["page_digests"] == [digest(canonical(p)) for p in doc["pages"]],
            "Inconsistent parse identity or page digests")
    parse.validate_document(doc)
    return doc, receipt


def owner(block: dict) -> tuple:
    return block["article"], block.get("inferred_article"), block["section"], block["method"]


def can_pack(page: dict, left: dict, right: dict) -> bool:
    if (left["type"] != "paragraph" or right["type"] != "paragraph"
            or owner(left) != owner(right) or not (left["article"] or left.get("inferred_article"))):
        return False
    regions = page["classification"]["regions"]
    if page["method"] == "openai_vision":
        return not regions
    x, y, r, bottom = left["lines"][-1]["box"]
    a, top, b, low = right["lines"][0]["box"]
    height = bottom - y
    continuation = (right["text"][:1].islower() and not left["text"].rstrip().endswith((".", "?", "!"))
                    and abs(low - top - height) < 0.15 * height)
    if top < y:
        # Adjacent columns, a shared top baseline and an unfinished sentence.
        # Reject jumps past a missing line, graphic, advertisement or intervening column.
        if (regions or not continuation or len(left["lines"]) < 3
                or not 0 < a - left["box"][2] < 3 * height
                or not any(abs(block["box"][1] - top) < height / 2
                           and block["type"] == "paragraph" and owner(block) == owner(left)
                           and block["box"][0] < r and block["box"][2] > x
                           for block in page["blocks"][:left["order"]])):
            return False
        gutter = left["box"][2]
        return not any(
            (end > x and start < gutter and high < bottom + height and low_y > y)
            or (end > gutter and start < b and high < bottom and low_y > top)
            for _, (start, high, end, low_y) in page["excluded"]
        )
    if min(r, b) <= max(x, a) or top - bottom > 2 * height:
        return False
    if regions and (not continuation or not -0.1 * height <= top - bottom <= 0.5 * height):
        return False
    # A decorative initial beside both lines does not interrupt their shared width.
    obstacles = page["excluded"] + [("advertisement", region["box"]) for region in regions]
    for kind, (start, hi, end, lo) in obstacles:
        if lo <= bottom or hi >= top or end <= min(x, a) or start >= max(r, b):
            continue
        if (kind == "line" and continuation and hi < y and lo >= low
                and abs(end - x) < 0.01 and x > a and top - bottom < height / 4):
            continue
        return False
    if top - bottom > 0.7 * height and not continuation:
        return False
    return True


def passages(page: dict, grid_blocks: set[str], catalog=None):
    """Partition each contiguous run, mapping cuts back to exact block ranges."""
    runs = []
    previous = None
    for block in page["blocks"]:
        if (not previous or previous["id"] in grid_blocks or block["id"] in grid_blocks
                or not can_pack(page, previous, block)):
            runs.append([])
        runs[-1].append(block)
        previous = block
    for run, blocks in enumerate(runs):
        base = blocks[0]["start"]
        text = "\n".join(b["text"] for b in blocks)
        boundaries = [b["start"] - base for b in blocks[1:]]
        spans = catalog.spans(text, boundaries) if catalog else [(0, len(text))]
        for left, right in spans:
            segment = text[left:right]
            parts = chunk_text(segment, TARGET)
            verify_coverage(segment, parts)
            for part in parts:
                slices = []
                for block in blocks:
                    start = max(base + left + part.start, block["start"])
                    end = min(base + left + part.end, block["end"])
                    if start < end:
                        slices.append(dict(block=block["id"], start=start, end=end,
                                           box=block["box"], type=block["type"]))
                if slices:
                    yield (run, left), slices


def grids(page: dict):
    for i, figure in enumerate(page["figures"]):
        yield f"figures/{i}", figure
    for i, table in enumerate(page["structures"]):
        def cells(row):
            return [dict(text=text, status="inferred", blocks=row["blocks"]) for text in row["cells"]]
        yield f"structures/{i}", dict(type="table", status=table["status"], notes=[],
                                      columns=cells(table["header"]), rows=list(map(cells, table["rows"])))


def render_row(row: list) -> str:
    def display(cell):
        if cell["status"] == "unread" or not cell.get("text"):
            return "[unread]"
        return cell["text"] + (" [sign?]" if cell.get("sign_unverified") else "")
    return " | ".join(map(display, row))


def row_groups(grid: dict, *, single=False):
    header = [grid.get("title"), render_row(grid["columns"]), *grid["notes"]]
    prefix = "\n".join(str(s) for s in header if s)
    lines, start = [], 0
    for i, row in enumerate(grid["rows"]):
        line = render_row(row)
        if lines and (single or token_count("\n".join([prefix, *lines, line])) > TARGET):
            yield start, i, "\n".join([prefix, *lines])
            start, lines = i, []
        lines.append(line)
    yield start, len(grid["rows"]), "\n".join([prefix, *lines])


def fields(records: dict) -> dict:
    return {key: {k: field[k] for k in ("id", "value", "status", "precision", "filter_only") if k in field}
            for key, field in records.items()}


def editorial(article: dict | None) -> dict | None:
    if not article:
        return None
    return dict(id=article["id"], pages=article["pages"], inferred_pages=article["inferred_pages"],
                fields=fields(article["fields"]), suggested_authors=article["suggested_authors"])


def verified(record: dict) -> str | None:
    if record["status"] == "verified" and not record.get("filter_only"):
        return record["value"]
    return None


def attach(doc: dict, page: dict, articles: dict, section_map: dict, block: dict | None, recipe=RECIPE) -> dict:
    article = candidate = section = None
    if block:
        if block["article"]:
            article = articles[block["article"]]
            require(page["page"] in article["pages"], "Article page mismatch")
        if block.get("inferred_article"):
            candidate = articles[block["inferred_article"]]
            require(not article and page["page"] in candidate["inferred_pages"], "Ambiguous continuation")
        if block["section"]:
            section = section_map[block["section"]]
            require(article and section["article"] == article["id"] and not section["parent"],
                    "Unsupported section hierarchy")
    return dict(recipe=recipe, collection=doc["collection"], version=doc["version"],
                parse_id=doc["parse_id"], source_sha256=doc["source_sha256"],
                document=fields(doc["fields"]), article=editorial(article),
                inferred_article=editorial(candidate), section=section,
                pdf_page=page["page"], printed_page=page["printed_label"],
                page_digest=digest(canonical(page)), method=page["method"],
                image_sha256=(page["api"] or {}).get("image_sha256"),
                page_status=page["status"], quality_flags=page["flags"],
                previous_chunk_id=None, next_chunk_id=None)


def build(doc: dict, *, recipe=RECIPE) -> tuple[list, dict]:
    require(recipe in (RECIPE, ENTITY_RECIPE), "Invalid chunk recipe")
    catalog = entities.Catalog(doc["pages"], grids) if recipe == ENTITY_RECIPE else None
    articles = {a["id"]: a for a in doc["articles"]}
    sections = {s["id"]: s for s in doc["sections"]}
    chunks, dispositions = [], defaultdict(list)
    for page in doc["pages"]:
        blocks = {b["id"]: b for b in page["blocks"]}
        if not blocks:
            require(not page["figures"] and not page["structures"], "Figure on excluded page")
            continue
        cursor = {k: b["start"] for k, b in blocks.items()}
        tables = list(grids(page))
        dependencies = defaultdict(list)
        for ref, grid in tables:
            for row in [grid["columns"], *grid["rows"]]:
                for cell in row:
                    for key in cell.get("blocks", []):
                        dependencies[key].append(ref)
                    for part in cell.get("evidence", []):
                        if "block" in part:
                            dependencies[part["block"]].append(ref)
        previous_run = None
        for run, slices in passages(page, set(dependencies), catalog):
            first = blocks[slices[0]["block"]]
            meta = attach(doc, page, articles, sections, first, recipe)
            texts = []
            for part in slices:
                key, start, end = part["block"], part["start"], part["end"]
                require(owner(first) == owner(blocks[key]) and cursor[key] == start < end <= blocks[key]["end"],
                        "Invalid ownership or overlapping source slices")
                cursor[key] = end
                texts.append(page["text"][start:end])
            kind = "prose" if first["type"] == "paragraph" else first["type"]
            meta["grid_refs"] = sorted({ref for s in slices for ref in dependencies[s["block"]]})
            entry = make_chunk(meta, kind, "\n".join(texts), slices, None, len(chunks))
            for part in slices:
                dispositions[part["block"]].append(entry["chunk_id"])
            if previous_run == run:
                chunks[-1]["next_chunk_id"] = entry["chunk_id"]
                entry["previous_chunk_id"] = chunks[-1]["chunk_id"]
            chunks.append(entry)
            previous_run = run
        require(all(cursor[k] == b["end"] for k, b in blocks.items()), "Incomplete page coverage")
        for ref, grid in tables:
            # Figure records without explicit ownership cannot inherit a page byline.
            meta = attach(doc, page, articles, sections, None, recipe)
            kind = "chart" if "chart" in grid["type"] else "table"
            single = catalog and kind == "table" and any(entities.columns(grid))
            if single:
                meta["entity_rows"] = True
            for start, end, text in row_groups(grid, single=single):
                group = dict(ref=ref, row_start=start, row_end=end,
                             **{**grid, "rows": grid["rows"][start:end]})
                chunks.append(make_chunk(meta, kind, text, [], group, len(chunks)))
    for entry in chunks:
        if catalog:
            entry["entities"] = catalog.tags(entry["text"])
        entry["metadata_digest"] = digest(canonical(metadata(entry)))
    require(len({c["chunk_id"] for c in chunks}) == len(chunks), "Duplicate chunk identity")
    return chunks, dispositions


def make_chunk(meta, kind, text, slices, grid, index):
    identity = [meta["recipe"], meta["parse_id"], meta["pdf_page"], slices,
                grid and [grid["ref"], grid["row_start"], grid["row_end"]]]
    context = [verified(meta["document"]["publication"])]
    if meta["article"]:
        context.extend(verified(meta["article"]["fields"][k]) for k in ("title", "subtitle", "category"))
    if meta["section"]:
        context.append(verified(meta["section"]["heading"]))
    count = token_count(text)
    if count > TARGET:
        role = "oversized_indivisible"
    elif meta.get("grid_refs"):
        role = "grid_source"
    elif grid or meta["method"] == "openai_vision" or meta["inferred_article"]:
        role = "review_only"
    elif kind not in ("prose", "caption", "sidebar", "list"):
        role = "structure"
    elif count < 12 and (not meta["article"] or "possible_chart_or_table" in meta["quality_flags"]):
        role = "fragment"
    else:
        role = "passage"
    return dict(**meta, chunk_id=digest(canonical(identity)), ordinal=index + 1, type=kind,
                role=role, text=text, text_digest=digest(text.encode()), token_count=count,
                slices=slices, grid=grid, oversize=count > TARGET,
                search_preview="\n".join([x for x in context if x] + [text]) if role == "passage" else None)


def metadata(entry):
    return {k: v for k, v in entry.items() if k not in ("text", "search_preview", "metadata_digest")}


def report(doc, chunks, dispositions):
    counts = [c["token_count"] for c in chunks]
    grids_by_page = [(page, ref, grid) for page in doc["pages"] for ref, grid in grids(page)]
    for page, ref, grid in grids_by_page:
        parts = [c["grid"] for c in chunks if c["pdf_page"] == page["page"]
                 and c["grid"] and c["grid"]["ref"] == ref]
        require(parts and [row for group in parts for row in group["rows"]] == grid["rows"]
                and all(group["columns"] == grid["columns"] for group in parts),
                "Grid reconstruction failed")
    return dict(chunks=len(chunks), blocks=len(dispositions), by_type=Counter(c["type"] for c in chunks),
                roles=Counter(c["role"] for c in chunks),
                pages=Counter(p["status"] for p in doc["pages"]),
                excluded={p["page"]: p["reason"] for p in doc["pages"] if not p["blocks"]},
                grid_count=len(grids_by_page), unread_cells=sum(
                    cell["status"] == "unread" for _, _, g in grids_by_page
                    for row in [g["columns"], *g["rows"]] for cell in row),
                tokens=dict(minimum=min(counts, default=0), maximum=max(counts, default=0),
                            mean=round(sum(counts) / max(1, len(counts)), 2)),
                oversized=[c["ordinal"] for c in chunks if c["oversize"]],
                missing_issue_fields=[k for k, v in doc["fields"].items() if v["status"] == "missing"],
                no_article=sum(not c["article"] and not c["inferred_article"] for c in chunks),
                inferred=sum(bool(c["inferred_article"]) for c in chunks),
                articles=[dict(id=a["id"], title=a["fields"]["title"]["value"],
                               missing=[k for k, v in a["fields"].items() if v["status"] == "missing"],
                               chunks=sum((c["article"] or {}).get("id") == a["id"] for c in chunks),
                               inferred=sum((c["inferred_article"] or {}).get("id") == a["id"] for c in chunks))
                          for a in doc["articles"]])


def reading_links(doc: dict, chunks: list) -> dict:
    """Derive navigation only. Never propagate heading ownership into figure evidence."""
    anchors = defaultdict(list)
    grids_by_title = defaultdict(set)
    by_block = defaultdict(list)
    for c in chunks:
        if c["grid"]:
            title = c["grid"].get("title")
            if title:
                grids_by_title[c["pdf_page"], title.strip()].add(c["grid"]["ref"])
        else:
            for part in c["slices"]:
                by_block[part["block"]].append(c)
    for page in doc["pages"]:
        if page["classification"]["regions"]:
            continue
        for block in page["blocks"]:
            if block["type"] in ("heading", "caption", "title"):
                anchors[page["page"], block["text"].strip()].append(block)
    links = defaultdict(list)
    for key, refs in grids_by_title.items():
        if len(refs) != 1 or len(anchors[key]) != 1:
            continue
        block = anchors[key][0]
        if not (block["article"] or block.get("inferred_article")):
            continue
        heading = by_block[block["id"]][0]
        parent = heading["article"] or heading["inferred_article"]
        title = parent["fields"]["title"]["value"]
        relation = "explicit" if heading["article"] else "inferred"
        for c in chunks:
            if c["pdf_page"] == key[0] and c["grid"] and c["grid"]["ref"] in refs:
                links[c["ordinal"]].append(
                    f"Exact heading match #{heading['ordinal']:04} · {title} ({relation} heading parent, navigation only)")
                links[heading["ordinal"]].append(f"Matching {c['type']} #{c['ordinal']:04}")
    for edge in doc["continuations"]:
        if edge["status"] != "inferred":
            continue
        sides = [[c for k in edge[side + "_blocks"] for c in by_block[k]
                  if c["type"] == "prose" and c["role"] in ("passage", "review_only")]
                 for side in ("source", "target")]
        if all(sides):
            first, second = sides[0][-1], sides[1][0]
            for here, there in ((first, second), (second, first)):
                links[here["ordinal"]].append(
                    f"Inferred article continuation · page {there['pdf_page']} #{there['ordinal']:04} "
                    f"({edge['rule']}, separate passages)")
    return links


def markdown(doc, chunks, summary):
    lines = ["# Magazine chunks", "", "Local inspection only. No embeddings or index.", "",
             " · ".join(f"{k} {v['value']} ({v['status']})" for k, v in doc["fields"].items() if v["value"]),
             "", f"{len(chunks)} records · {summary['blocks']} text blocks · {summary['grid_count']} grids",
             "", "Source slices are separated by newlines. Grid rows are rendered with repeated headers.",
             "An unread cell is unknown. [sign?] means the sign needs checking against the PDF.",
             "Article fields marked review_only and inferred links are unconfirmed. "
             "A fragment is short text with uncertain context.", ""]
    links = reading_links(doc, chunks)
    ids = {c["chunk_id"]: c["ordinal"] for c in chunks}
    lines.extend(["## Article navigation", "",
                  "Chunk numbers follow PDF order. Possible continuations are separate from explicit membership.", ""])
    for article in doc["articles"]:
        groups = []
        for key, label in (("article", "Direct"), ("inferred_article", "Inferred")):
            members = defaultdict(list)
            for c in chunks:
                if (c[key] or {}).get("id") == article["id"]:
                    members[c["pdf_page"]].append(c["ordinal"])
            for number, ordinals in members.items():
                groups.append(f"{label} [p. {number}](#pdf-page-{number}) · "
                              + ", ".join(f"#{i:04}" for i in ordinals))
        title = article["fields"]["title"]
        lines.extend([f"**{title['value']}** ({title['status']})  ", "  \n".join(groups), ""])
    page = None
    for c in chunks:
        if page != c["pdf_page"]:
            page = c["pdf_page"]
            lines.extend([f"## PDF page {page}", "",
                          f"{c['method']} · {c['page_status']} · {', '.join(c['quality_flags']) or 'no flags'}", ""])
        lines.extend([f"### {c['ordinal']:04} · {c['type']} · {c['role']} · {c['token_count']} tokens", ""])
        a = c["article"] or c["inferred_article"]
        if a:
            label = "Article" if c["article"] else "Possible continuation of"
            title = a["fields"]["title"]
            lines.extend([f"**{label}** {title['value']} ({title['status']})", ""])
            if c["article"]:
                for k in ("subtitle", "category", "authors"):
                    field = a["fields"][k]
                    if field["value"]:
                        lines.append(f"{k} {field['value']} ({field['status']})  ")
                if a["suggested_authors"]:
                    lines.append(f"Suggested writer {a['suggested_authors']['value']}  ")
        else:
            lines.append("No established article link.  ")
        lines.extend(note + "  " for note in links[c["ordinal"]])
        if c["section"]:
            lines.append(f"Section {c['section']['heading']['value']}  ")
        if c["grid"]:
            g = c["grid"]
            lines.append(f"{g['ref']} · rows {g['row_start'] + 1}–{g['row_end']} · {g['status']}  ")
        else:
            lines.append("Page offsets [start, end) " + ", ".join(
                f"[{s['start']}, {s['end']})" for s in c["slices"]) + "  ")
        lines.extend([f"Previous {ids.get(c['previous_chunk_id'], '—')} · Next {ids.get(c['next_chunk_id'], '—')} "
                      f"· ID `{c['chunk_id'][:12]}`", "", *("    " + line for line in c["text"].split("\n")), ""])
    return "\n".join(lines).encode()


def export(folder: Path, *, recipe=RECIPE) -> tuple[Path, dict]:
    doc, receipt = load_bundle(folder)
    chunks, dispositions = build(doc, recipe=recipe)
    summary = report(doc, chunks, dispositions)
    evidence = dict(document=doc["fields"], articles=doc["articles"], sections=doc["sections"],
                    continuations=doc["continuations"], block_chunks=dispositions,
                    chunks=[dict(**metadata(c), metadata_digest=c["metadata_digest"]) for c in chunks])
    artifacts = {
        "chunks.jsonl": b"".join(canonical(c) + b"\n" for c in chunks),
        "chunks.md": markdown(doc, chunks, summary),
        "chunk_metadata.json": parse.encoded(evidence),
        "chunking_report.json": parse.encoded(summary),
    }
    manifest = dict(recipe=recipe, receipt=receipt, artifacts={k: digest(v) for k, v in artifacts.items()})
    root = parse.HOME / "chunks"
    require(not root.is_symlink(), "Invalid chunk output directory")
    root.mkdir(mode=0o700, exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=root, prefix=".building-"))
    for name, data in {**artifacts, "manifest.json": parse.encoded(manifest)}.items():
        with (dest / name).open("xb") as out:
            out.write(data)
        require(file_digest(dest / name) == digest(data), f"Write verification failed for {name}")
    published = root / dest.name.removeprefix(".building-")
    dest.rename(published)
    return published, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Active Phase 1 job directory")
    try:
        path, result = export(parser.parse_args().folder, recipe=ENTITY_RECIPE)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        parser.error(f"Chunk export withheld. Check the active Phase 1 bundle and output folder. {exc}")
    print(path, result["chunks"], result["by_type"], result["roles"])
