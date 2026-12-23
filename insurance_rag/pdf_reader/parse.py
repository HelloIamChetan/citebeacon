"""Standalone PyMuPDF parsing with opt-in OpenAI Vision. No indexing."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import uuid

from ..inspection_artifacts import canonical, digest, file_digest
from . import editorial as ed, isolation, figures, continuity, vision_parse
from .build_worker import HOME, versions
from .layout import POLICY, MAX_PAGES

ROOT = HOME / "parses"


def inspect(raw: bytes, progress=None, *, plan=False):
    data, worker = isolation.run(raw, parser=True)
    header = json.loads(data)
    if "error" in header:
        raise ValueError(isolation.REASONS[header["error"]])
    count = header["count"]
    if (
        type(count) is not int
        or not 1 <= count <= MAX_PAGES
        or header != dict(count=count, source=digest(raw), policy=POLICY)
    ):
        raise ValueError("Invalid source receipt")
    pages = []
    for n in range(1, count + 1):
        try:
            data, _ = isolation.run(raw, n, parser=True, manifest=header, expected_worker=worker)
            row = json.loads(data)
            if row["page"] != n or type(row["vision"]) is not bool:
                raise ValueError
            if "route" in row:
                if not plan:
                    row.pop("image")
                    row["skip"] = "OpenAI Vision not enabled"
            elif "skip" not in row:
                validate_observation(row)
        except isolation.WorkerError:
            raise
        except isolation.PageFailure as exc:
            row = dict(page=n, skip=str(exc), vision=None)
        except (KeyError, TypeError, AttributeError, ValueError, RecursionError, OverflowError):
            row = dict(page=n, skip="Invalid page geometry", vision=None)
        pages.append(row)
        if progress:
            progress(n, count)
    return dict(**header, worker=worker, pages=pages)


def validate_observation(row):
    w, h = row["width"], row["height"]
    if not (
        0 < w < 1e6
        and 0 < h < 1e6
        and 0 < len(row["lines"]) <= 12000
        and row["method"] == "native"
        and sum(len(r["text"]) for r in row["lines"]) <= 120000
    ):
        raise ValueError
    for line in row["lines"]:
        x, y, r, b = line["box"]
        if (
            not line["text"].isprintable()
            or not line["text"].strip()
            or not (-1 <= x < r <= w + 1 and -1 <= y < b <= h + 1)
            or not 0 <= line.get("confidence", 1) <= 1
        ):
            raise ValueError
    for kind, box in row["excluded"]:
        if (
            kind not in ("advertisement", "image", "outside", "line")
            or len(box) != 4
            or not all(map(math.isfinite, box))
        ):
            raise ValueError
        if kind == "advertisement":
            for line in row["lines"]:
                x, y, r, low = line["box"]
                if x < box[2] and r > box[0] and y < box[3] and low > box[1]:
                    raise ValueError
    for score in ("ink", "image"):
        if not 0 <= row["visual"][score] <= 1:
            raise ValueError


SCHEMA = "page-parse-3"


def recipe(report):
    return dict(
        policy=report["policy"],
        worker=report["worker"],
        tools=versions(True),
        classifier=ed.CLASSIFIER,
        visual=ed.VISUAL,
        editorial=ed.RULE,
        figures=figures.RULE,
        continuity=continuity.RULE,
        parser=digest(
            canonical(
                [
                    file_digest(Path(f))
                    for f in (
                        __file__,
                        ed.__file__,
                        isolation.__file__,
                        figures.__file__,
                        continuity.__file__,
                        vision_parse.__file__,
                    )
                ]
            )
        ),
    )


def make_document(report, collection):
    version = ed.identity("version", collection, report["source"])
    pages = []
    for n, row in enumerate(report["pages"], 1):
        if row.get("page") != n:
            raise ValueError("Invalid page map")
        try:
            if row.get("method") == "openai_vision" and not row.get("skip"):
                pages.append(vision_parse.assemble(row, version))
                continue
            if not row.get("skip"):
                validate_observation(row)
            pages.append(ed.assemble(row, version))
        except (ValueError, KeyError, ArithmeticError, TypeError, IndexError):
            pages.append(ed.assemble(dict(page=n, skip="Invalid page geometry"), version))
    for page in pages:
        if page["method"] == "native":
            for b in page["blocks"]:
                b["reader"] = "pymupdf"
    fields = ed.document_fields(version, pages, report["pages"])
    # Keep a sparse cover teaser in the transcript without listing the
    # same title as a separate article when it opens again inside.
    publication = fields["publication"]["value"]
    for p in pages[:5]:
        if (
            publication
            and p["method"] == "openai_vision"
            and len(p["text"].split()) < 40
            and any(b["text"] == publication for b in p["blocks"][:3])
        ):
            for b in p["blocks"]:
                if b["type"] == "title":
                    b["type"] = "heading"
            p["flags"].append("corroborated_cover_only")
    articles, sections, links = ed.articles_for(version, pages)
    for page in pages:
        ed.structures(page)
        obs = report["pages"][page["page"] - 1]
        page["route"] = obs.get("route")
        page["api"] = obs.get("api")
        page["prior_ad"] = obs.get("prior_ad")
        if page["prior_ad"]:
            page["classification"]["signals"] = ["prior_same_source_ad"]
        if page["method"] != "openai_vision":
            figures.extract(page, obs)
            for grid in page["figures"] + page["structures"]:
                grid["status"] = "inferred"
        page["edges"] = [
            dict(source=a["id"], target=b["id"], kind="reading_order_only")
            for a, b in zip(page["blocks"], page["blocks"][1:])
        ]
    continuity.enrich(pages, articles, links)
    continuity.flag_conflicts(pages)
    evidence_fields = list(fields.values()) + [f for a in articles for f in a["fields"].values()]
    evidence_fields.extend(a["suggested_authors"] for a in articles if a["suggested_authors"])
    for field in evidence_fields:
        field["methods"] = sorted({pages[r["page"] - 1]["method"] for r in field["evidence"]})
        if "openai_vision" in field["methods"] and field["value"] is not None:
            field.update(status="review_only", normalized=None)
    doc = dict(
        api=report.get("api"),
        schema=SCHEMA,
        collection=collection,
        version=version,
        source_sha256=report["source"],
        recipe=recipe(report),
        fields=fields,
        page_count=report["count"],
        pages=pages,
        articles=articles,
        sections=sections,
        continuations=links,
        offsets="unicode code points, page-local, half-open",
        separator="newline between blocks, outside quotes",
    )
    validate_document(doc)
    doc["parse_id"] = ed.identity("parse", doc)
    return doc


def validate_document(doc):
    def require(condition):
        if not condition:
            raise ValueError("Inconsistent source, evidence or reading order. Parse withheld.")

    pages = doc["pages"]
    require(len(pages) == doc["page_count"])
    blocks = {}
    for n, page in enumerate(pages, 1):
        require(page["page"] == n)
        require(bool(page["blocks"]) == (page["classification"]["action"] == "keep_editorial"))
        require(page["text"] == "\n".join(b["text"] for b in page["blocks"]))
        cursor = 0
        for index, b in enumerate(page["blocks"]):
            require(b["page"] == n and b["id"] not in blocks and b["order"] == index)
            require(
                b["start"] == cursor and b["end"] > cursor and b["text"] == page["text"][cursor : b["end"]]
            )
            blocks[b["id"]] = b
            for line in b["lines"]:
                require(cursor == line["start"] < line["end"] <= b["end"])
                if b["method"] == "openai_vision":
                    require(
                        page["method"] == b["method"] and line["box"] is None and page["api"]["image_sha256"]
                    )
                    cursor = line["end"] + 1
                    continue
                x, y, r, low = line["box"]
                for ad in page["classification"]["regions"]:
                    ax, ay, ar, ab = ad["box"]
                    require(r <= ax or ar <= x or low <= ay or ab <= y)
                cursor = line["end"] + 1
            require(cursor == b["end"] + 1)
        for table in page["structures"]:
            for row in [table["header"], *table["rows"]]:
                parts = [blocks[k] for k in row["blocks"]]
                require(all(b["page"] == n for b in parts))
                require(len(row["cells"]) == len(table["header"]["cells"]))
                if len(parts) > 1:
                    require([b["text"] for b in parts] == row["cells"])
        for figure in page["figures"]:
            require(
                figure["page"] == n
                and figure["method"] == page["method"]
                and (page["classification"]["label"] == "editorial" or page["method"] == "openai_vision")
            )
            for row in [figure["columns"], *figure["rows"]]:
                require(len(row) == len(figure["columns"]))
                for cell in row:
                    require(bool(cell["evidence"]) == (cell["status"] == "read"))
                    for part in cell["evidence"]:
                        if page["method"] == "openai_vision":
                            require(
                                part["image_sha256"] == page["api"]["image_sha256"]
                                and part["text"] == cell["text"]
                            )
                            continue
                        require(figures.inside(page, part))
                        if "block" in part:
                            b = blocks[part["block"]]
                            require(
                                b["page"] == n
                                and part["text"]
                                == page["text"][part.get("start", b["start"]) : part.get("end", b["end"])]
                            )
    inferred = {}
    for link in doc["continuations"]:
        if link["status"] == "inferred":
            require(link["target"] == link["source"] + 1)
            for side in ("source", "target"):
                for key in link[side + "_blocks"]:
                    b = blocks[key]
                    require(
                        b["page"] == link[side]
                        and (b["article"] or b.get("inferred_article")) == link["article"]
                    )
                    if side == "target":
                        require(not b["article"] and key not in inferred)
                        inferred[key] = link["article"]
    require(inferred == {k: b["inferred_article"] for k, b in blocks.items() if b.get("inferred_article")})
    if doc["api"]:
        api = doc["api"]
        calls = api["calls"]
        # A separately approved parser revision can replace a failed page.
        # Keep both attempts in the export and count both charges.
        latest = {}
        for c in calls:
            if c["page"] in latest:
                old = latest[c["page"]]
                require(
                    old["outcome"] == "OpenAI Vision incomplete or invalid transcript"
                    and c["image_sha256"] == old["image_sha256"]
                    and c["parser_revision"] > old["parser_revision"]
                )
            latest[c["page"]] = c
        require(latest == {p["page"]: p["api"] for p in pages if p["api"]})
        require(
            len(calls) <= api["limit"]
            and len(set((c.get("parser_revision", 1), c["page"]) for c in calls)) == len(calls)
        )
        require(
            sum(c["ceiling_nano_usd"] for c in calls) == api["ceiling_nano_usd"] <= api["budget_nano_usd"]
        )
        require(sum(c.get("cost_nano_usd", 0) for c in calls) == api["cost_nano_usd"])
        require(all(p["method"] != "openai_vision" or p["api"]["outcome"] == "transcribed" for p in pages))
    fields = list(doc["fields"].values())
    for key, items in (("article", doc["articles"]), ("section", doc["sections"])):
        parents = {item["id"]: item for item in items}
        require(len(parents) == len(items))
        for item in items:
            require(all(b in blocks and blocks[b][key] == item["id"] for b in item["blocks"]))
            if key == "article":
                fields.extend(item["fields"].values())
                require(
                    item["inferred_pages"]
                    == sorted({blocks[k]["page"] for k, v in inferred.items() if v == item["id"]})
                )
                if item["suggested_authors"]:
                    require(item["fields"]["authors"]["status"] == "missing")
                    fields.append(item["suggested_authors"])
            else:
                fields.append(item["heading"])
                require(all(blocks[b]["article"] == item["article"] for b in item["blocks"]))
        for b in blocks.values():
            if b[key]:
                require(b[key] in parents and b["id"] in parents[b[key]]["blocks"])
    for field in fields:
        require((field["status"] in ("verified", "inferred", "review_only")) == (field["value"] is not None))
        for ref in field["evidence"]:
            b = blocks[ref["block"]]
            require(b["page"] == ref["page"] and b["start"] <= ref["start"] < ref["end"] <= b["end"])


def escape(text):
    import html
    import re

    text = html.escape(text, quote=False)
    text = re.sub(r"([\\\x60*_{}\[\]<>#|~])", r"\\\1", text)
    return re.sub(r"^([+!-])(?=\s)", r"\\\1", text)


def render_figure(figure):
    def display(c):
        if c["status"] != "read" and c["status"] != "derived":
            return "*" + c["status"] + "*"
        return escape(c["text"]) + (" †" if c.get("sign_unverified") else "")

    kind = "Chart labels" if figure["type"].endswith("chart") else "Table"
    lines = [f"#### {kind} · PDF page {figure['page']}", ""]
    if figure.get("title"):
        lines.extend(["**" + escape(figure["title"]) + "**", ""])
    if figure["type"] == "stacked_table":
        lines.extend(["Selected columns only. Symbols and graphical ratings are omitted.", ""])
    if any(c.get("sign_unverified") for row in figure["rows"] for c in row):
        lines.extend(["† Check signs and decimal points against the original.", ""])
    for row in [figure["columns"], *figure["rows"]]:
        lines.append("| " + " | ".join(map(display, row)) + " |")
        if row is figure["columns"]:
            lines.append("|" + " --- |" * len(row))
    lines.append("")
    if figure["notes"]:
        lines.extend([escape(" ".join(l["text"] for l in figure["notes"])), ""])
    return lines


def captured(figure, blocks):
    parts = [e for row in [figure["columns"], *figure["rows"]] for c in row for e in c["evidence"]]
    refs = {}
    for e in parts + figure["notes"]:
        if "block" in e:
            refs.setdefault(e["block"], set()).add(e.get("start"))
    # A header can also have been admitted as a line of prose. Suppress
    # that rendering only when the exact words and positions agree.
    if figure["type"] == "stacked_table":
        headers = [e for c in figure["columns"][2:] for e in c["evidence"]]
        for b in blocks:
            for line in b["lines"]:
                a, t, r, d = line["box"]
                words = sorted(
                    [e for e in headers if a <= figures.x(e) <= r and t <= figures.y(e) <= d], key=figures.x
                )
                text = b["text"][line["start"] - b["start"] : line["end"] - b["start"]]
                if text == " ".join(e["text"] for e in words):
                    refs.setdefault(b["id"], set()).add(line["start"])
    return [
        b["id"]
        for b in blocks
        if b["id"] in refs and (None in refs[b["id"]] or all(l["start"] in refs[b["id"]] for l in b["lines"]))
    ]


def markdown(doc):
    fields = doc["fields"]
    title = fields["publication"]["value"] or "PDF transcription"
    month = fields["issue_date"]["value"]
    if month and not fields["issue_date"]["filter_only"]:
        from .parse_worker import MONTHS

        title += " · " + MONTHS[int(month[5:]) - 1] + " " + month[:4]
    pages = doc["pages"]
    count = sum(bool(p["blocks"]) for p in pages)
    volume, issue = (fields[k]["value"] for k in ("volume", "issue_number"))
    lines = ["# " + escape(title), ""]
    if volume and issue:
        lines.extend([f"Volume {escape(volume)} · Issue {escape(issue)}", ""])
    lines.extend(
        [
            f"**{count} of {len(pages)} pages with text** · PyMuPDF"
            + (" + OpenAI Vision" if doc.get("api") else ""),
            "",
            "Page notes describe exclusions and uncertainty. Check Vision transcripts, figures and table labels against the original before using numbers.",
            "",
        ]
    )
    if doc["api"]:
        api = doc["api"]
        lines.extend(
            [
                f"**OpenAI Vision** · {len(api['calls'])} requests · USD {api['cost_nano_usd'] / 1e9:.9f} from reported usage · {api['unknown']} unpriced requests",
                "",
            ]
        )
    articles = {a["id"]: a for a in doc["articles"]}
    if articles:
        lines.extend(["## Identified articles", ""])
        for a in articles.values():
            name = escape(a["fields"]["title"]["value"])
            people = a["fields"]["authors"]["value"] or []
            credit = " — " + escape(", ".join(people)) if people else ""
            if people and a["fields"]["authors"]["status"] == "review_only":
                credit += " (Vision, review)"
            if a["suggested_authors"]:
                credit = " — " + escape(", ".join(a["suggested_authors"]["value"])) + " (suggested)"
            refs = ", ".join(
                f"[{n}](#pdf-page-{n})" + ("†" if n in a["inferred_pages"] else "")
                for n in a["reading_pages"]
            )
            lines.append(f"- {refs} · {name}{credit}")
        lines.extend(["", "† Likely continuation. Suggested authors and page links need review."])
        lines.append("")
    for p in pages:
        lines.extend([f"## PDF page {p['page']}", ""])
        c = p["classification"]
        method = {
            "native": "PyMuPDF",
            "openai_vision": "OpenAI Vision · review transcription",
            None: "Skipped",
        }[p["method"]]
        reason = p["reason"] or (
            "Detected promotional regions removed" if c["regions"] else "No ad rule matched"
        )
        lines.extend(
            [f"> {method} · {c['label'].capitalize()} · {c['confidence']} confidence · {escape(reason)}"]
        )
        if c["regions"]:
            lines.append(
                f"> Removed {len(c['regions'])} promotional areas. See document.json for coordinates."
            )
            for i, region in enumerate(c["regions"], 1):
                area = ", ".join(str(round(v)) for v in region["box"])
                lines.append(
                    f"> - Area {i} · ad excluded · {region['confidence']} confidence · verified boundary ({area} pt)"
                )
        if "possible_title_omission" in p["flags"]:
            lines.append("> This title may be missing a word compared with the contents page.")
        if "possible_credit_truncation" in p["flags"]:
            lines.append("> This byline may be truncated. Check the printed spelling.")
        if "figure_unresolved" in p["flags"] and p["method"] == "openai_vision":
            lines.append("> At least one figure had ambiguous rows or headings and was withheld.")
        if "incomplete_transcription" in p["flags"]:
            lines.append("> Vision reported missing or uncertain editorial content.")
        if "omitted_lines" in p["flags"]:
            lines.append("> Some lines could not be verified or were outside the text area.")
        if p["figures"]:
            lines.append("> Selected printed values are transcribed below. Other labels may be incomplete.")
        elif "unverified_relationships" in p["flags"]:
            lines.append(
                "> Possible table or chart. Numeric-only lines may be missing. Unpaired labels do not establish values."
            )
        inferred = next(
            (l for l in doc["continuations"] if l["target"] == p["page"] and l["status"] == "inferred"), None
        )
        if inferred:
            title = articles[inferred["article"]]["fields"]["title"]["value"]
            n = inferred["source"]
            lines.append(f"> Likely continuation of **{escape(title)}** from [page {n}](#pdf-page-{n}).")
        elif "unassigned_article" in p["flags"]:
            lines.append("> Article ownership unconfirmed. No byline inherited.")
        lines.append("")
        table_rows = {t["header"]["blocks"][0]: t for t in p["structures"]}
        cells = {bid for t in p["structures"] for row in [t["header"], *t["rows"]] for bid in row["blocks"]}
        inserts = {}
        for figure in p["figures"]:
            if figure["method"] == "openai_vision":
                continue
            ids = captured(figure, p["blocks"])
            if ids:
                inserts[ids[0]] = figure
                cells.update(ids)
            else:
                lines.extend(render_figure(figure))
            if figure["type"] == "stacked_table":
                table_rows = {k: t for k, t in table_rows.items() if not t.get("scope")}
        for b in p["blocks"]:
            if b["id"] in inserts:
                lines.extend(render_figure(inserts[b["id"]]))
            if b["id"] in table_rows:
                table = table_rows[b["id"]]
                if table.get("scope"):
                    lines.extend(
                        ["**Inferred label pairs only** · Other columns omitted from this table.", ""]
                    )
                for row in [table["header"], *table["rows"]]:
                    lines.append("| " + " | ".join(map(escape, row["cells"])) + " |")
                    if row == table["header"]:
                        lines.append("|" + " --- |" * len(row["cells"]))
                lines.append("")
            if b["id"] in cells:
                continue
            if lines[-1]:
                lines.append("")
            if b["type"] == "title":
                field = articles[b["article"]]["fields"]["title"]
                if field["evidence"][0]["page"] != b["page"]:
                    text = "### " + escape(b["text"])
                elif b["id"] == field["evidence"][0]["block"]:
                    text = "### " + escape(field["value"])
                else:
                    continue
            else:
                text = escape(" ".join(b["text"].splitlines()))
                if b["type"] in ("heading", "category", "credit"):
                    text = f"**{text}**"
                elif b["type"] in ("subtitle", "caption"):
                    text = f"*{text}*"
            lines.extend([text, ""])
        if p["method"] == "openai_vision":
            for figure in p["figures"]:
                lines.extend(render_figure(figure))
        if lines[-1]:
            lines.append("")
    return "\n".join(lines).encode()


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode()


def publish(raw, filename, report, root=ROOT, *, ingest=False):
    if digest(raw) != report["source"]:
        raise ValueError("Source changed. Restart parsing.")
    if report["policy"] != POLICY or report["worker"] != isolation.bundle(parser=True)[1]:
        raise ValueError("Parser build changed. Restart parsing.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or root.stat().st_mode & 0o077 or root.stat().st_uid != os.getuid():
        raise ValueError("Use an owner-only parse directory.")
    collection = ed.identity("collection", str(root.resolve()))
    doc = make_document(report, collection)
    pages = doc["pages"]
    counts = dict(
        pages=len(pages),
        words=sum(len(p["text"].split()) for p in pages),
        retained=sum(bool(p["blocks"]) for p in pages),
        articles=len(doc["articles"]),
        figures=figures.counts(pages),
        unresolved_figure_pages=[p["page"] for p in pages if "figure_unresolved" in p["flags"]],
        links=Counter(l["status"] for l in doc["continuations"]),
        review_authors=sum(a["fields"]["authors"]["status"] == "review_only" for a in doc["articles"]),
        verified_authors=sum(a["fields"]["authors"]["status"] == "verified" for a in doc["articles"]),
        suggested_authors=sum(bool(a["suggested_authors"]) for a in doc["articles"]),
        blocks=sum(len(p["blocks"]) for p in pages),
        methods=Counter(p["method"] for p in pages if p["method"]),
        outcomes=Counter(p["status"] for p in pages),
        classifications=Counter(p["classification"]["label"] for p in pages),
    )
    summary = dict(
        api=doc["api"],
        publication=doc["fields"]["publication"]["value"],
        issue_date=doc["fields"]["issue_date"]["value"],
        source_sha256=doc["source_sha256"],
        parse_id=doc["parse_id"],
        fields=doc["fields"],
        counts=counts,
        missing_fields=[k for k, f in doc["fields"].items() if f["status"] != "verified"],
        schema=SCHEMA,
        continuations=doc["continuations"],
        articles=[
            dict(
                id=a["id"],
                pages=a["reading_pages"],
                explicit_pages=a["pages"],
                inferred_pages=a["inferred_pages"],
                suggested_authors=a["suggested_authors"],
                field_status={k: f["status"] for k, f in a["fields"].items()},
                author_status=a["fields"]["authors"]["status"],
                methods={n: pages[n - 1]["method"] for n in a["reading_pages"]},
                unresolved=[k for k, f in a["fields"].items() if f["status"] != "verified"],
                author_evidence=a["fields"]["authors"]["evidence"],
                **{k: f["value"] for k, f in a["fields"].items()},
            )
            for a in doc["articles"]
        ],
        pages=[
            {
                k: p[k]
                for k in (
                    "page",
                    "status",
                    "reason",
                    "method",
                    "flags",
                    "classification",
                    "route",
                    "api",
                    "prior_ad",
                    "unlinked_credits",
                    "structures",
                    "figures",
                )
            }
            for p in pages
        ],
    )
    artifacts = {
        "document.md": markdown(doc),
        "document.json": encoded(doc),
        "metadata.json": encoded(summary),
        "usage.json": encoded(doc["api"] or {"calls": [], "cost_nano_usd": 0, "unknown": 0}),
    }
    state = (
        "excluded"
        if not counts["retained"]
        else "parsed"
        if counts["outcomes"]["ready"] == len(pages)
        else "parsed_with_gaps"
    )
    manifest = dict(
        api=doc["api"],
        schema=SCHEMA,
        parse_id=doc["parse_id"],
        collection=collection,
        version=doc["version"],
        source_sha256=doc["source_sha256"],
        recipe=doc["recipe"],
        page_digests=[digest(canonical(p)) for p in pages],
        counts=counts,
        state=state,
        artifacts={k: digest(v) for k, v in artifacts.items()},
    )
    artifacts["manifest.json"] = encoded(manifest)
    job = root.name if ingest else uuid.uuid4().hex
    receipt = dict(
        job=job,
        filename=filename,
        bytes=len(raw),
        imported=datetime.now(timezone.utc).isoformat(),
        source=report["source"],
        parse=doc["parse_id"],
        manifest=digest(artifacts["manifest.json"]),
        vision_requests_upper_bound=sum(p["vision"] is not False for p in report["pages"]),
    )
    stage = Path(tempfile.mkdtemp(prefix=".building-", dir=root))
    for name, data in {**artifacts, "original.pdf": raw, "receipt.json": encoded(receipt)}.items():
        target = stage / name
        with target.open("xb") as output:
            output.write(data)
        target.chmod(0o600)
        if file_digest(target) != digest(data):
            raise ValueError("Write verification failed. Previous parse preserved.")
    dest = root / job
    stage.rename(dest)
    pointer = root / ("." + job)
    pointer.write_bytes(encoded(receipt))
    pointer.replace(root / (doc["version"] + ".json"))
    return dest, manifest, receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("--vision-source-sha256", help="Authorize masked images only for this PDF digest")
    cli.add_argument("--max-calls", type=int)
    cli.add_argument("--max-cents", type=int)
    cli.add_argument("--prior-ads", type=Path, help="Previous same-source export, for ad vetoes only")
    args = cli.parse_args()
    path = args.pdf
    live = bool(args.vision_source_sha256)
    if any(v is not None for v in (args.vision_source_sha256, args.max_calls, args.max_cents)) and not (
        live and args.max_calls and args.max_cents
    ):
        cli.error("Specify source digest, maximum calls and maximum cents together.")
    try:
        with path.open("rb") as stream:
            raw = stream.read(isolation.MAX_BYTES + 1)
        if len(raw) > isolation.MAX_BYTES:
            raise ValueError("PDF exceeds 50 MB.")
        ROOT.mkdir(parents=True, mode=0o700, exist_ok=True)
        if ROOT.is_symlink() or ROOT.stat().st_mode & 0o077 or ROOT.stat().st_uid != os.getuid():
            raise ValueError("Use an owner-only parse directory.")
        with (ROOT / (digest(raw) + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("This version is already parsing. Wait for that job to finish.") from None
            if live and args.vision_source_sha256 != digest(raw):
                raise ValueError("Source digest mismatch. No upload.")
            report = inspect(raw, lambda n, total: print(f"Page {n}/{total}", flush=True), plan=live)
            if args.prior_ads:
                vision_parse.exclude_known_ads(report, args.prior_ads)
            print(
                "Source",
                digest(raw),
                "Routes",
                Counter(p["route"] for p in report["pages"] if p.get("route")),
                flush=True,
            )
            if live:
                with (ROOT / (uuid.uuid4().hex + ".jsonl")).open("xb") as ledger:
                    run = vision_parse.Run(
                        args.vision_source_sha256, args.max_calls, args.max_cents * 10_000_000, ledger
                    )
                    run.process(report)
                print(
                    "Usage cost USD",
                    report["api"]["cost_nano_usd"] / 1e9,
                    "Unknown charges",
                    report["api"]["unknown"],
                )
            directory, manifest, receipt = publish(raw, path.name, report)
        print(
            directory,
            manifest["state"],
            manifest["counts"],
            "Vision requests up to",
            receipt["vision_requests_upper_bound"],
        )
    except (OSError, ValueError) as exc:
        cli.exit(1, f"Parse failed. {exc}\n")


if __name__ == "__main__":
    main()
