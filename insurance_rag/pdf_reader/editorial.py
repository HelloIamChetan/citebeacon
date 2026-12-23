"""Reading order, evidence-backed fields and conservative article ownership."""

from collections import defaultdict
import re
from statistics import median, quantiles
import unicodedata

from ..inspection_artifacts import canonical, digest
from .layout import RETRYABLE
from .parse_worker import MONTHS

CLASSIFIER = "print-ad-1"
VISUAL = "rgb512-no-annots-channel175-v1"
RULE = "editorial-1"


def identity(tag, *parts):
    return digest(canonical([tag, *parts]))


def decision(label, band, action, signals, **extra):
    return dict(label=label, confidence=band, action=action, signals=signals, version=CLASSIFIER, **extra)


def classify(row):
    reason = row.get("skip", "")
    ads = [
        decision("advertisement", "high", "exclude", ["verified_promotion_boundary"], box=b)
        for kind, b in row.get("excluded", [])
        if kind == "advertisement"
    ]
    if reason in ("Advertisement only", "Advertisement or promotional text"):
        result = decision("advertisement", "high", "exclude", ["commercial_text"])
    elif reason == "Sparse graphic with commercial contact":
        result = decision(
            "suspect",
            "medium",
            "withhold",
            ["sparse", "image_dominated", "contact_line"],
            visual=row.get("visual"),
        )
    elif "advertisement" in reason.lower() or "commercial invitation" in reason:
        result = decision("suspect", "medium", "withhold", ["unresolved_ad_boundary"])
    elif reason:
        result = decision("unknown", "low", "withhold", ["unverified_page"])
    else:
        signals = ["visible_text", "no_remaining_ad_trigger"]
        if ads:
            signals.append("isolated_promotion")
        result = decision(
            "mixed" if ads else "editorial",
            "high" if ads else "medium",
            "keep_editorial",
            signals,
            visual=row["visual"],
        )
    return dict(**result, regions=ads)


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def field(owner, key, candidates):
    candidates = [(v, ref) for v, ref in candidates if v]
    different = {norm(v) if isinstance(v, str) else tuple(map(norm, v)) for v, _ in candidates}
    status = "missing" if not different else "verified" if len(different) == 1 else "ambiguous"
    value = candidates[0][0] if status == "verified" else None
    evidence = [ref for _, ref in candidates]
    return dict(
        id=identity("field", owner, key, RULE, candidates),
        status=status,
        value=value,
        normalized=next(iter(different)) if value else None,
        evidence=evidence,
        rule=RULE,
    )


def reference(block, span=None):
    start, end = span or (0, len(block["text"]))
    return dict(page=block["page"], block=block["id"], start=block["start"] + start, end=block["start"] + end)


def height(row):
    return row["box"][3] - row["box"][1]


def order(rows, unit, depth=0):
    """Recursively separate columns, then horizontal bands at spanning elements."""
    if len(rows) < 2 or depth > 32:
        return rows
    for axis in (0, 1):
        candidates = sorted(rows, key=lambda r: r["box"][axis])
        far = candidates[0]["box"][axis + 2]
        cuts = []
        for i, item in enumerate(candidates[1:], 1):
            gap = item["box"][axis] - far
            if gap >= (max(4, unit * 0.32) if axis == 0 else -unit * 0.14):
                cuts.append((gap, i))
            far = max(far, item["box"][axis + 2])
        if cuts:
            # Prefer balanced cuts for equal gaps.
            _, i = max(cuts, key=lambda t: (round(t[0]), -abs(t[1] - len(rows) / 2)))
            return order(candidates[:i], unit, depth + 1) + order(candidates[i:], unit, depth + 1)
    return sorted(rows, key=lambda r: (round(r["box"][1] / unit), r["box"][0]))


def line_kind(row, base):
    t = row["text"]
    if re.match(r"(?i)^(?:source|note|data as of|as of)\b", t):
        return "footnote"
    if re.match(r"(?i)^(?:fig(?:ure)?\.?|table|chart|photo|illustration)\s*(?:\d+|:)", t):
        return "caption"
    if re.match(r"^(?:[•●▪]|\d+[.)])\s", t):
        return "list_item"
    if "generated image" in t.casefold() or row["box"][2] - row["box"][0] < height(row) * 0.7:
        return "caption"
    if (
        len(t) <= 100
        and (height(row) >= base * 1.29 or (t.isupper() and len(t) < 64))
        and not t.endswith((",", ".", ";"))
        and not t[0].islower()
        and len(t.split()) <= 9
    ):
        return "heading"
    return "paragraph"


def assemble(row, version):
    n = row["page"]
    reason = row.get("skip")
    status = (
        "failed"
        if reason in RETRYABLE or reason in ("Page could not be read or checked", "Invalid page geometry")
        else "excluded"
        if reason
        else "ready"
    )
    if reason and reason.startswith("OpenAI Vision"):
        status = "failed"
    page = dict(
        page=n,
        status=status,
        reason=reason,
        retryable=status == "failed",
        width=row.get("width"),
        height=row.get("height"),
        units="pt-top-left",
        method=row.get("method"),
        classification=classify(row),
        blocks=[],
        flags=[],
        excluded=row.get("excluded", []),
        text="",
        printed_label=None,
    )
    if reason:
        return page
    rows = row["lines"]
    prose = [height(l) for l in rows if len(l["text"].split()) >= 4]
    base = quantiles(prose, n=4)[2] if len(prose) >= 5 else median(height(l) for l in rows)
    if row.get("cover"):
        page["flags"].append("corroborated_cover_only")
    if any(k == "line" and box[1] < 0.95 * page["height"] for k, box in page["excluded"]):
        page["flags"].append("omitted_lines")
    if any(k == "image" for k, _ in page["excluded"]):
        page["flags"].append("image_content_unverified")
    groups = []
    for i, line in enumerate(rows):
        line = dict(line, source_order=i)
        kind = line_kind(line, base)
        separate = groups and line["box"][1] - groups[-1][1][-1]["box"][3] > 0.55 * height(groups[-1][1][-1])
        if not groups or separate or line["start_run"] or kind != groups[-1][0] or kind != "paragraph":
            groups.append((kind, []))
        groups[-1][1].append(line)
    blocks = []
    for kind, lines in groups:
        box = [f(l["box"][i] for l in lines) for i, f in enumerate((min, min, max, max))]
        blocks.append(
            dict(
                type=kind,
                box=box,
                lines=lines,
                page=n,
                method=page["method"],
                text="\n".join(l["text"] for l in lines),
                article=None,
                section=None,
            )
        )
    if sum(len(b["text"].split()) <= 3 for b in blocks) >= 10:
        page["flags"].append("possible_chart_or_table")
    if page["classification"]["regions"]:
        page["flags"].append("promotion_removed")
    if page["flags"]:
        page["status"] = "partial"
    blocks = order(blocks, base)
    # A byline above the headline can be printed in a different column.
    # Keep it in the header band instead of inserting it halfway into prose.
    high = [
        b for b in blocks if b["box"][1] < 0.09 * page["height"] and b["text"].casefold().startswith("by ")
    ]
    if len(high) == 1:
        blocks.remove(high[0])
        blocks.insert(0, high[0])
    page["text"] = "\n".join(b["text"] for b in blocks)
    offset = 0
    for i, block in enumerate(blocks):
        end = offset + len(block["text"])
        block.update(
            id=identity("block", version, n, i, block["text"], block["lines"]), start=offset, end=end, order=i
        )
        for line in block["lines"]:
            size = len(line.pop("text"))
            line.update(start=offset, end=offset + size)
            offset += size + 1
        page["blocks"].append(block)
    return page


DATE = re.compile(r"(?i)(?:issue(?: date)?[ :·-]+)?(" + "|".join(MONTHS) + r")\s+(\d{4})")
VOLUME = re.compile(r"(?i)vol(?:ume)?\.?\s+([IVXLCDM]+|\d+)[, ·-]+(?:no\.?|number|issue)\s+(\d+)")
PUBLICATION = re.compile(
    r"([A-Z][\w&'’-]*(?: [A-Z][\w&'’-]*){0,6}) (?:is (?:owned|published) by|is a publication of)\b"
)


def document_fields(version, pages, observations):
    found = defaultdict(list)
    for page in pages:
        blocks = page["blocks"]
        masthead = any(VOLUME.fullmatch(b["text"]) for b in blocks)
        for b in blocks:
            t = b["text"]
            m = re.search(r"(?m)^" + PUBLICATION.pattern, t)
            if m:
                found["publication"].append((m[1], reference(b, m.span(1))))
            m = VOLUME.fullmatch(t)
            if m:
                for i, key in enumerate(("volume", "issue_number"), 1):
                    found[key].append((m[i], reference(b, m.span(i))))
            m = DATE.fullmatch(t)
            if m and (
                masthead
                or t.casefold().startswith(("issue ", "issue:"))
                or (page["page"] == 1 and b["box"] and b["box"][1] < page["height"] * 0.25)
            ):
                found["issue_date"].append((f"{m[2]}-{MONTHS.index(m[1].title()) + 1:02d}", reference(b)))
            for key in ("publication", "edition", "language"):
                m = re.fullmatch(key + r"\s*:\s*(.{1,90})", t, re.I)
                if m:
                    found[key].append((m[1], reference(b, m.span(1))))
    # A cover label alone is ambiguous. Require an exact match in the
    # issue's own editorial statement before suggesting the publication.
    if not found["publication"]:
        for page in pages[:5]:
            if page["method"] != "openai_vision":
                continue
            for label in page["blocks"][:3]:
                name = label["text"]
                if label["type"] != "heading" or not 2 <= len(name.split()) <= 6:
                    continue
                statement = r"(?i)\b(?:the goal|the aim|the mission) of (" + re.escape(name) + r"),"
                for other in pages[:10]:
                    if other["method"] != "native":
                        continue
                    for b in other["blocks"]:
                        match = re.search(statement, b["text"])
                        if match:
                            found["publication"].extend(
                                [(name, reference(label)), (name, reference(b, match.span(1)))]
                            )
    fields = {
        k: field(version, k, found[k])
        for k in ("publication", "issue_date", "volume", "issue_number", "edition", "language")
    }
    date = fields["issue_date"]
    date.update(precision="month" if date["value"] else None, filter_only=False)
    return fields


CREDIT = re.compile(
    r"(?i)^(written by|by|words(?=\s*:)|text(?=\s*:)|report by|photos?|illustration|styling|interview by)\s*:?\s+(.+)$"
)
WRITER = {"written by", "by", "words", "text", "report by"}


def credits(block):
    result = []
    for part in re.split(r"\s+[·|•]\s+", block["text"]):
        match = CREDIT.fullmatch(part)
        if not match:
            return []
        names = re.split(r"\s+(?:and|&)\s+|,\s*", match[2])
        if any(not re.fullmatch(r"[A-Z][\w.’'-]*(?: [A-Z][\w.’'-]*){0,4}", n) for n in names):
            return []
        role = match[1].casefold()
        result.append(
            (
                "authors" if role in WRITER else "contributors",
                names if role in WRITER else [role + " · " + n for n in names],
            )
        )
    return result


def opening_end(blocks, index):
    """A closing byline can separate an earlier fragment from a new opening."""
    if index < 3:
        return 0
    top = blocks[index]["box"][1]
    for pos in range(index - 1, max(1, index - 4), -1):
        if (
            any(role == "authors" for role, _ in credits(blocks[pos]))
            and top - blocks[pos]["box"][3] > 18
            and all(b["box"][3] < top for b in blocks[: pos + 1])
            and sum(len(b["text"].split()) >= 5 for b in blocks[:pos]) >= 2
        ):
            return pos + 1
    return 0


def headlines(page):
    blocks = page["blocks"]
    if (
        not blocks
        or "corroborated_cover_only" in page["flags"]
        or any(
            norm(b["text"]) in ("contents", "table of contents", "editorial policy")
            or VOLUME.fullmatch(b["text"])
            for b in blocks[:5]
        )
    ):
        return []
    unit = min(14, median(height(l) for b in blocks for l in b["lines"]))
    results = []
    for i, b in enumerate(blocks):
        x, y, r, bottom = b["box"]
        h = height(b["lines"][0])
        if (
            h < max(1.85 * unit, page["height"] * 0.029)
            or r - x < h * 1.4
            or not re.search("[a-zA-Z]{2,}", b["text"])
            or credits(b)
            or len(b["text"]) > 120
            or len(b["lines"]) > 2
        ):
            continue
        if results:
            last = blocks[results[-1][-1]]
            a, top, right, low = last["box"]
            size = height(last["lines"][0])
            if (
                i == results[-1][-1] + 1
                and 0.6 < h / size < 1.65
                and 0 < y - top < size * 1.8
                and min(right, r) > max(x, a)
            ):
                results[-1].append(i)
                continue
        if (
            (not results or h >= 0.8 * height(blocks[results[0][0]]["lines"][0]))
            and (len(b["text"].split()) >= 2 or r - x > 0.25 * page["width"])
            and (
                y < page["height"] * 0.45
                or opening_end(blocks, i)
                or (results and h >= 0.85 * height(blocks[results[0][0]]["lines"][0]))
            )
        ):
            results.append([i])
    return results


def credit_group(blocks, pos):
    b = blocks[pos]
    if b["text"].casefold() == "by":
        group = [b]
        for other in blocks[pos + 1 : pos + 5]:
            if (
                abs(other["box"][0] - b["box"][0]) > 6
                or not -2 <= other["box"][1] - group[-1]["box"][3] <= 12
                or not re.fullmatch(r"[A-Z][\w.’'-]+", other["text"])
            ):
                break
            group.append(other)
        if len(group) > 1:
            return group, [("authors", [" ".join(item["text"] for item in group[1:])])]
    return [b], credits(b)


def values(owner, name, blocks, value=None):
    value = value or " ".join(b["text"] for b in blocks)
    return field(owner, name, [(value, reference(b)) for b in blocks])


def new_article(version, page, start, stop, indexes):
    blocks = page["blocks"]
    title = [blocks[i] for i in indexes]
    aid = identity("article", version, title[0]["id"])
    first, last = indexes[0], indexes[-1]
    for b in title:
        b["type"] = "title"
    fields = {"title": values(aid, "title", title)}
    rubric = [
        b
        for b in blocks[start:first]
        if b["box"][1] < page["height"] * 0.1
        and b["box"][0] < page["width"] * 0.85
        and len(b["text"]) < 45
        and b["text"].strip(" |-").upper()[1:] == b["text"].strip(" |-")[1:]
        and len(b["text"].strip(" |-")) >= 4
        and not credits(b)
    ]
    chosen = rubric[:1] if len(rubric) == 1 else []
    fields["category"] = values(aid, "category", chosen, chosen[0]["text"].strip(" |–-") if chosen else None)
    if chosen:
        chosen[0]["type"] = "category"
    subtitle = []
    for b in blocks[last + 1 : min(stop, last + 8)]:
        prev = subtitle[-1] if subtitle else title[-1]
        if (
            len(b["text"]) > 160
            or len(b["lines"]) > 2
            or credits(b)
            or height(b["lines"][0]) < 0.017 * page["height"]
            or b["box"][1] - prev["box"][3] > 0.06 * page["height"]
            or b["box"][1] <= prev["box"][1]
            or len(b["text"].split()) < (2 if subtitle else 3)
            or (
                subtitle
                and (
                    height(b["lines"][0]) < 0.84 * height(subtitle[0]["lines"][0])
                    or b["box"][1] - prev["box"][3] > 0.54 * height(prev["lines"][0])
                )
            )
        ):
            break
        b["type"] = "subtitle"
        subtitle.append(b)
    fields["subtitle"] = values(aid, "subtitle", subtitle)
    found = defaultdict(list)
    for i in range(start, stop):
        b = blocks[i]
        # Allow a top-of-page byline painted in another column only on a
        # single-article opening. Do not borrow a credit across boundaries.
        if not (
            i <= last + len(subtitle) + 1
            or i == stop - 1
            or (start == 0 and stop == len(blocks) and b["box"][1] < title[0]["box"][1])
        ):
            continue
        group, parsed = credit_group(blocks[:stop], i)
        for role, names in parsed:
            for item in group:
                item["type"] = "credit"
                found[role].append((names, reference(item)))
        if re.fullmatch(r"(?i)(?:published|dated)\s*:?\s+.+", b["text"]):
            m = DATE.fullmatch(re.sub(r"(?i)^(?:published|dated)\s*:?\s+", "", b["text"]))
            if m:
                found["article_date"].append((f"{m[2]}-{MONTHS.index(m[1].title()) + 1:02d}", reference(b)))
    for role in ("authors", "contributors", "article_date"):
        fields[role] = field(aid, role, found[role])
    return dict(id=aid, fields=fields, pages=[], blocks=[], sections=[])


def attach(article, blocks, sections):
    section = None
    for pos, b in enumerate(blocks):
        if (
            pos + 1 < len(blocks)
            and len(blocks[pos + 1]["text"].split()) >= 6
            and b["type"] == "heading"
            and 2 <= len(b["text"].split()) <= 6
            and b["text"][0].isupper()
            and not re.search(r"[0-9]", b["text"])
            and b["text"].split()[-1].lower() not in {"a", "the", "of", "and", "to", "at", "on", "in"}
            and height(b["lines"][0]) >= 12
            and len(b["lines"]) == 1
            and not b["text"].endswith((".", ","))
        ):
            sid = identity("section", article["id"], b["id"])
            section = dict(
                id=sid, article=article["id"], parent=None, heading=values(sid, "heading", [b]), blocks=[]
            )
            article["sections"].append(sid)
            sections.append(section)
        b["article"] = article["id"]
        if section:
            b["section"] = section["id"]
            section["blocks"].append(b["id"])
        article["blocks"].append(b["id"])
        if b["page"] not in article["pages"]:
            article["pages"].append(b["page"])


def articles_for(version, pages):
    articles, sections, links = [], [], []
    jumps = defaultdict(list)
    for page in pages:
        n = page["page"]
        blocks = page["blocks"]
        if page["method"] == "openai_vision" and blocks:
            from .vision_parse import articles as hosted_articles

            hosted_articles(version, page, articles)
            continue
        groups = headlines(page)
        if not groups:
            matches = [
                int(m[1])
                for b in blocks[:3]
                if (m := re.fullmatch(r"(?i)continued from (?:page |p\. ?)?(\d+)", b["text"]))
            ]
            if len(matches) == 1 and len(jumps[matches[0], n]) == 1:
                article = jumps[matches[0], n][0]
                attach(article, blocks, sections)
                links.append(dict(article=article["id"], source=matches[0], target=n, rule="reciprocal"))
            elif blocks:
                page["flags"].append("unassigned_article")
            continue
        for j, indexes in enumerate(groups):
            start = indexes[0] if j else opening_end(blocks, indexes[0])
            stop = groups[j + 1][0] if j + 1 < len(groups) else len(blocks)
            article = new_article(version, page, start, stop, indexes)
            prev = articles[-1] if articles else None
            if (
                prev
                and pages[n - 2]["method"] == "native"
                and len(groups) == 1
                and prev["pages"][-1] == n - 1
                and prev["fields"]["title"]["normalized"] == article["fields"]["title"]["normalized"]
                and not article["fields"]["authors"]["value"]
                and all(p["classification"]["label"] == "editorial" for p in pages[n - 2 : n])
                and all(b["article"] == prev["id"] for b in pages[n - 2]["blocks"])
            ):
                article = prev
                links.append(dict(article=article["id"], source=n - 1, target=n, rule="repeated_title"))
            else:
                articles.append(article)
            attach(article, blocks[start:stop], sections)
            for b in blocks[start:stop]:
                m = re.fullmatch(r"(?i)continued (?:on|to) (?:page |p\. ?)?(\d+)", b["text"])
                if m and n < int(m[1]) <= len(pages):
                    jumps[n, int(m[1])].append(article)
    return articles, sections, links


def structures(page):
    """Only construct a row relationship from explicit, repeated cell separators."""
    rows = []
    tables = stacked_labels(page)

    def finish():
        if len(rows) < 3:
            return
        header = rows[0]["cells"]
        if (
            len({norm(s) for s in header}) != len(header)
            or not all(re.search(r"[A-Za-z]", s) for s in header)
            or not all(r["cells"][0] for r in rows[1:])
        ):
            return
        tables.append(dict(type="table", header=rows[0], rows=rows[1:]))

    for b in (
        page["blocks"]
        if page["method"] == "native" and not tables and not page["classification"]["regions"]
        else []
    ):
        cells = [s.strip() for s in b["text"].strip("|").split("|")]
        if len(cells) < 2 or "\n" in b["text"]:
            finish()
            rows = []
            continue
        if rows and len(rows[0]["cells"]) != len(cells):
            finish()
            rows = []
        rows.append(dict(blocks=[b["id"]], cells=cells))
    finish()
    page["structures"] = tables
    if "possible_chart_or_table" in page["flags"]:
        page["flags"].append("unverified_relationships")
    # Record visibly signed fragments even when the preceding article is unknown.
    page["unlinked_credits"] = [
        dict(roles=credits(b), evidence=reference(b))
        for b in page["blocks"]
        if not b["article"]
        and credits(b)
        and not any(norm(s["text"]) in ("contents", "table of contents") for s in page["blocks"][:3])
    ]


def stacked_labels(page):
    """Recognize paired labels in one column of a larger print table.

    Require two aligned header levels in multiple columns, two recurring
    body styles and a consistent row pitch. Never fill neighbouring cells.
    """
    if page["method"] != "native" or page["classification"]["regions"]:
        return []
    blocks = [b for b in page["blocks"] if len(b["lines"]) == 1 and len(b["text"]) < 70]
    columns = defaultdict(list)
    for b in blocks:
        columns[round(b["box"][0])].append(b)
    for column in columns.values():
        if len(column) < 10:
            continue
        column.sort(key=lambda b: b["box"][1])
        for i, head in enumerate(column[:-9]):
            sub = column[i + 1]
            x, y, _, _ = head["box"]
            size = height(head)
            gap = sub["box"][1] - y
            if (
                abs(size - height(sub)) > 0.3
                or not size <= gap <= 1.8 * size
                or len(head["text"].split()) > 3
                or len(sub["text"].split()) > 3
                or head["text"] == sub["text"]
            ):
                continue
            if not all(
                sum(abs(b["box"][1] - line["box"][1]) < 2 and b["box"][0] > x + 30 for b in blocks) >= 2
                for line in (head, sub)
            ):
                continue
            rows = []
            first, second = column[i + 2 : i + 4]
            if not size < height(second) < height(first) or first["box"][1] - y > 5 * size:
                continue
            pitch = column[i + 4]["box"][1] - first["box"][1]
            if not 2.5 * height(first) <= pitch <= 6 * height(first):
                continue
            for a, b in zip(column[i + 2 :: 2], column[i + 3 :: 2]):
                if (
                    abs(height(a) - height(first)) > 0.3
                    or abs(height(b) - height(second)) > 0.3
                    or abs(a["box"][1] - first["box"][1] - len(rows) * pitch) > 2
                    or not 0 < b["box"][1] - a["box"][1] < 0.55 * pitch
                    or any(r["article"] != head["article"] for r in (a, b))
                ):
                    break
                rows.append((a, b))
            if len(rows) < 4:
                continue
            right = max(b["box"][2] for pair in rows for b in pair)
            end = rows[-1][1]["box"][3]
            if any(
                k == "line" and box[0] < right and box[2] > x and y < box[1] < end
                for k, box in page["excluded"]
            ):
                continue

            def pair(a, b):
                return dict(blocks=[a["id"], b["id"]], cells=[a["text"], b["text"]])

            return [
                dict(
                    type="table",
                    scope="aligned_label_pair_only",
                    header=pair(head, sub),
                    rows=[pair(a, b) for a, b in rows],
                )
            ]
    return []
