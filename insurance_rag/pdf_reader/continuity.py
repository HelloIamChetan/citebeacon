"""Review-only adjacent page links and writer suggestions."""

from collections import Counter
import re
from . import editorial as ed, figures

RULE = "article-evidence-2"


def tokens(text):
    return re.findall(r"\w+", ed.norm(text))


def contents(pages, article, opening):
    if opening["method"] != "native":
        return
    body = [
        b
        for b in opening["blocks"]
        if b["article"] == article["id"] and b["type"] not in ("category", "title", "subtitle")
    ]
    if len(body) < 3:
        return
    first, last = body[:2]
    if not (
        all(re.fullmatch(r"[A-Z][\w’'-]+", b["text"]) for b in (first, last))
        and abs(first["box"][0] - last["box"][0]) < 5
        and -3 <= last["box"][1] - first["box"][3] <= 10
        and body[2]["box"][1] > last["box"][1]
    ):
        return
    name = first["text"] + " " + last["text"]
    title = tokens(article["fields"]["title"]["value"])
    matches = []
    for p in pages:
        if not any(ed.norm(b["text"]) in ("contents", "table of contents") for b in p["blocks"][:3]):
            continue
        if p["method"] == "openai_vision":
            # A hosted contents entry can corroborate a visible name only.
            for credit, heading in zip(p["blocks"], p["blocks"][1:]):
                if (
                    credit["type"] == "credit"
                    and tokens(credit["text"]) == ["by", *tokens(name)]
                    and heading["type"] == "heading"
                    and tokens(heading["text"]) == title
                ):
                    matches.append(
                        dict(
                            value=[name],
                            status="review_only",
                            rule="vision_contents",
                            evidence=[ed.reference(b) for b in (first, last, credit, heading)],
                        )
                    )
            continue
        lines = figures.lines(p)
        for credit in lines:
            if tokens(credit["text"]) != ["by", *tokens(name)]:
                continue
            column = sorted(
                [
                    l
                    for l in lines
                    if abs(l["box"][0] - credit["box"][0]) < 5 and figures.y(l) > figures.y(credit)
                ],
                key=figures.y,
            )
            group = [credit]
            for line in column[:6]:
                if figures.y(line) - figures.y(group[-1]) > 21:
                    break
                group.append(line)
                words = tokens(" ".join(l["text"] for l in group[1:]))
                if len(words) < len(title):
                    continue
                if words == title:
                    refs = [
                        dict(page=p["page"], block=l["block"], start=l["start"], end=l["end"]) for l in group
                    ]
                    matches.append(
                        dict(
                            value=[name],
                            status="inferred",
                            rule="contents",
                            evidence=[ed.reference(first), ed.reference(last), *refs],
                        )
                    )
                break
    if len(matches) == 1:
        return matches[0]


def prose(page, blocks):
    return [
        b
        for b in blocks
        if len(b["text"].split()) >= 5
        and 0.19 * page["width"] < b["box"][2] - b["box"][0] < 0.83 * page["width"]
        and b["type"] not in ("title", "subtitle", "credit", "category")
    ]


def cue(prev, page, run, article, writer):
    if "openai_vision" in (page["method"], prev["method"]):
        # A page of rows with the same multi-tier headers can continue
        # without repeating the feature's headline or prose.
        if page["figures"] and len(page["figures"]) == 1 and all(b["type"] == "caption" for b in run):
            grid = page["figures"][0]
            cols = [ed.norm(c["text"]) for c in grid["columns"]]
            if (
                grid["type"].endswith("table")
                and len(cols) >= 5
                and sum([ed.norm(c["text"]) for c in g["columns"]] == cols for g in prev["figures"]) == 1
            ):
                return "repeated_table_columns"
        overlap = {w for w in tokens(prev["text"]) if len(w) >= 5} & set(
            tokens(" ".join(b["text"] for b in run))
        )
        names = article["fields"]["authors"]["value"] or (article["suggested_authors"] or {}).get("value", [])
        if (
            len(names) == 1
            and len(overlap) >= 3
            and ed.norm(names[0]) + " is a " in ed.norm(page["text"][-330:])
        ):
            return "matching_biography"
        if writer and len(overlap) >= 2:
            return "closing_writer"
        if page.get("continuation_hint") and len(overlap) >= 3:
            return "vision_continuation_with_overlap"
        if len(overlap) >= 6 and any(b["text"][0].islower() and len(b["text"].split()) >= 5 for b in run[:5]):
            return "sentence_fragment_with_overlap"
        if ed.norm(article["fields"]["category"]["value"] or "") == "cover story" and len(overlap) >= 2:
            return "cover_section"
        return
    a, b = prev["figures"], page["figures"]
    if (
        a
        and b
        and a[0]["type"] == b[0]["type"] == "stacked_table"
        and (
            [c["text"] for c in a[0]["columns"]] == [c["text"] for c in b[0]["columns"]]
            and all(
                abs(
                    (figures.x(c["evidence"][-1]) - figures.x(a[0]["columns"][0]["evidence"][0]))
                    - (figures.x(d["evidence"][-1]) - figures.x(b[0]["columns"][0]["evidence"][0]))
                )
                < 6
                for c, d in zip(a[0]["columns"][2:], b[0]["columns"][2:])
            )
        )
    ):
        return "aligned_table"
    before, after = prose(prev, prev["blocks"]), prose(page, run)
    if len(after) < 2:
        return
    cover = ed.norm(article["fields"]["category"]["value"] or "") == "cover story"
    text = ed.norm(" ".join(b["text"] for b in run))
    shared = {t for t in tokens(prev["text"]) if len(t) >= 5} & set(tokens(text))
    if (
        cover
        and not before
        and len(shared) >= 2
        and all(
            any(lo <= z["box"][0] / page["width"] < hi and len(z["text"]) > 75 for z in after)
            for lo, hi in ((0, 0.22), (0.45, 0.7))
        )
    ):
        return "cover_spread"

    def width(z):
        return z["box"][2] - z["box"][0]

    # A feature can switch from two columns to three on the facing page.
    if not any(
        0.72 < width(c) / width(d) < 1.38
        or (
            0.34 < width(c) / prev["width"] < 0.45
            and 0.22 < width(d) / page["width"] < 0.29
            and len(shared) >= 8
        )
        for c in before
        for d in after
    ):
        return
    if writer and len(shared) >= 2:
        return "closing_writer"
    if (
        cover
        and len(shared) >= 3
        and (
            ed.norm(run[0]["text"].strip(" -")) == "cover story"
            or ed.norm(prev["blocks"][0]["text"].strip(" -")) == "cover story"
        )
    ):
        return "cover_section"
    if len(shared) < 3:
        return
    if page["method"] == "native" and (
        any(b["text"][0].islower() for b in after[:3])
        or any(
            b["text"][0].islower()
            and len(b["text"].split()) >= 4
            and (
                b["box"][1] < page["height"] * 0.18
                or (
                    page["figures"]
                    and b["box"][1] > 0.35 * page["height"]
                    and not re.search(r"[.!?]$", prev["text"])
                )
            )
            for b in run
        )
    ):
        return "sentence_fragment"
    names = article["fields"]["authors"]["value"] or (article["suggested_authors"] or {}).get("value", [])
    if len(names) == 1 and ed.norm(names[0]) + " is a " in text[-330:]:
        return "matching_biography"


def enrich(pages, articles, links):
    owners = {a["id"]: a for a in articles}
    unique = Counter(tuple(tokens(a["fields"]["title"]["value"])) for a in articles)
    for link in links:
        link["status"] = "explicit"
    for a in articles:
        a.update(inferred_pages=[], suggested_authors=None)
        if (
            a["fields"]["authors"]["status"] == "missing"
            and unique[tuple(tokens(a["fields"]["title"]["value"]))] == 1
        ):
            a["suggested_authors"] = contents(pages, a, pages[a["pages"][0] - 1])
    for prev, page in zip(pages, pages[1:]):
        ids = {b["article"] or b.get("inferred_article") for b in prev["blocks"]}
        if len(ids) != 1 or None in ids or not page["blocks"]:
            continue
        article = owners[ids.pop()]
        run = []
        for b in page["blocks"]:
            if b["article"]:
                break
            run.append(b)
        if not run or any(
            ed.norm(b["text"]) in ("contents", "editorial policy", "table of contents")
            or re.match(r"(?i)^continued (from|on|to) ", b["text"])
            or (
                b["text"].isupper()
                and b["box"]
                and b["box"][1] < 0.1 * page["height"]
                and len(b["text"].split()) > 1
                and ed.norm(b["text"].strip("- ")) != "cover story"
            )
            for b in run[:3]
        ):
            continue

        def isolated(p):
            regions = p["classification"]["regions"]
            if not regions:
                return True
            if p["method"] == "openai_vision":
                return False
            x, y, r, d = regions[0]["box"]
            return len(regions) == 1 and any(
                all(test(b["box"]) for b in p["blocks"])
                for test in (
                    lambda bb: bb[2] <= x,
                    lambda bb: bb[0] >= r,
                    lambda bb: bb[3] <= y,
                    lambda bb: bb[1] >= d,
                )
            )

        if any(not isolated(p) or "corroborated_cover_only" in p["flags"] for p in (prev, page)):
            continue
        writers = [
            (i, names) for i, b in enumerate(run) for role, names in ed.credits(b) if role == "authors"
        ]
        if writers and (len(writers) != 1 or writers[0][0] < max(1, len(run) - 2)):
            continue
        known = article["fields"]["authors"]["value"] or (article["suggested_authors"] or {}).get("value")
        if writers and known and writers[0][1] != known:
            continue
        rule = cue(prev, page, run, article, writers)
        if not rule:
            continue
        if writers and not known and article["fields"]["authors"]["status"] == "missing":
            i, names = writers[0]
            article["suggested_authors"] = dict(
                status="inferred", value=names, rule="closing_writer", evidence=[ed.reference(run[i])]
            )
        for b in run:
            b["inferred_article"] = article["id"]
        article["inferred_pages"].append(page["page"])
        links.append(
            dict(
                article=article["id"],
                source=prev["page"],
                target=page["page"],
                rule=rule,
                status="inferred",
                source_blocks=[b["id"] for b in prev["blocks"]],
                target_blocks=[b["id"] for b in run],
            )
        )
    for a in articles:
        a["reading_pages"] = sorted(a["pages"] + a["inferred_pages"])


def flag_conflicts(pages):
    """Warn about near matches elsewhere in the issue without rewriting print."""
    entries = []
    credits = set()
    for page in pages:
        if any(ed.norm(b["text"]) in ("contents", "table of contents") for b in page["blocks"][:3]):
            entries.extend(tokens(t) for b in page["blocks"] for t in b["text"].split("•"))
        for block in page["blocks"]:
            for role, names in ed.credits(block):
                if role == "authors":
                    credits.update(ed.norm(name) for name in names)
    for page in pages:
        if page["method"] != "openai_vision":
            continue
        for block in page["blocks"]:
            if block["type"] == "title":
                title = tokens(block["text"])
                if (
                    len(title) >= 4
                    and title not in entries
                    and any(
                        len(entry) == len(title) + 1
                        and any(entry[:i] + entry[i + 1 :] == title for i in range(len(entry)))
                        for entry in entries
                    )
                ):
                    page["flags"].append("possible_title_omission")
            if block["type"] == "credit" and any(
                len(ed.norm(name).split()) >= 2
                and other.startswith(ed.norm(name))
                and 0 < len(other) - len(ed.norm(name)) <= 3
                for role, names in ed.credits(block)
                if role == "authors"
                for name in names
                for other in credits
            ):
                page["flags"].append("possible_credit_truncation")
