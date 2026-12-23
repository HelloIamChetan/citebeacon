"""Reconstruct supported print grids from positioned observations, never prose."""

from collections import Counter
import re
from statistics import median

RULE = "positioned-figures-1"
NUM = re.compile(r"(?:[+−–↑↓-]?\d[\d,]*(?:\.\d+)?%?|\(\d[\d,]*(?:\.\d+)?\))")
YEAR = re.compile(r"(?:FY\d\d(?:\d\d)?|20\d\d)", re.I)
SIGNED = re.compile(r"^[+−–↑↓(-]")


def x(c):
    return (c["box"][0] + c["box"][2]) / 2


def y(c):
    return (c["box"][1] + c["box"][3]) / 2


def bands(items, tolerance=3):
    result = []
    for c in sorted(items, key=y):
        if not result or y(c) - y(result[-1][0]) > tolerance:
            result.append([])
        result[-1].append(c)
    return [sorted(group, key=x) for group in result]


def inside(page, c):
    a, b, r, d = c["box"]
    return (
        0 <= a < r <= page["width"]
        and 0.05 * page["height"] <= b < d <= 0.95 * page["height"]
        and isinstance(c["text"], str)
        and c["text"].isprintable()
        and (page["method"] == "native" or 0.8 <= c["confidence"] <= 1)
    )


def lines(page):
    return [
        dict(
            block=b["id"],
            text=page["text"][l["start"] : l["end"]],
            **{k: l[k] for k in ("start", "end", "box", "confidence", "markers") if k in l},
        )
        for b in page["blocks"]
        for l in b["lines"]
    ]


def cell(parts, *, kind="label", printed=None):
    if not parts:
        return dict(status="unread", text=None, evidence=[])
    return dict(status="read", text=printed or " ".join(c["text"] for c in parts), kind=kind, evidence=parts)


def quantity(parts):
    tokens = [p["text"] for p in parts]
    if len(parts) == 1 and NUM.fullmatch(tokens[0]):
        return cell(parts, kind="number")
    if len(parts) == 3 and tokens[1] in ("-", "–") and all(NUM.fullmatch(t) for t in tokens[::2]):
        return cell(parts, kind="range")
    return cell([])


def matrix(page, kind, columns, rows, notes=()):
    if len(rows) < 2 or len({c["text"] for c in columns}) != len(columns):
        return None
    labels = [tuple(c["text"] for c in row if c.get("kind") == "label") for row in rows]
    if len(set(labels)) != len(rows) or any(len(row) != len(columns) for row in rows):
        return None
    used = set()
    for row in rows:
        for c in row:
            if c.get("kind") in ("range", "number"):
                for component in c["evidence"]:
                    key = tuple(component["box"])
                    if key in used:
                        return None
                    used.add(key)
    for column in zip(*rows, strict=True):
        signed = any(c.get("kind") == "number" and SIGNED.match(c["text"]) for c in column)
        for c in column:
            if c.get("kind") in ("number", "range"):
                c["sign_unverified"] = page["method"] == "ocr" or bool(signed and not SIGNED.match(c["text"]))
    return dict(
        type=kind,
        page=page["page"],
        method=page["method"],
        columns=columns,
        rows=rows,
        notes=list(notes),
        rule=RULE,
    )


def stacked(page, labels, components, source):
    """Anchor every value to a header and a printed row, including split ranges."""
    by_id = {b["id"]: b for b in page["blocks"]}

    def pair(row):
        return [cell([dict(block=k, text=by_id[k]["text"], box=by_id[k]["box"])]) for k in row["blocks"]]

    head, sub = [by_id[k] for k in labels["header"]["blocks"]]
    top, bottom = y(head), y(sub)
    # A two-tier numeric grid. Lower header tokens are centred above the
    # values. Match the upper tier to them, never zip sparse data by index.
    headers = [
        c
        for c in components
        if (not c["numeric"] or c["text"].startswith("(") and not re.search(r"\d", c["text"]))
        and c["box"][0] > head["box"][2]
    ]
    upper = [c for c in headers if abs(y(c) - top) <= 2]
    lower = [c for c in headers if abs(y(c) - bottom) <= 2]
    upper += [c for c in source if abs(y(c) - top) <= 2 and re.fullmatch(r"\d+[-–]\w+", c["text"])]
    # Group a unit with its adjacent label on the same baseline.
    groups = []
    for c in sorted(lower, key=x):
        if groups and c["box"][0] - groups[-1][-1]["box"][2] <= 4:
            groups[-1].append(c)
        else:
            groups.append([c])
    entries = []
    for group in groups:
        mid = (group[0]["box"][0] + group[-1]["box"][2]) / 2
        prefix = sorted([c for c in upper if abs(x(c) - mid) < 15], key=x)
        title = cell(prefix + group)
        if re.search(r"(?i)\b(?:score|price|high/low|market cap|p/e|yield|value|return)\b", title["text"]):
            entries.append((mid, title))
    if len(entries) < 3:
        return None
    columns = pair(labels["header"]) + [title for _, title in entries]
    rows = []
    numbers = [c for c in components if c["numeric"]]
    for label in labels["rows"]:
        first, second = [by_id[k] for k in label["blocks"]]
        mid = (y(first) + y(second)) / 2
        candidates = [c for c in numbers if abs(y(c) - mid) < 6]
        row = pair(label)
        for center, title in entries:
            if "high/low" in title["text"].casefold():
                # Right-aligned ranges can extend past the column centre.
                parts = [
                    c
                    for c in candidates
                    if center - 22 <= x(c) <= center + 33
                    and all(x(c) > (center + other) / 2 for other, _ in entries if other < center)
                ]
                parts.sort(key=x)
                row.append(quantity(parts) if len(parts) == 3 else cell([]))
            else:
                row.append(quantity([c for c in candidates if abs(x(c) - center) <= 11]))
        rows.append(row)
    if not all(any(c["status"] == "read" for c in row[2:]) for row in rows):
        return None
    notes = [c for c in source if re.match(r"(?i)^(data as of|source:|note:)", c["text"])]
    return matrix(page, "stacked_table", columns, rows, notes)


def periods(page, components, source):
    """Fiscal-year grids with printed row labels at the left."""
    for header in bands([c for c in source if YEAR.fullmatch(c["text"])]):
        if len(header) < 3 or min(x(b) - x(a) for a, b in zip(header, header[1:])) < 20:
            continue
        gap = median(x(b) - x(a) for a, b in zip(header, header[1:]))
        left = x(header[0]) - 0.46 * gap
        start = y(header[0])
        numbers = [
            c
            for c in components
            if c["numeric"]
            and NUM.fullmatch(c["text"])
            and start + 7 <= y(c) <= start + 6 * gap
            and left < x(c) < x(header[-1]) + 0.45 * gap
        ]
        rows = []
        for group in bands(numbers):
            if len(group) < max(3, len(header) - 1):
                continue
            mid = median(map(y, group))
            nearby = sorted(
                [
                    c
                    for c in source
                    if left - 2.2 * gap < c["box"][0] < left
                    and c["box"][2] < x(header[0]) - 4
                    and start + 5 < y(c)
                    and mid - 19 <= y(c) <= mid + 8
                    and len(c["text"]) < 45
                ],
                key=y,
            )
            if not nearby or len(nearby) > 3:
                continue
            picked = [nearby[-1]]
            if (
                len(nearby) > 1
                and (nearby[-1]["text"].startswith("(") or nearby[-1]["text"].endswith(")"))
                and y(nearby[-1]) - y(nearby[-2]) < 13
            ):
                picked.insert(0, nearby[-2])
            row = [cell(picked)]
            for h in header:
                row.append(quantity([c for c in group if abs(x(c) - x(h)) < 0.32 * gap]))
            if sum(c["status"] == "read" for c in row[1:]) >= 3:
                rows.append(row)
        if len(rows) >= 3 and len({r[0]["text"] for r in rows}) == len(rows):
            notes = [
                c
                for c in source
                if start < y(c) < max(y(r[0]["evidence"][0]) for r in rows) + 38
                and (re.match(r"(?i)^(source|note)\b", c["text"]) or re.match(r"^[A-Z]{2,} is ", c["text"]))
            ]
            return matrix(
                page,
                "period_table",
                [dict(text="Measure", status="derived", evidence=[])] + [cell([h]) for h in header],
                rows,
                notes,
            )


def extract(page, observation):
    page["figures"] = []
    if not page["blocks"]:
        return
    if page["classification"]["label"] != "editorial" or observation.get("cover"):
        page["flags"].append("figures_not_assessed")
        return
    try:
        source = [c for c in lines(page) if inside(page, c)]
        parts = [c for c in observation.get("components", []) if inside(page, c)]
        labels = next((s for s in page["structures"] if s.get("scope") == "aligned_label_pair_only"), None)
        figure = (
            stacked(page, labels, parts, source)
            if labels
            else (periods(page, parts, source) or dated(page, parts, source) or grouped_amounts(page, source))
        )
        candidates = [figure]
        if page["method"] == "native":
            candidates.insert(0, listing_grid(page, parts, source))
        for figure in filter(None, candidates):
            for group in [figure["columns"], *figure["rows"]]:
                for value in group:
                    if not all(inside(page, e) for e in value["evidence"]):
                        raise ValueError
            page["figures"].append(figure)
        if not page["figures"] and "possible_chart_or_table" in page["flags"]:
            page["flags"].append("figure_unresolved")
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        page["flags"].append("invalid_figure")
    if observation.get("component_gap"):
        page["flags"].append("figure_observations_incomplete")


def counts(pages):
    total = Counter(read=0, unread=0, empty=0)
    for page in pages:
        for f in page["figures"]:
            total[f["type"]] += 1
            total["rows"] += len(f["rows"])
            for row in f["rows"]:
                for c in row:
                    if c["status"] in ("unread", "empty") or c.get("kind") in ("number", "range"):
                        total[c["status"]] += 1
                    if c.get("sign_unverified"):
                        total["sign_unverified"] += 1
    return total


def derived(name):
    return dict(text=name, status="derived", evidence=[])


def dated(page, parts, source):
    for group in bands([c for c in source if re.fullmatch(r"[A-Z][a-z]{2}\s+[‘’']?\d{2,4}", c["text"])]):
        if len(group) < 3:
            continue
        pitch = median(x(b) - x(a) for a, b in zip(group, group[1:]))
        if pitch < 28 or any(abs(x(b) - x(a) - pitch) > 0.1 * pitch for a, b in zip(group, group[1:])):
            continue
        top = y(group[0])
        headings = [c for c in source if abs(y(c) - top) < 3 and c["box"][2] < x(group[0]) - 0.45 * pitch]
        units = [
            c
            for c in source
            if 7 < top - y(c) < 19 and abs(x(c) - median(map(x, group))) < 10 and "%" in c["text"]
        ]
        if len(headings) != 1 or len(units) != 1:
            continue
        rows = []
        for label in sorted(source, key=y):
            if y(label) < top + 7 or abs(label["box"][0] - headings[0]["box"][0]) > 2:
                continue
            if y(label) - top > 24:
                break
            row = [cell([label])]
            for h in group:
                row.append(
                    quantity(
                        [
                            c
                            for c in parts
                            if c["numeric"]
                            and abs(y(c) - y(label)) < 3
                            and abs(x(c) - x(h)) < 0.43 * pitch
                            and x(c) > label["box"][2]
                        ]
                    )
                )
            if sum(c["status"] == "read" for c in row[1:]) < 2:
                break
            rows.append(row)
            top = y(label)
        if len(rows) >= 3:
            return matrix(page, "dated_table", [cell(headings)] + [cell(units + [h]) for h in group], rows)


def paired_chart(page, parts, source):
    for headers in bands([c for c in source if re.search(r"[<>]\s*\d+%", c["text"])]):
        if len(headers) != 2 or {re.search("[<>]", c["text"])[0] for c in headers} != {"<", ">"}:
            continue
        left, right = headers
        periods = [
            c
            for c in source
            if y(c) > y(left)
            and left["box"][2] < x(c) < right["box"][0]
            and re.fullmatch(r"FY\d{2}[-–]\d{2}", c["text"])
        ]
        rows = []
        for label in sorted(periods, key=y):
            row = [cell([label])]
            for h in headers:
                row.append(
                    quantity(
                        [
                            c
                            for c in parts
                            if abs(y(c) - y(label)) < 4 and h["box"][0] - 3 < x(c) < h["box"][2] + 3
                        ]
                    )
                )
            if any(c["text"] for c in row[1:]):
                rows.append(row)
        if len(rows) >= 3:
            notes = [
                c
                for c in source
                if 10 < y(c) - max(map(y, periods)) < 48
                and left["box"][0] - 12 < c["box"][0]
                and c["box"][2] < right["box"][2] + 8
            ]
            return matrix(page, "paired_chart", [derived("Period"), cell([left]), cell([right])], rows, notes)


def grouped_amounts(page, source):
    """Grouped plan headings with repeating corpus and comparison subcolumns."""
    for headers in bands([c for c in source if c["text"].lower() == "corpus"]):
        if len(headers) < 2:
            continue
        pitch = median(x(b) - x(a) for a, b in zip(headers, headers[1:])) / 2
        top = y(headers[0])
        base = [c for c in source if abs(y(c) - top) < 3 and abs(x(c) - x(headers[0]) + pitch) < 5]
        if len(base) != 1 or pitch < 32:
            continue
        columns = [derived("Period"), cell(base)]
        centers = [x(base[0])]
        for head in headers:
            plan = [c for c in source if abs(x(c) - x(head) - pitch / 2) < 5 and 14 < top - y(c) < 32]
            comparison = sorted(
                [c for c in source if abs(x(c) - x(head) - pitch) < 5 and -3 < top - y(c) < 14], key=y
            )
            if len(plan) != 1 or len(comparison) != 2:
                break
            columns.extend([cell(plan + [head]), cell(plan + comparison)])
            centers.extend([x(head), x(comparison[-1])])
        if len(centers) != 1 + 2 * len(headers):
            continue
        rows = []
        for label in sorted(source, key=y):
            if (
                y(label) <= top
                or not re.fullmatch(r"\d+ years?", label["text"])
                or not 0 < centers[0] - x(label) < pitch
            ):
                continue
            row = [cell([label])]
            for center in centers:
                vals = [
                    c
                    for c in source
                    if abs(x(c) - center) < 5
                    and -4 < y(c) - y(label) < 24
                    and re.fullmatch(r"[₹`$]?[\d,.]+ (?:lakh|cr|crore)", c["text"])
                ]
                row.append(cell(vals, kind="number") if len(vals) == 1 else cell([]))
            if sum(c["status"] == "read" for c in row[1:]) >= len(centers) - 1:
                rows.append(row)
        return matrix(page, "grouped_table", columns, rows)


def listing_grid(page, parts, source):
    """Two-tier headings with a listing date and aligned numeric columns."""
    for anchor in source:
        if anchor["text"].casefold() != "listing":
            continue
        top = y(anchor)
        units = [
            c
            for c in source
            if 7 < y(c) - top < 13 and abs(x(c) - x(anchor)) < 3 and c["text"].casefold() == "date"
        ]
        if len(units) != 1:
            continue
        baseline = y(units[0])
        names = [c for c in source if abs(y(c) - baseline) < 2 and c["box"][2] < anchor["box"][0]]
        heads = sorted(
            [c for c in source if abs(y(c) - top) < 2 and x(anchor) < x(c) < x(anchor) + 185], key=x
        )
        if len(names) != 1 or len(heads) != 3:
            continue
        columns = [cell(names), cell([anchor, *units])]
        for head in heads:
            sub = [c for c in source if abs(y(c) - baseline) < 2 and abs(x(c) - x(head)) < 5]
            if len(sub) != 1:
                break
            columns.append(cell([head, *sub]))
        if len(columns) != 5:
            continue
        rows = []
        for date in sorted(source, key=y):
            if abs(x(date) - x(anchor)) > 4 or not re.fullmatch(
                r"[A-Z][a-z]{2}\s+[‘’']?\d{2,4}", date["text"]
            ):
                continue
            if not 8 < y(date) - baseline < 23:
                continue
            label = [
                c for c in source if abs(y(c) - y(date)) < 2 and abs(c["box"][0] - names[0]["box"][0]) < 3
            ]
            if len(label) != 1:
                break
            values = [c for c in parts if c["numeric"] and abs(y(c) - y(date)) < 3]
            row = [cell(label), cell([date])]
            for h in heads:
                row.append(quantity([c for c in values if abs(x(c) - x(h)) < 18]))
            if sum(c["status"] == "read" for c in row[2:]) < 2:
                break
            rows.append(row)
            baseline = y(date)
        notes = [c for c in source if 7 < y(c) - baseline < 20 and abs(c["box"][0] - names[0]["box"][0]) < 3]
        return matrix(page, "listing_table", columns, rows, notes)
