"""Review-only acquisition grids for a fresh standalone magazine index."""
from collections import defaultdict
import json
import re

from ..inspection_artifacts import canonical, digest
from . import chunks, figures, isolation, verification
from .figures import x, y

RULE = "acquisition-columns-1"
AMOUNT = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
MULTIPLE = re.compile(r"[0-9]+(?:\.[0-9]+)?[xX]")
YEAR = re.compile(r"(?:19|20)[0-9]{2}")
LABELS = (r"consideration", r"\([₹\x60]?\s*(?:cr\.?|crore)\)", r"valuation", r"\(price-to-sales\)")
WARNING = "Inferred columns. Check signs, decimal points, currency and relationships against the PDF."


def positioned_lines(words):
    grouped = defaultdict(list)
    for word in words:
        grouped[tuple(word["line"])].append(word)
    for items in grouped.values():
        items.sort(key=lambda w: w["box"][0])
        yield dict(text=" ".join(w["text"] for w in items),
                   box=[min(w["box"][i] for w in items) for i in (0, 1)] +
                       [max(w["box"][i] for w in items) for i in (2, 3)],
                   evidence=[dict(text=w["text"], box=w["box"]) for w in items])


def number(line):
    return dict(figures.cell(line["evidence"], kind="number"), sign_unverified=True)


def extract(page, words):
    """Transcribe only a complete, uniquely aligned stack of acquisition columns."""
    lines = list(positioned_lines(words))
    labels = []
    for pattern in LABELS:
        matches = [l for l in lines if re.fullmatch(pattern, l["text"], re.I)]
        if len(matches) != 1:
            return None
        labels.append(matches[0])
    cost, unit, valuation, ratio = labels
    edges = [l["box"][2] for l in labels]
    if (max(edges) - min(edges) > 4 or not 0 < y(unit)-y(cost) <= 18
            or not 0 < y(ratio)-y(valuation) <= 18 or y(valuation)-y(unit) < 15):
        return None

    # Each year anchors one vertical lane, even if icons stagger the amounts.
    years = sorted((l for l in lines if YEAR.fullmatch(l["text"])
                    and 20 < y(cost)-y(l) < 150 and l["box"][0] > max(edges)), key=x)
    if not 2 <= len(years) <= 10 or max(map(y, years))-min(map(y, years)) > 3:
        return None
    if any(x(b)-x(a) < 45 for a, b in zip(years, years[1:])):
        return None
    top = min(l["box"][1] for l in years)
    band = [l for l in lines if top <= y(l) <= ratio["box"][3] and l not in labels]
    if len(band) != 4 * len(years):
        return None
    retained = figures.lines(page)
    rows = []
    for i, year in enumerate(years):
        lane = sorted((l for l in band if abs(x(l)-x(year)) <= 8), key=y)
        if len(lane) != 4 or lane[0] is not year:
            return None
        _, company, amount, multiple = lane
        left = (x(years[i-1])+x(year))/2 if i else max(edges)
        right = (x(year)+x(years[i+1]))/2 if i+1 < len(years) else page["width"]
        if any(not left < l["box"][0] < l["box"][2] < right for l in lane):
            return None
        if any(a["box"][3] >= b["box"][1] for a, b in zip(lane, lane[1:])):
            return None
        if (not re.search("[a-zA-Z]{2}", company["text"]) or y(company) >= y(cost)
                or not any(l["text"] == company["text"] and abs(x(l)-x(company)) <= 2
                           and abs(y(l)-y(company)) <= 2 for l in retained)
                or not y(cost) <= y(amount) < y(valuation)
                or not AMOUNT.fullmatch(amount["text"]) or not MULTIPLE.fullmatch(multiple["text"])
                or abs(y(multiple)-(y(valuation)+y(ratio))/2) > 6):
            return None
        rows.append([figures.cell(company["evidence"]), number(year), number(amount), number(multiple)])
    if len({row[0]["text"].casefold() for row in rows}) != len(rows):
        return None
    return dict(type="acquisition_table", rule=RULE, status="inferred", method="native",
                page=page["page"], title="Acquisitions (derived)", notes=[WARNING], rows=rows,
                columns=[figures.derived("Company (derived)"), figures.derived("Year (derived)"),
                         figures.cell(cost["evidence"] + unit["evidence"]),
                         figures.cell(valuation["evidence"] + ratio["evidence"])])


def candidate(page):
    classification = page["classification"]
    return (page["method"] == "native" and "figure_unresolved" in page["flags"]
            and "corroborated_cover_only" not in page["flags"] and not page["prior_ad"]
            and classification["label"] == "editorial" and classification["action"] == "keep_editorial"
            and not classification["regions"] and not page["figures"] and not page["structures"]
            and all(re.search(rf"^{label}$", page["text"], re.I | re.M) for label in ("consideration", "valuation")))


def supplement(folder, identity, records):
    active, doc, _, raw = verification.inputs(folder)
    chunks.require(active == identity, "Changed source for acquisition extraction")
    worker = isolation.bundle(financial=True)[1]
    header = dict(count=len(doc["pages"]), source=doc["source_sha256"], policy=isolation.POLICY)
    summary = dict(rule=RULE, worker=worker, added=[], unresolved=[])
    for page in filter(candidate, doc["pages"]):
        n = page["page"]
        data, _ = isolation.run(raw, n, financial=True, manifest=header, expected_worker=worker)
        reading = json.loads(data)
        chunks.require(reading.get("route") == "native" and reading.get("words"),
                       f"Check financial reader for page {n}: {reading.get('gap', 'missing native words')}")
        grid = extract(page, reading["words"])
        if not grid:
            summary["unresolved"].append(n)
            continue
        grid.update(worker=worker, ref=RULE + "/" + digest(canonical([worker, header, grid])))
        groups = list(chunks.row_groups(grid))
        if len(groups) != 1:
            summary["unresolved"].append(n)
            continue
        start, end, text = groups[0]
        grid.update(row_start=start, row_end=end)
        meta = chunks.attach(doc, page, {}, {}, None)
        meta["quality_flags"] = [*page["flags"], "inferred_acquisition_columns"]
        record = chunks.make_chunk(meta, "table", text, [], grid, len(records))
        chunks.require(record["role"] == "review_only", "Expected a review-only acquisition table")
        record["metadata_digest"] = digest(canonical(chunks.metadata(record)))
        records.append(record)
        summary["added"].append(dict(page=n, ordinal=record["ordinal"], rows=end))
    return summary
