"""Local evidence checks for magazine experiments. No model or answer key access."""
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re
import sqlite3
from contextlib import closing

# The model selects the source. Local rendering supplies the complete measurement.
READING_INSTRUCTIONS = """
Answer every part directly, including necessary conditions, comparison outcomes
and units such as the denominator of a price. Check adjacent passages for
definitions and unfinished sentences. Match initials to a full name in the
question only when the initials and context agree. Cite each supporting span.
Give only the requested facts and necessary qualifications. Omit commentary
from adjacent sentences that answers a different question. Check that each
statement still refers to the original subject. Keep the full scale printed
in the measurement header, even if it also mentions a starting amount.
Check the most relevant page first. Read adjacent prose together, including
causes and effects separated by a paragraph break. Connect references such
as "these" with the matching table heading and rows on the same page.
Use article or section names as navigation cues. A passage can answer the
question even when the section title is absent. Before abstaining, check
the linked image and all relevant passages for the requested facts."""

CELL_INSTRUCTIONS = """
For each table or chart measurement copy ONLY the code left of = into claim text.
Example only: if key "42" shows North | {42.2.1}=₹38 crore | {42.2.2}=7.5% per year
return {"text":"North had revenue of {42.2.1} and growth of {42.2.2}.","evidence":["42"]}.
The reader sees the full signed values with units automatically. Never type those
values, add units or repeat the annual basis. Keep row names and dates as written.
Before returning, replace each typed grid measurement with its exact code."""

CELL = re.compile(r"\{(\d+)\.(\d+)\.(\d+)\}")
NUMBER = re.compile(r"(?<!\d)[−-]?\d+(?:,\d+)*(?:\.\d+)?")
COLOURS = {"blue", "orange", "red", "green", "yellow", "purple", "grey", "black"}


def group(c):
    return c["pdf_page"], c["page_digest"], c["grid"]["ref"]


def inventory(index):
    result = {}
    with closing(sqlite3.connect((index/"magazine.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        for n, raw in db.execute("SELECT ordinal,record FROM chunks ORDER BY ordinal"):
            c = json.loads(raw)
            if c.get("grid"):
                result.setdefault(group(c), []).append(str(n))
    return result


def legend(series, leader, pairs=()):
    """Every overlapping period must agree on the same two-series ordering."""
    grid, matrix = series["grid"], leader["grid"]
    columns = [c["text"] for c in grid["columns"]]
    if (abs(series["pdf_page"]-leader["pdf_page"]) != 1 or len(columns) != 3
            or len({(s or "").lower() for s in columns[1:]} & COLOURS) != 2
            or not re.search(r"\blead(?:s|er)?\b", matrix.get("title") or "", re.I)):
        return
    title = re.sub(r"\s*\([^)]*\)\s*$", "", grid.get("title") or "").lower()
    metric = "".join(w[0] for w in title.split())
    rows = [r for r in matrix["rows"] if (r[0]["text"] or "").lower() in {title, metric}]
    if len(rows) != 1 or not metric:
        return
    years = [c["text"] for c in matrix["columns"][1:]]
    if len(set(years)) != len(years):
        return
    winners = dict(zip(years, rows[0][1:], strict=True))
    names, seen = {}, set()
    for row in grid["rows"]:
        year = row[0]["text"]
        if year not in winners:
            continue
        if year in seen or not re.fullmatch(r"FY\d{2,4}", year or ""):
            return
        seen.add(year)
        name = winners[year]["text"]
        try:
            a, b = [Decimal(c["text"]) for c in row[1:]]
        except (InvalidOperation, TypeError):
            return
        if not name or not a.is_finite() or not b.is_finite() or a == b:
            return
        index = 1 if a > b else 2
        if names.setdefault(index, name) != name:
            return
    candidates = {c["text"] for c in winners.values()}
    if len(seen) < 2 or len(candidates) != 2 or not all(candidates):
        return
    if len(names) == 1 and candidates in pairs:
        missing, = candidates - set(names.values())
        names[3-next(iter(names))] = missing
    if len(set(names.values())) == 2:
        return {columns[i]: names[i] for i in (1, 2)}


def formatted_cell(value, row, column, title):
    """Prefer printed units. A growth-rate row or column overrides currency headers."""
    value = value.replace("`", "₹").strip()
    value = re.sub(r"\bcr\.?$", "crore", value, flags=re.I)
    if not re.fullmatch(r"[−-]?[\d,]+(?:\.\d+)?", value):
        return value
    for label in (column, row, title):
        if re.search(r"%\s*pts?\b|percentage points", label, re.I):
            return value + " percentage points"
        if re.search(r"(?:^|\(|\s)%(?:$|\)|\s)", label):
            return value + ("% per year" if re.search(r"(?:%\s*(?:pa\b|p\.a\.|per year\b)|\bannualised\b|\bannualized\b)", label, re.I) else "%")
    # A starting sum describes the scenario, not the unit of a lifetime.
    if re.search(r"\b(?:years? to|duration in years|years? until)\b|\(years?\)", column, re.I) or (
        re.search(r"\bhow long\b.*\blasts?\b", title, re.I)
        and re.search(r"\byears?\b", title, re.I)
        and not re.search(r"[₹`]|\b(?:months?|days?)\b", column, re.I)
    ):
        return value + (" year" if value == "1" else " years")
    for label in (column, row, title):
        # A heading can contain both the investment and the result unit.
        # Prefer an explicit scale over a bare currency symbol before a sum.
        scale = re.search(r"[₹`]\s*(lakh\s+crore|lakh|cr(?:ore)?)\b", label, re.I)
        if scale:
            unit = " ".join(scale[1].lower().split())
            return "₹" + value + " " + ("crore" if unit == "cr" else unit)
        if re.search(r"[₹`]", label):
            return "₹" + value
    return value


class CellValues(dict):
    """Keep row and column labels local, outside the model payload."""
    def __init__(self):
        super().__init__()
        self.labels = {}
        self.aliases = {}


FIGURE = re.compile(
    r"(?P<currency>₹|Rs\.?|INR|\x60|\$|€|£)?\s*(?P<number>[−-]?\d+(?:,\d+)*(?:\.\d+)?"
    r"(?:\s+to\s+[−-]?\d+(?:,\d+)*(?:\.\d+)?)?)"
    r"(?:\s*(?P<unit>%\s*pts?\b|%|×|(?:percentage points?|per cent|percent|lakh crore|"
    r"crores?|lakhs?|cr|million|billion|bps|times|x)\b))?", re.I)
UNITS = {"per cent": "%", "percent": "%", "cr": "crore", "crores": "crore",
         "lakhs": "lakh", "times": "x", "×": "x", "% pts": "percentage points",
         "percentage point": "percentage points"}


def signature(m):
    currency = (m["currency"] or "").lower()
    if currency in {"rs", "rs.", "inr", "\x60"}:
        currency = "₹"
    unit = (m["unit"] or "").lower()
    return currency, m["number"].replace(",", "").replace("−", "-"), UNITS.get(unit, unit)


def phrase(label):
    label = re.sub(r"\([^)]*\)", " ", label.lower())
    label = re.sub(r"\b(?:share of|avg)\b", " ", label)
    label = re.sub(r"\bone[- ]year\b", "1y", label)
    return " ".join(re.findall(r"[a-z0-9]+", label))


def entity_index(grid):
    headers = [phrase(c["text"] or "") for c in grid["columns"][:2]]
    return int(len(headers) == 2 and headers[0] in {"classification", "market cap classification"}
               and headers[1] in {"company", "entity"})


def row_aliases(grids):
    """Count every row, including rows with missing values, before shortening names."""
    names = {}
    for grid in grids:
        index = entity_index(grid)
        for row in grid["rows"]:
            name = phrase(row[index]["text"] or "")
            for word in set(name.split()):
                if len(word) >= 5 and word.isalpha() and word not in {
                    "company", "limited", "group", "industries", "services", "other",
                    "total", "gross", "operating", "adjusted", "growth", "return", "share",
                }:
                    names.setdefault(word, []).append(name)
    return {word: rows[0] for word, rows in names.items() if len(rows) == 1}


def metric(text):
    for pattern, term in (
        (r"\bprofit after tax\b", "pat"),
        (r"\bearnings per share\b", "eps"),
        (r"\bprice to earnings\b", "p e"),
        (r"\b(?:increased|decreased|changed)\b", "change"),
    ):
        text = re.sub(pattern, term, text)
    return text


def label_matches(label, options, before, after, question, aliases=None):
    """A following complement or the last named axis must select this label."""
    if not label:
        return False
    # A dated closing balance may be stated as "..., reaching X in June".
    dated = re.fullmatch(r"(.+) as of ([a-z]+) (\d{4})", label)
    if dated and re.fullmatch(r"in " + dated[2] + r"(?: " + dated[3] + r")?", after):
        return (dated[1] in before and f"{dated[2]} {dated[3]}" in before
                and before.endswith(("reaching", "ending at", "to")))
    aliases = aliases or {}
    terms = sorted((options | aliases.keys()) - {""}, key=len, reverse=True)
    pattern = r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b"
    if re.fullmatch(r"fy\d{2,4}", label):
        pattern = r"\bfy\d{2,4}\b"
    following = re.match(r"(?:(?:of|in|for|the|at|was|is|fy\d+) )*" + pattern, after)
    if following:
        found = re.search(pattern, following[0])[0]
        return aliases.get(found, found) == label
    mentions = re.findall(pattern, before)
    if mentions:
        return aliases.get(mentions[-1], mentions[-1]) == label
    return set(re.findall(pattern, question)) == {label}


def bind_figures(text, unmatched, raw, cells, question):
    labels = getattr(cells, "labels", {})
    axes = {}
    for token, (row, col) in labels.items():
        k = CELL.fullmatch(token)[1]
        if k in raw:
            rows, cols = axes.setdefault(k, (set(), set()))
            rows.add(row)
            cols.add(col)
    verified = []
    for m in FIGURE.finditer(text):
        if not numbers(m["number"]) & unmatched:
            continue
        if "," in m["number"] and not re.fullmatch(r"[−-]?\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?", m["number"]):
            raise ValueError("invalid grouping")
        left = re.split(r"[.!?]\s+|\n", text[:m.start()])[-1]
        right = re.split(r"[,;!?]|\.\s|\n", text[m.end():])[0]
        before, after = phrase(left), phrase(right)
        matches = []
        for token, (row, col) in labels.items():
            k = CELL.fullmatch(token)[1]
            value = FIGURE.fullmatch(cells[token].removesuffix(" per year"))
            if k not in axes or not value or signature(value) != signature(m):
                continue
            rows, cols = axes[k]
            if not label_matches(row, rows, before, after, "", cells.aliases.get(k)):
                continue
            if label_matches(col, cols, metric(before), metric(after), metric(phrase(question))):
                matches.append(token)
        if len(matches) != 1:
            raise ValueError("unsupported numeric literal")
        verified.extend(matches)
    if unmatched - set().union(*(numbers(cells[t]) for t in verified)):
        raise ValueError("unsupported numeric literal")
    return verified


def collapse_echo(match, cells):
    token = match["token"]
    value = FIGURE.fullmatch(cells.get(token, "").removesuffix(" per year"))
    if not value or signature(value) != signature(match):
        raise ValueError("conflicting cell value")
    return token


def panel_key(record):
    """Bind source review to the page and exact grid, including row offsets."""
    data = json.dumps([record["page_digest"], record["grid"]], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def period_axis(grid):
    indices = [j for j, col in enumerate(grid["columns"])
               if (col["text"] or "").casefold() in {"period", "year"}]
    if len(indices) == 1 and 0 < indices[0] < len(grid["columns"]) - 1:
        j = indices[0]
        if all(re.fullmatch(r"FY\d{2,4}(?:[-–]\d{2,4})?", r[j]["text"] or "")
               for r in grid["rows"]):
            return j
    return 0


def measured(value, row, column, title, unit):
    rendered = formatted_cell(value, row, column, title)
    if rendered != value or not re.fullmatch(r"[−-]?[\d,]+(?:\.\d+)?", value):
        return rendered
    return rendered + {"% pa": "% per year", "%": "%", "x": "x", "": ""}[unit]


def review_digest(record):
    source = [record["pdf_page"], record["page_digest"], record["text"], record["grid"]]
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def apply_review(items, records, cells, notes):
    """Apply only source-checked readings to the current request, never the index."""
    for k, note in notes.items():
        if k not in records:
            continue
        record, item = records[k], items[k]
        if not record["page_digest"] or review_digest(record) != note["digest"]:
            raise ValueError("stale reviewed reading")
        if "acronym" in note:
            old, new = note["acronym"]
            if not all(re.fullmatch("[A-Z]{2,12}", x) for x in (old, new)):
                raise ValueError("invalid acronym")
            original = record["text"]
            corrected, count = re.subn(r"\b" + old + r"\b", new, original)
            if not count or item["text"].count(original) != 1:
                raise ValueError("ambiguous transcription")
            item["text"] = item["text"].replace(original, corrected)
            item["reviewed_acronym"] = new
        for coordinate, direction in note.get("changes", {}).items():
            token = "{" + k + "." + coordinate + "}"
            value = cells.get(token, "")
            if not re.fullmatch(r"[-−]?\d+(?:\.\d+)? percentage points", value):
                raise ValueError("invalid change cell")
            amount = Decimal(value.split()[0].replace("−", "-"))
            if not amount or direction != ("increase" if amount > 0 else "decrease"):
                raise ValueError("inconsistent direction")
            prior = token + "=" + value
            if item["text"].count(prior) != 1:
                raise ValueError("missing change cell")
            cells[token] = ("+" if amount > 0 else "") + value + " (reviewed " + direction + ")"
            item["text"] = item["text"].replace(prior + " [sign?]", prior).replace(prior, token + "=" + cells[token])


def link_explanations(items, records, question):
    from .magazine_index import related_prose
    if not re.match(r"why\b", question.strip(), re.I):
        return
    for key, first in records.items():
        following = str(first["ordinal"] + 1)
        second = records.get(following)
        if related_prose(first, second) and re.match(r"(They|It|This|These|Those)\b", second["text"].strip(), re.I):
            items[key]["following_explanation"] = following
            items[following]["explains"] = key


def prepare(items, records, groups, alternatives, panels=None, *, reviews=None, question=""):
    """Format cell coordinates, while retaining review flags and source labels."""
    cells = CellValues()
    for k, c in records.items():
        g = c["grid"]
        if not g:
            continue
        item = items[k]
        siblings = groups[group(c)]
        item["parts"] = [s for s in siblings if s in items]
        item["complete_index_grid"] = len(siblings) == len(item["parts"])
        if k in alternatives:
            item["text"] = g["title"] + " — use printed labels from the linked image only"
            continue
        if c["type"] == "chart":
            matches = []
            for j, other in records.items():
                if other["type"] != "chart" or not other["grid"]:
                    continue
                pairs = {ordinal: {v["text"] for v in peer["grid"]["columns"][1:]}
                         for ordinal, peer in records.items() if peer["type"] == "chart" and peer["grid"]
                         and peer["pdf_page"] == other["pdf_page"]
                         and len(peer["grid"]["columns"]) == 3}
                mapping = legend(c, other, pairs.values())
                if mapping:
                    sources = [j] + [n for n, pair in pairs.items() if pair == set(mapping.values())]
                    matches.append((sources, mapping))
            valid = matches
            if len(valid) == 1:
                item["inferred_legend"] = dict(sources=valid[0][0], mapping=valid[0][1],
                                                rule="legend-leaders-1")
        if "Scale labels only." in item["text"]:
            continue
        period = period_axis(g)
        entity = period or entity_index(g)
        panel = (panels or {}).get(panel_key(c))
        if panel and panel["page"] == c["pdf_page"] and panel["ref"] == g["ref"]:
            item["inferred_subject"] = panel["subject"]
            item["label"] = "Source-reviewed panel association (inferred)"
        else:
            panel = {}
        footnotes = panel.get("footnotes", {})
        if footnotes:
            item["column_notes"] = footnotes
        assignments = panel.get("rows", [("", "")] * len(g["rows"]))
        if len(assignments) != len(g["rows"]):
            raise ValueError("panel row mismatch")
        if item["complete_index_grid"] and all(n in records for n in siblings):
            cells.aliases[k] = row_aliases(records[n]["grid"] for n in siblings)
        headers = [metric(phrase(col["text"] or "")) for col in g["columns"]]
        lines = []
        for i, row in enumerate(g["rows"], 1):
            rendered = []
            measure, unit = assignments[i - 1]
            for j, cell in enumerate(row):
                value = cell.get("text") or "[unread]"
                if (j != period or value.startswith(("₹", "`"))) and cell.get("status") == "read" and NUMBER.search(value) and "[unread]" not in value:
                    token = f"{{{k}.{i}.{j}}}"
                    column = g["columns"][j]["text"] or ""
                    cells[token] = measured(value, row[period]["text"] or "", column,
                                            g.get("title") or "", unit)
                    note = footnotes.get(column)
                    if note and cells[token] == value:
                        cells[token] = formatted_cell(value, "", note, "")
                    name = item.get("inferred_legend", {}).get("mapping", {}).get(column, column)
                    if headers.count(headers[j]) == 1:
                        cells.labels[token] = phrase(row[entity]["text"] or ""), metric(phrase(name))
                    value = token + "=" + cells[token]
                rendered.append(value + (" [sign?]" if cell.get("sign_unverified") else ""))
            lines.append((measure + " · " if measure else "") + " | ".join(rendered))
        if lines:
            # Replace only the data rows, leaving titles, units and caveats visible.
            prefix = item["text"].splitlines()
            if len(prefix) > len(lines):
                item["text"] = "\n".join(prefix[:-len(lines)] + lines)
    if reviews:
        apply_review(items, records, cells, reviews)
    link_explanations(items, records, question)
    return cells


def numbers(text):
    return {x.replace(",", "").replace("−", "-") for x in NUMBER.findall(text)}


def render_cells(text, cells):
    # A range in one cell represents both endpoints.
    text = re.sub(r"(\{\d+\.\d+\.\d+\})\s*(?:to|[-–])\s*\1", r"\1", text)
    def substitute(match):
        value = cells[match["cell"]]
        prefix, suffix = match["prefix"], match["suffix"]
        if prefix and not value.startswith("₹"):
            raise ValueError("conflicting currency")
        if suffix:
            unit = suffix.strip().casefold()
            unit = {"per cent": "%", "percent": "%", "cr": "crore", "×": "x", "times": "x"}.get(unit, unit)
            if not value.casefold().replace("×", "x").removesuffix(" per year").endswith(unit):
                raise ValueError("conflicting unit")
        return value
    rendered = re.sub(r"(?P<prefix>(?:₹|\bRs\.?|`)\s*)?(?P<cell>\{\d+\.\d+\.\d+\})"
                  r"(?P<suffix>\s*(?:%|×|(?:percentage points|per cent|percent|lakh crore|crore|lakh|cr|times|x)\b))?",
                  substitute, text, flags=re.I)
    rendered = re.sub(r"(?<=\d) (years?) years?\b", r" \1", rendered, flags=re.I)
    return re.sub(r"% per year,?\s+(?:per year\b|annually\b|annuali[sz]ed\b|p\.a\.)", "% per year", rendered, flags=re.I)


def normalize_percent_words(source, claim):
    """Accept an exact written percentage, never a bare count or wrong unit."""
    words = "zero one two three four five six seven eight nine ten".split()
    for match in re.finditer(r"(?<![\w.+−-])(\d{1,2})\s*(?:per\s*cent\b|%)", claim, re.I):
        if re.search(r"(?:\b(?:minus|negative|point)|[₹$+−-])\s*$", claim[:match.start()], re.I):
            continue
        number = int(match[1])
        if number >= len(words) or match[1] != str(number):
            continue
        pattern = r"\b" + words[number] + r"\s+per\s*cent\b"
        for hit in re.finditer(pattern, source, re.I):
            if not re.search(r"(?:\b(?:minus|negative|point|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)|[−-])\s*$",
                             source[:hit.start()], re.I):
                # Replace the exact literal only. All other numbers still need support.
                claim = claim[:match.start()] + " " * len(match[0]) + claim[match.end():]
                break
    return claim


def image_literals(text, printed):
    """Match exact decimal equivalents on cited page images without rounding.

    Keep direction local to each percentage. A decline by a magnitude is
    different from a decline to a level, and does not license a positive
    value elsewhere in the same claim.
    """
    def canonical(value):
        return value.rstrip("0").rstrip(".") if "." in value else value

    values = {canonical(v) for v in printed}
    def replace(match):
        number = match[0]
        if re.search(r"\b(?:fell|declined|dropped)\s+(?:by\s+)?$", text[:match.start()], re.I
                     ) and re.match(r"\s*(?:%|per\s*cent\b)", text[match.end():], re.I):
            if not number.startswith(("-", "−")) and "-" + canonical(number) in values:
                return "-" + number
        return number

    normalized = NUMBER.sub(replace, text)
    return normalized, {n for n in numbers(normalized) if canonical(n) in values}


def resolve(answer, items, cells, image_labels, question=""):
    raw = answer["citations"]
    if not raw or any(k not in items for k in raw):
        raise ValueError("missing or invalid citation")
    cited = list(dict.fromkeys(raw))
    for k in raw:
        if "inferred_legend" in items[k]:
            cited.extend(items[k]["inferred_legend"]["sources"])
    cited = list(dict.fromkeys(s for k in cited for s in items[k].get("parts", [k])))
    def strip_id(match):
        if not set(re.findall(r"\d+", match[0])) <= set(raw):
            raise ValueError("invalid inline citation")
        return ""

    text = re.sub(r" *\[#?\d+(?:,\s*#?\d+)*\]", strip_id, answer["answer"]).strip()
    if not text:
        raise ValueError("empty answer")
    text = re.sub(r"(?P<token>" + CELL.pattern + r")\s*=\s*" + FIGURE.pattern,
                  lambda m: collapse_echo(m, cells), text, flags=re.I)
    literals = CELL.sub(" ", text)
    if "{" in literals or "}" in literals:
        raise ValueError("malformed cell")
    allowed = set()
    for k in raw:
        item = items[k]
        if k in image_labels:
            allowed.update(image_labels[k])
        source = item["text"]
        if "parts" in item:
            # Check grid values separately against their labels. Periods and
            # column labels may still be quoted directly.
            source = re.sub(r"\{\d+\.\d+\.\d+\}=[^|\n]+", "", source)
        allowed.update(numbers(source))
        if "parts" not in item:
            literals = normalize_percent_words(source, literals)
    # Dates repeated from the question describe the request, not a measured value.
    periods = re.findall(r"\b(?:FY\d{2,4}(?:[-–]\d{2,4})?|(?:19|20)\d{2})\b", question, re.I)
    for period in periods:
        literals = re.sub(r"\b" + period + r"\b(?![.%]\d)", "", literals, flags=re.I)
    page_values = set().union(*(image_labels[k] for k in raw
                                if k in image_labels and items[k].get("role") == "primary page"))
    if page_values:
        literals, equivalent = image_literals(literals, page_values)
        allowed.update(equivalent)
    unmatched = numbers(literals) - allowed
    verified = []
    if unmatched:
        table_values = set().union(*(numbers(v) for v in cells.values()))
        if any("parts" in items[k] or k in image_labels for k in raw) or unmatched & table_values:
            verified = bind_figures(CELL.sub(" ", text), unmatched, raw, cells, question)
    for match in CELL.finditer(text):
        if match[1] not in raw or match[0] not in cells:
            raise ValueError("unknown or uncited cell")
    result = dict(answer=render_cells(text, cells), citations=cited)
    if verified:
        result["verified_cells"] = verified
    elif unmatched:
        result["review_numbers"] = sorted(unmatched)
    return result


def evidence_spans(items):
    """Assign stable local references without asking the model to reproduce quotes."""
    spans = {}
    for key, item in items.items():
        text = item["text"]
        parts = [text]
        if "parts" not in item and len(text) > 500:
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        start = 0
        for i in range(0, len(parts), 2):
            end = text.index(parts[i], start) + len(parts[i])
            if i + 1 < len(parts):
                end = text.index(parts[i+1], end) + len(parts[i+1])
            ref = key if len(parts) <= 2 else f"{key}:{i//2+1}"
            spans[ref] = (key, text[start:end].strip())
            start = end
    return spans


def evidence_view(items):
    spans = evidence_spans(items)
    return [dict(item, text={ref: text for ref, (parent, text) in spans.items() if parent == key})
            for key, item in items.items()]


def resolve_claims(claims, items, cells, image_labels, question=""):
    """Keep evidence local to each claim and retain the mapping for review."""
    if not claims:
        raise ValueError("no supported claims")
    spans = evidence_spans(items)
    checked = []
    for claim in claims:
        selected = {}
        for ref in dict.fromkeys(claim["evidence"]):
            if ref not in spans:
                raise ValueError("unknown evidence reference")
            k, excerpt = spans[ref]
            words = re.findall(r"\w+", excerpt.lower())
            if (excerpt not in items[k]["text"] or not set(words) - {
                    "a", "the", "of", "in", "and", "is", "to", "company", "it", "for"}):
                raise ValueError("empty evidence")
            selected.setdefault(k, []).append(excerpt)
        scoped = {k: dict(items[k], text="\n".join(parts)) for k, parts in selected.items()}
        draft = dict(answer=claim["text"], citations=list(selected))
        result = resolve(draft, {**items, **scoped}, cells, image_labels, question)
        result["evidence"] = list(dict.fromkeys(claim["evidence"]))
        result["anchors"] = {k: parts for k, parts in selected.items() if "parts" not in items[k]}
        result["cell_refs"] = [m[0] for m in CELL.finditer(claim["text"])]
        checked.append(result)
    return dict(answer=" ".join(r["answer"] for r in checked), claims=checked,
                citations=list(dict.fromkeys(k for r in checked for k in r["citations"])))
