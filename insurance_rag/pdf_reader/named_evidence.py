"""Read-only projections of admitted chunks. Never change indexed text or source identity."""
import re

from . import chunks, magazine_answers
from .library import require

from .entities import HEADERS

CATEGORY = re.compile(r"\b(large|small|mid|flexi|multi)[\s-]*cap\b", re.I)
RANKING = re.compile(r"\b(best|top|highest|lowest|rank\w*|most|least)\b", re.I)
NAME = re.compile(r"(?:[A-Z][A-Za-z&'-]* ){1,9}(?:Fund|Limited|Ltd)")
METRIC = re.compile(r"^(?:AUM|NAV|price|rating|returns?)\s*[:=]", re.I)
BAD_LINK = "The cited passage doesn't identify the right fund or company. Try a more specific question."
BAD_NUMBER = "A figure didn't match its cited passage. Check the figures with local search."


def category(question):
    matches = CATEGORY.findall(question.casefold())
    if (len(matches) == 1 and re.search(r"\bfunds?\b", question, re.I)
            and not re.search(r"\blarge\s*(?:and|&)\s*mid", question, re.I)):
        return matches[0]


def comparison_category(question):
    if re.search(r"\b(best|top|which|rank\w*|compar\w*|highest|lowest|most|least)\b", question, re.I):
        return category(question)


def category_name(name, title, kind):
    """An allocation column never supplies the category of a fund."""
    if re.search(r"\blarge[\s-]*(?:&|and)?[\s-]*mid|\bfocused\b|^equity\s*:|\bTRI$", name, re.I):
        return False
    labels = CATEGORY.findall(name.casefold())
    if labels:
        return labels == [kind]
    return bool(re.fullmatch(rf"{kind}[\s-]*cap(?: funds?)?", title.strip(), re.I))


def prefer_ratings(question):
    return (bool(re.search(r"\b(?:best|top|highest rated)\b", question, re.I))
            and not re.search(r"\b(?:returns?|growth|costs?|expenses?|fees?|yield)\b", question, re.I))


def fund_rating(fields, row):
    if fields.count("fund rating") == 1 and len(fields) == len(row):
        rating = row[fields.index("fund rating")]
        if re.fullmatch(r"★{1,5}☆{0,4}", rating) and len(rating) <= 5:
            return rating.count("★")
    return 0


def top_rating_keys(items):
    """Compare only explicit Fund rating cells of complete named rows."""
    scores = {}
    for key, item in items.items():
        lines = item["text"].splitlines()
        if not item.get("subject") or len(lines) != 2:
            continue
        fields = [" ".join(field.casefold().split()) for field in lines[0].split("|")]
        row = [value.strip() for value in lines[1].split("|")]
        if not any(HEADERS.get(f) == "fund" for f in fields):
            continue
        score = fund_rating(fields, row)
        if score:
            scores[key] = score
    highest = max(scores.values(), default=0)
    return [key for key, score in scores.items() if score == highest]


def compact_ratings(hits, kind, *, keep_context=False):
    """Keep whole rows per PDF and rating. Never transfer values across rows."""
    shortest = {}
    alternative = []
    required = []
    for hit in hits:
        name = hit.get("subject")
        if not name:
            if (keep_context or hit.get("kind") == "heading" or re.search(
                    rf"\b[A-Z][\w.]+\s+{kind.title()}[ -]?[Cc]ap\b", hit["text"])):
                required.append(hit)
            continue
        lines = hit["text"].splitlines()
        if len(lines) != 2:
            required.append(hit)
            continue
        fields = [" ".join(f.casefold().split()) for f in lines[0].split("|")]
        values = [v.strip() for v in lines[1].split("|")]
        score = fund_rating(fields, values)
        if not score:
            if fields.count("vr rating") == 1 and len(fields) == len(values):
                alternative.append((hit, (name.casefold(), values[fields.index("vr rating")])))
                continue
            required.append(hit)
            continue
        # The scoreboard prefixes names with a serial number. Use the
        # normalized spelling for selection only, never for citation text.
        identity = re.sub(r"\s+fund$", "", name.casefold())
        if any(field.endswith(" rank") for field in fields):
            identity = re.sub(r"^\d+\s+", "", identity)
        key = (identity, values[fields.index("fund rating")])
        if key not in shortest or len(hit["text"]) < len(shortest[key]["text"]):
            shortest[key] = hit
    # Prefer the explicit Fund rating row over a redundant VR rating
    # only for an identical printed name (ignoring case) and star string.
    printed = {(hit["subject"].casefold(), rating) for (_, rating), hit in shortest.items()}
    required.extend(hit for hit, key in alternative if key not in printed)
    if keep_context:
        retained = {id(hit) for hit in [*shortest.values(), *required]}
        return [hit for hit in hits if id(hit) in retained]
    return [*shortest.values(), *required]


def named_rows(hit, kind, *, comparison=False):
    grid = hit.get("grid")
    if not grid:
        yield hit
        return
    columns = grid["columns"]
    fields = [" ".join((cell.get("text") or "").casefold().split()) for cell in columns]
    names = [i for i, field in enumerate(fields) if field in HEADERS]
    if not names:
        yield hit
        return
    if len(names) != 1 or fields.count("category") > 1:
        return
    header = chunks.render_row(columns)
    lines = hit["text"].splitlines()
    if lines.count(header) != 1 or columns[names[0]].get("status") == "unread":
        return
    for row in grid["rows"]:
        if len(row) != len(columns):
            continue
        name = row[names[0]]
        if name.get("status") == "unread" or not (name.get("text") or "").strip():
            continue
        if kind and "category" in fields:
            value = row[fields.index("category")]
            if value.get("status") == "unread" or not re.fullmatch(
                    rf"{kind}[\s-]*cap(?: funds?)?", (value.get("text") or "").strip(), re.I):
                continue
        elif comparison and HEADERS[fields[names[0]]] == "fund":
            if not category_name(name["text"], grid.get("title") or "", kind):
                continue
        line = chunks.render_row(row)
        if lines.count(line) != 1 or lines.index(line) <= lines.index(header):
            continue
        yield dict(hit, text=header + "\n" + line, subject=name["text"], excerpts=[header, line])


def link_names(items, refs):
    """Only annotate metric/name pairs already present in this request."""
    positions = {(item["source"], refs[k]["ordinal"]): k for k, item in items.items()
                 if refs[k].get("ordinal") is not None and refs[k].get("kind") == "prose"}
    for (source, n), k in positions.items():
        prior = positions.get((source, n-1))
        if not prior or not METRIC.match(items[k]["text"]):
            continue
        label = items[prior]["text"].strip()
        if (refs[prior]["page"] != refs[k]["page"] or refs[prior]["scope"] != refs[k]["scope"]
                or not NAME.fullmatch(label) or re.search(r"\b(is|was|has|held|owns|runs|manages)\b", label, re.I)):
            continue
        items[k].update(name_ref=prior, inferred_name=label)


def check_names(text, keys, items, anchors):
    for key in keys:
        if "name_ref" in items[key]:
            require(items[key]["name_ref"] in keys, BAD_LINK)
    normalized = " ".join(text.casefold().split())
    subjects = {item["subject"] for item in items.values() if item.get("subject")}
    mentioned = {s for s in subjects if " ".join(s.casefold().split()) in normalized}
    for subject in mentioned:
        require(any(items[k].get("subject") == subject or
                    (not items[k].get("subject") and any(
                        " ".join(subject.casefold().split()) in " ".join(span.casefold().split())
                        for span in anchors.get(k, []))) for k in keys), BAD_LINK)
    rows = [items[k] for k in keys if items[k].get("subject")]
    if rows and magazine_answers.numbers(text):
        require(len(rows) == 1 and mentioned == {rows[0]["subject"]}, BAD_LINK)
        require(magazine_answers.numbers(text) <= magazine_answers.numbers(rows[0]["text"]), BAD_NUMBER)


STAR_WORDS = ("one", "two", "three", "four", "five")
STAR = re.compile(r"\b(one|two|three|four|five|[1-5])(?:\s+|[-‐‑])stars?\b", re.I)
QUALIFIER = re.compile(r"(?:[\d.−+–—/₹$-]|\b(?:minus|negative|plus|point|to|through|out of|twenty))\s*$", re.I)


def ratings(text):
    for match in STAR.finditer(text):
        if QUALIFIER.search(text[:match.start()]):
            continue
        value = match[1].casefold()
        yield (int(value) if value.isdigit() else STAR_WORDS.index(value)+1), match


def check_ratings(claim, spans, items):
    """Project only proven star counts, leaving every other numeric check in force."""
    text = claim["answer"]
    asserted = list(ratings(text))
    if len(asserted) != len(STAR.findall(text)):
        raise ValueError("Ambiguous star count")
    if not asserted:
        require(not claim.get("review_numbers"), BAD_NUMBER)
        return text
    source = set()
    for ref in claim["evidence"]:
        key, excerpt = spans[ref]
        values = [value for value, _ in ratings(excerpt)]
        require(not items[key].get("subject") or len(values) <= 1, BAD_NUMBER)
        source.update(values)
    require(len(source) == 1 and source == {value for value, _ in asserted}, BAD_NUMBER)
    projected = text
    for value, match in reversed(asserted):
        projected = projected[:match.start()] + STAR_WORDS[value-1] + projected[match.end(1):]
    missing = set(claim.get("review_numbers", []))
    require(missing <= {str(v) for v in source}
            and not missing.intersection(magazine_answers.numbers(projected)), BAD_NUMBER)
    return projected
