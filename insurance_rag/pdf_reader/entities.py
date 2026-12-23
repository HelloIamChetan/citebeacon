"""Exact local name spans for magazine navigation. No inferred ownership."""
from collections import defaultdict
import re

HEADERS = {label + suffix: kind for kind, labels in
           (("fund", ("fund", "scheme")), ("stock", ("stock", "company")))
           for label in labels for suffix in ("", " name")}
LABEL = re.compile(r"^(fund|scheme|stock|company)(?: name)?[ \t]*:[ \t]*([^|\n]+)", re.I | re.M)
SUFFIX = re.compile(r"\b(?:(?!(?:The|This|That|A|An|And|In|For|Both|Unlike|Compare|While|But|By|From)\b)"
                    r"[A-Z][\w&’'-]*[ \t]+){1,9}?(Fund|Limited|Ltd)\b")
GENERIC = {"fund", "scheme", "company", "stock", "total", "other", "others", "n/a", "mutual fund",
           "large cap fund", "small cap fund", "mid cap fund", "index fund", "the fund"}


def columns(grid):
    for i, cell in enumerate(grid["columns"]):
        key = " ".join((cell.get("text") or "").lower().split())
        if key in HEADERS and cell["status"] != "unread":
            yield i, HEADERS[key]


def usable(name):
    return name.casefold() not in GENERIC and any(c.isalpha() for c in name) and "[" not in name


def field_names(value):
    # Keep legal names containing "and" intact unless both sides have explicit suffixes.
    for piece in re.split(r"\s+/\s+|[;\n]|\s+vs\.?\s+", value):
        names = list(SUFFIX.finditer(piece))
        if len(names) > 1:
            yield from (m[0] for m in names if usable(m[0]))
        elif usable(piece.strip()):
            yield piece.strip()


def labels(text):
    for match in LABEL.finditer(text):
        name = match[2].strip().rstrip(".")
        for part in field_names(name):
            yield part, HEADERS[match[1].lower()]


class Catalog:
    def __init__(self, pages, grids):
        kinds = defaultdict(set)
        for page in pages:
            for name, kind in labels(page["text"]):
                kinds[name].add(kind)
            for _, grid in grids(page):
                for i, kind in columns(grid):
                    for row in grid["rows"]:
                        if len(row) == len(grid["columns"]) and row[i]["status"] != "unread":
                            for name in field_names(row[i].get("text") or ""):
                                kinds[name].add(kind)
        self.kinds = {name: next(iter(values)) for name, values in kinds.items() if len(values) == 1}
        names = sorted(self.kinds, key=lambda name: (-len(name), name))
        self.known = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)") if names else None

    def tags(self, text):
        candidates = []
        if self.known:
            candidates.extend((m.start(), m.end(), self.kinds[m[0]]) for m in self.known.finditer(text))
        candidates.extend((m.start(), m.end(), "fund" if m[1] == "Fund" else "stock")
                          for m in SUFFIX.finditer(text) if usable(m[0]))
        tags, seen, cursor = [], set(), 0
        for start, end, kind in sorted(candidates, key=lambda x: (x[0], -x[1])):
            if start < cursor:
                continue
            cursor = end
            name = text[start:end]
            if name not in seen:
                tags.append(dict(kind=kind, name=name, start=start, end=end))
                seen.add(name)
        return tags

    def spans(self, text, boundaries):
        cuts = set(m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)
                   if not re.search(r"\b(?:vs|e\.g|i\.e|Mr|Dr|[A-Z])\.$", text[:m.start()]))
        for pos in boundaries:
            if not re.search(r"(?:[,/&:–-]|\b(?:and|or|vs\.?|than|versus|with|beat|against))\s*$",
                             text[:pos], re.I):
                cuts.add(pos)
        start, left, subjects = 0, 0, set()
        for right in sorted(cuts | {len(text)}):
            names = {tag["name"] for tag in self.tags(text[left:right])}
            if names and subjects and names != subjects:
                yield start, left
                start = left
            if names:
                subjects = names
            left = right
        yield start, len(text)
