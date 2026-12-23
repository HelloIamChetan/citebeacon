"""Offline magazine imports and discovery over published indexes."""
from collections import Counter
import base64
import numpy as np
from contextlib import closing
import json
import os
import re
import sqlite3
import threading
import uuid

from . import chunks, financial_recovery, isolation, magazine_index as index, parse
from . import refine_verification, verification, answers, indexed_answers as qa
from .library import Problem, require
from . import named_evidence


def ingest(raw, name, progress):
    require(0 < len(raw) <= isolation.MAX_BYTES, "Choose a PDF up to 50 MB.")
    progress("Parsing")
    report = parse.inspect(raw, lambda n, total: progress(f"Parsing page {n} of {total}"))
    base = parse.ROOT / "ingest"
    for parent in (parse.HOME, parse.ROOT, base):
        require(parent.resolve() == parent, "Check the local output directories.")
        parent.mkdir(mode=0o700, exist_ok=True)
        info = parent.stat()
        require(info.st_uid == os.getuid() and not info.st_mode & 0o077,
                "Use private PDF reader directories.")
    root = base / uuid.uuid4().hex
    root.mkdir(mode=0o700)
    source, manifest, _ = parse.publish(raw, name, report, root, ingest=True)
    require(manifest["counts"]["retained"], "No readable pages. Choose a PDF with selectable text.")
    progress("Chunking")
    folder, summary = chunks.export(source, recipe=chunks.ENTITY_RECIPE)
    require(summary["chunks"], "No searchable text. Choose a different PDF.")
    progress("Verifying text")
    baseline, _ = verification.export(folder)
    progress("Checking evidence")
    comparison, _ = refine_verification.export(folder, baseline)
    progress("Checking figures")
    recovery, _ = financial_recovery.export(folder, comparison)
    progress("Indexing")
    target, _ = index.build(folder, comparison, recovery, infographics=True, charts=True)
    return target


def describe(folder, recipe):
    require(folder.resolve() == folder and re.fullmatch("[a-z0-9_]+", folder.name))
    manifest, doc, identity = index.checked_index(folder)
    require(manifest["recipe"] == recipe and manifest["vectors"] > 0)
    source = verification.source_folder(manifest["inputs"]["job"])
    receipt = json.loads((source / "receipt.json").read_bytes())
    gaps = Counter(p.get("reason") or p["status"] for p in doc["pages"] if p["status"] != "ready")
    charts = manifest.get("charts", {})
    return dict(id=identity, name=receipt["filename"], source=doc["source_sha256"],
                pages=manifest["pages"], total=len(doc["pages"]), gaps=dict(gaps),
                previews=charts.get("images", 0), chartGaps=len(charts.get("gaps", {})),
                records=manifest["vectors"] + manifest["fts_only_count"])


STOP = set("the what where when why who how which does did about this that these those are was "
           "were with have has for from and can you give tell please pdf both compare versus".split())


CAP_CATEGORY = re.compile(r"\b(large|mid|small|multi|flexi)[\s-]*cap\b", re.I)
RANKING = re.compile(r"\b(?:rank(?:ed|ing|s)?|rated|best|top|outperform\w*|returns?|growth)\b", re.I)


def fund_table_priority(record, kind, prefer_ratings):
    """Match fund identities, never the allocation columns of a portfolio."""
    grid = record.get("grid")
    if grid:
        def read(row):
            return [(c.get("text") or "").strip() if c["status"] != "unread" else "" for c in row]
        header = read(grid["columns"])
        rows = map(read, grid["rows"])
    else:
        lines = [line for line in record["text"].splitlines() if "|" in line]
        if not lines:
            return None
        header, *rows = [[cell.strip() for cell in line.split("|")] for line in lines]

    fields = [" ".join(label.casefold().split()) for label in header]
    names = [i for i, field in enumerate(fields) if named_evidence.HEADERS.get(field) == "fund"]
    if len(names) != 1 or fields.count("category") > 1:
        return None
    category = re.compile(rf"{kind}[\s-]*cap(?: funds?)?", re.I)
    best = None
    for row in rows:
        if len(row) != len(fields):
            continue
        name = row[names[0]]
        if not name or name == "[unread]":
            continue
        if "category" in fields:
            if not category.fullmatch(row[fields.index("category")]):
                continue
        elif not named_evidence.category_name(name, (grid or {}).get("title") or "", kind):
            continue
        # Same-category named rows with explicit published ratings are useful
        # for "best" questions. The rating is not a category rank.
        score = -named_evidence.fund_rating(fields, row) if prefer_ratings else 0
        best = score if best is None else min(best, score)
    return best


def fund_matches(db, query, ranked):
    """Scan all category matches, retaining hybrid tie order."""
    initial = [n for n, _, _ in ranked]
    kind = named_evidence.comparison_category(query)
    if not kind:
        return initial
    prefer_ratings = named_evidence.prefer_ratings(query)
    # The lexical top 20 can be entirely index entries like “Large Cap, 4”.
    # Read every phrase match, including rows without a semantic vector.
    expression = f'"{kind} cap" OR "{kind}cap"'
    rows = db.execute("""SELECT ordinal,record FROM terms JOIN chunks ON terms.rowid=chunks.ordinal
                         WHERE terms MATCH ? ORDER BY ordinal""", (expression,))
    priority, table_pages, context = {}, set(), {}
    for n, raw in rows:
        c = json.loads(raw)
        text = c["text"]
        if not any(m.casefold() == kind for m in CAP_CATEGORY.findall(text)):
            continue
        if re.fullmatch(r"[\w &-]+,\s*\d+(?:,\s*\d+)*", text.strip()):
            continue
        if c["type"] == "table":
            score = fund_table_priority(c, kind, prefer_ratings)
            if score is not None:
                priority[n] = score
                table_pages.add(c["pdf_page"])
            continue
        if kind == "mid" and not CAP_CATEGORY.search(re.sub(
                r"\blarge[\s-]*(?:&|and)?[\s-]*mid[\s-]*cap\b", "", text, flags=re.I)):
            continue
        if re.search(rf"\b[A-Z][\w.]+\s+{kind.title()}[ -]Cap Fund\b", text):
            priority[n] = 1
        elif RANKING.search(text) and re.search(r"\bfunds?\b", text, re.I):
            priority[n] = 2
            if re.search(r"\brank(?:ed|ing)\b", text, re.I):
                context[n] = c["pdf_page"]
        elif re.search(r"\bfunds?\b", text, re.I):
            priority[n] = 3
    for n, page in context.items():
        if page in table_pages:
            priority[n] = 1
    order = {n: pos for pos, n in enumerate(initial)}
    return sorted(priority, key=lambda n: (priority[n], order.get(n, len(order))))


def answer_order(db, selected, ranked):
    """Keep an independently retrieved continuation beside unfinished prose."""
    candidates = {n for n, _, _ in ranked}
    ordered = {}
    for n in selected:
        ordered[n] = None
        if n + 1 not in candidates or n + 1 in ordered:
            continue
        rows = db.execute("SELECT record FROM chunks WHERE ordinal IN (?, ?) ORDER BY ordinal",
                          (n, n + 1))
        first, second = (json.loads(row) for row, in rows)
        if (first["role"] == second["role"] == "passage"
                and first["pdf_page"] == second["pdf_page"]
                and first.get("article") == second.get("article")
                and first.get("section") == second.get("section")
                and re.search(r"\w$", first["text"].rstrip())):
            ordered[n + 1] = None
    return list(ordered)


def lookup(folder, query, vector, *, answering=False):
    terms = {t for t in re.findall(r"\w+", query.casefold()) if len(t) >= 3 or t.isdigit()} - STOP
    with closing(sqlite3.connect((folder / index.DB).as_uri() + "?mode=ro", uri=True)) as db:
        hits = []
        ranked = index.ranks(db, query, vector)
        comparison = named_evidence.comparison_category(query)
        selected = fund_matches(db, query, ranked)
        if not comparison:
            selected = selected[:5]
        for n in (answer_order(db, selected, ranked) if answering else selected):
            row, data = db.execute("SELECT record,vector FROM chunks WHERE ordinal=?", (n,)).fetchone()
            record = json.loads(row)
            if answering:
                score = float(np.frombuffer(data, dtype="<f4") @ vector) if data else 0
                if score < .55 and not terms.intersection(re.findall(r"\w+", record["text"].casefold())):
                    continue
            hits.append(dict(page=record["pdf_page"], text=record["text"], role=record["role"],
                             review=record["role"] == "review_only" or record["method"] != "native"))
            if not answering and "entities" in record:
                hits[-1]["entities"] = record["entities"]
            if answering:
                hits[-1].update(grid=record.get("grid") if record.get("type") == "table" else None,
                                ordinal=n, kind=record.get("type"),
                                scope=(record.get("article"), record.get("section"), record.get("inferred_article")))
            if not comparison and len(hits) == 5:
                break
        return hits


class Indexes:
    def __init__(self, provider=None):
        self.provider = provider or answers.OpenAI()
        self.prefs = qa.Preferences()
        self.lock = threading.Lock()
        self.job = dict(busy=False, stage="")
        self.entries = {}
        self.current = []
        self.refresh_lock = threading.Lock()

    def refresh(self):
        with self.refresh_lock:
            return self._discover()

    def _discover(self):
        found, unavailable = {}, 0
        recipe = index.le.recipe_hash(index.model_recipe())
        require(index.HOME.resolve() == index.HOME, "Check the index directory.")
        folders = [p for p in index.HOME.glob("*") if not p.name.startswith(".") and p.is_dir()]
        for folder in sorted(folders, key=lambda p: (p.lstat().st_mtime_ns, p.name), reverse=True):
            try:
                item = describe(folder, recipe)
                found.setdefault(item["source"], (folder, item))
            except Exception:
                unavailable += 1
        with self.lock:
            self.entries.update({item["id"]: (folder, item) for folder, item in found.values()})
            self.current = [item["id"] for _, item in found.values()]
        return dict(items=[item for _, item in found.values()], unavailable=unavailable)

    def search(self, query, selected):
        require(isinstance(query, str) and len(query) <= 500 and re.search(r"\w", query),
                "Enter words or numbers, up to 500 characters.")
        with self.lock:
            keys = [selected] if selected else self.current
            targets = [(key, *self.entries[key]) for key in keys if key in self.entries]
        require(targets, "Refresh the library and choose an available PDF.")
        try:
            recipe, encoder = index.model()
            vectors, _ = encoder.embed([query], "query")
        except Exception:
            raise Problem("Check the local BGE model and try a shorter search.") from None
        results, failed = [], []
        for key, folder, item in targets:
            try:
                require(describe(folder, recipe)["id"] == key)
                hits = lookup(folder, query, vectors[0])
                results.append(dict(name=item["name"], hits=hits))
            except Exception:
                failed.append(item["name"])
        return dict(results=results, failed=failed)

    def configure(self, data):
        if "id" in data:
            with self.lock:
                require(data["id"] in self.current, qa.CHANGED)
                source = self.entries[data["id"]][1]["source"]
            return self.prefs.update(data["revision"], None, None, source, data["private"])
        return self.prefs.update(data["revision"], data["enabled"], data["cap"])

    def _scope(self, ids, selected, revision):
        settings = self.prefs.settings()
        require(settings["enabled"] and settings["revision"] == revision, qa.CHANGED)
        with self.lock:
            require(ids and ids == ([selected] if selected else self.current)
                    and all(key in self.current for key in ids), qa.CHANGED)
            return [(folder, item) for key in ids for folder, item in [self.entries[key]]
                    if item["source"] not in settings["private"]]

    def ask(self, query, selected, ids, revision):
        require(isinstance(query, str) and len(query) <= 500 and re.search(r"\w", query),
                "Enter a question up to 500 characters.")
        targets = self._scope(ids, selected, revision)
        require(targets, "These PDFs are local only. Use local search or change sharing.")
        recipe, encoder = index.model()
        try:
            vectors, _ = encoder.embed([query], "query")
        except Exception:
            raise Problem("Check the local model and try a shorter question.") from None

        def check():
            for folder, item in targets:
                self._verify(folder, item, recipe)
            require(targets == self._scope(ids, selected, revision), qa.CHANGED)

        groups = []
        for folder, item in targets:
            self._verify(folder, item, recipe)
            hits = lookup(folder, query, vectors[0], answering=True)
            groups.append(dict(id=item["id"], filename=item["name"], hits=hits,
                               name=f'{item["name"]} · {item["source"][:8]}'))
        items, refs, omitted = qa.packet(query, groups)
        claims = []
        if items:
            body = qa.render(query, items)
            check()
            reply = self.prefs.request(self.provider, body, revision)
            check()
            claims = qa.validate(reply, items, refs)
        return dict(claims=claims, ranking=bool(named_evidence.RANKING.search(query)),
                    omitted=omitted, searched=[g["name"] for g in groups],
                    partial=[g["name"] for g, (_, item) in zip(groups, targets)
                             if item["gaps"] or item["pages"] < item["total"] or item["chartGaps"]])

    @staticmethod
    def _verify(folder, item, recipe):
        try:
            require(describe(folder, recipe) == item)
        except Exception:
            raise Problem("Source unavailable or changed. Refresh and ask again.") from None

    def page(self, id, page):
        with self.lock:
            require(id in self.entries, qa.CHANGED)
            folder, item = self.entries[id]
        require(type(page) is int and 1 <= page <= item["total"], "Invalid PDF page.")
        recipe = index.le.recipe_hash(index.model_recipe())
        self._verify(folder, item, recipe)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        source = verification.source_folder(manifest["inputs"]["job"])
        raw = (source / "original.pdf").read_bytes()
        require(parse.digest(raw) == item["source"], qa.CHANGED)
        width, height, rgb = isolation.preview(raw, page)
        return dict(width=width, height=height, rgb=base64.b64encode(rgb).decode())

    def status(self):
        with self.lock:
            return self.job.copy()

    def start(self, raw, name, *, private=False, revision=None):
        require(name.lower().endswith(".pdf") and len(name) <= 255 and name.isprintable()
                and "/" not in name and "\\" not in name, "Choose a PDF with a simple filename.")
        with self.lock:
            require(not self.job["busy"], "An import is running. Wait for it to finish.")
            if private:
                self.prefs.update(revision, None, None, parse.digest(raw), True)
            self.job = dict(busy=True, stage="Starting", name=name)
            try:
                threading.Thread(target=self._run, args=(raw, name), daemon=False).start()
            except RuntimeError:
                self.job = dict(busy=False, stage="")
                raise Problem("Could not start the import. Restart the reader.") from None
            return self.job.copy()

    def _run(self, raw, name):
        def progress(stage):
            with self.lock:
                self.job["stage"] = stage
        try:
            target = ingest(raw, name, progress)
            progress("Validating index")
            item = describe(target, index.le.recipe_hash(index.model_recipe()))
            outcome = dict(stage="Indexed", id=item["id"])
        except (Problem, isolation.WorkerError) as exc:
            outcome = dict(stage="Failed", message=str(exc))
        except Exception:
            stage = self.status()["stage"]
            outcome = dict(stage="Failed", message=f"{stage} failed. Check the PDF, signed helpers, "
                           "free space and local BGE files, then upload again.")
        with self.lock:
            self.job = dict(busy=False, name=name, **outcome)
