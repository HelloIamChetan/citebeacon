"""Build or search one local BGE-small magazine. All hits are discovery only."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
import tempfile

import numpy as np

from .. import learning_embeddings as le
from ..inspection_artifacts import ROOT, canonical, digest, file_digest
from ..learning_backends.onnx_token_encoder_3 import ContextError
from . import acquisitions, chart_images, isolation, magazine_router, parse, verification
from .chunks import ENTITY_RECIPE, require

HOME = parse.HOME / "embeddings"
DB = "magazine.sqlite"
SCHEMA = "magazine-discovery-1"
DEFAULT_LIMIT = 5


def model_recipe():
    recipe = le.load_recipe(ROOT / "config/learning-embeddings/bge-small.v3.recipe.json")
    recipe["runtime"]["batch_size"] = 16
    return recipe


def model():
    recipe = model_recipe()
    return le.recipe_hash(recipe), le.encoder(recipe)


def notes(folder, filename, doc):
    require(folder.resolve().parent == (parse.HOME / "verification").resolve(), "Select local verification folders")
    raw = (folder / "manifest.json").read_bytes()
    m = json.loads(raw)
    data = (folder / filename).read_bytes()
    require(m["source"] == doc["source_sha256"] and m["parse_id"] == doc["parse_id"]
            and digest(data) == m["artifacts"][filename]
            and file_digest(folder / "report.md") == m["artifacts"]["report.md"], "Mismatched review artifacts")
    return digest(raw), m, [json.loads(line) for line in data.splitlines()]


def inputs(folder, comparison, recovery):
    identity, doc, records, _ = verification.inputs(folder)
    a, base, checks = notes(comparison, "verification.jsonl", doc)
    b, supplement, extra = notes(recovery, "recovery.jsonl", doc)
    require(base["recipe"] == "local-evidence-2" and base["chunk_manifest"] == identity
            and supplement["recipe"] == "financial-recovery-1" and supplement["baseline"] == a,
            "Use the comparison and recovery for this chunk export")
    checked = [c for c in records if c["role"] in ("passage", "review_only")]
    counts = {}
    targets = []
    for c, r in zip(checked, checks, strict=True):
        require(all(c[k] == r[k] for k in ("chunk_id", "metadata_digest", "text_digest", "pdf_page", "role")),
                "Verification membership mismatch")
        counts[c["chunk_id"]] = dict(sentences=r["eligible"], label=bool(r.get("label_wording")),
                                     cells=r["table_values"])
        if (c["type"] == "table" and c["grid"]) or any(s["status"] == "numeric_agreement" for s in r["sentences"]):
            targets.append(c)
    for c, r in zip(targets, extra, strict=True):
        require(r["chunk_id"] == c["chunk_id"] and r["page"] == c["pdf_page"], "Recovery membership mismatch")
        entry = counts[c["chunk_id"]]
        entry["sentences"] += len(r["sentences"])
        entry["cells"] += len(r["cells"])
    refs = dict(chunks=folder.resolve().name, chunk_manifest=identity, source=doc["source_sha256"],
                parse_id=doc["parse_id"], comparison=a, recovery=b,
                job=json.loads((folder / "manifest.json").read_bytes())["receipt"]["job"])
    return refs, records, counts


def context(c):
    fields = []
    if c["article"] and not c["inferred_article"]:
        fields.extend(c["article"]["fields"][k] for k in ("title", "subtitle", "category"))
    if c["section"]:
        fields.append(c["section"]["heading"])
    return list(dict.fromkeys(f["value"] for f in fields if f["value"] and f["value"] != c["text"]))


def prepare(c, encoder):
    parts = context(c)
    for prefix in (parts, []):
        text = "\n".join([*prefix, c["text"]])
        try:
            return text, len(encoder.encode(text)[0]), "\n".join(prefix)
        except ContextError as exc:
            if not prefix:
                return None, exc.count, ""


def store(db, rows):
    db.execute("""CREATE TABLE chunks(ordinal INTEGER PRIMARY KEY, id TEXT UNIQUE, record TEXT,
               checks TEXT, input_hash TEXT, tokens INTEGER, vector BLOB)""")
    db.execute("CREATE VIRTUAL TABLE terms USING fts5(body, context)")
    db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?)", (r[:7] for r in rows))
    db.executemany("INSERT INTO terms(rowid,body,context) VALUES (?,?,?)", ((r[0], *r[7:]) for r in rows))
    saved = db.execute("""SELECT c.*,t.body,t.context FROM chunks c JOIN terms t
                          ON c.ordinal=t.rowid ORDER BY c.ordinal""").fetchall()
    require(saved == rows and db.execute("SELECT count(*) FROM terms").fetchone()[0] == len(rows),
            "Incomplete magazine index")
    db.execute("INSERT INTO terms(terms) VALUES ('integrity-check')")


def build(folder, comparison, recovery, *, infographics=False, charts=False):
    refs, records, counts = inputs(folder, comparison, recovery)
    extra = acquisitions.supplement(folder, refs["chunk_manifest"], records) if infographics else None
    recipe, encoder = model()
    selected = [c for c in records if c["role"] != "grid_source"]
    require(not HOME.is_symlink(), "Invalid embeddings folder")
    HOME.mkdir(mode=0o700, exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=HOME, prefix=".building-"))
    previews = {}
    if charts:
        previews, workers = chart_images.extract(folder, refs["chunk_manifest"], selected, dest)
    bodies = [chart_images.search_text(c, previews.get(c["ordinal"])) for c in selected]
    prepared = [prepare(dict(c, text=body), encoder) for c, body in zip(selected, bodies, strict=True)]
    texts = [t for t, _, _ in prepared if t is not None]
    require(texts, "No embeddable records")
    vectors, lengths = encoder.embed(texts)
    encoder.validate_vectors(vectors)
    require(vectors.shape == (len(texts), 384) and vectors.dtype == np.float32
            and lengths == [n for t, n, _ in prepared if t is not None], "BGE output mismatch")
    stream = iter(vectors)
    rows, overflow = [], []
    for c, body, (text, tokens, prefix) in zip(selected, bodies, prepared, strict=True):
        if text is None:
            overflow.append(c["ordinal"])
        rows.append((c["ordinal"], c["chunk_id"], canonical(c).decode(),
                     json.dumps(counts.get(c["chunk_id"])), digest(text.encode()) if text else None,
                     tokens, next(stream).astype("<f4").tobytes() if text else None, body, prefix))
    with closing(sqlite3.connect(dest / DB)) as db, db:
        store(db, rows)
        if charts:
            db.execute("CREATE TABLE charts(ordinal INTEGER PRIMARY KEY, info TEXT NOT NULL)")
            db.executemany("INSERT INTO charts VALUES (?,?)",
                           ((n, canonical(data).decode()) for n, data in previews.items()))
            for c in selected:
                if c["ordinal"] in previews:
                    chart_images.validate(dest, c, previews[c["ordinal"]])
    encoder.check_files()
    require(refs == inputs(folder, comparison, recovery)[0], "Magazine changed during embedding")
    manifest = dict(schema=SCHEMA, inputs=refs, model=encoder.profile["model_id"], recipe=recipe,
                    dimension=384, vectors=len(texts), max_tokens=max(lengths), fts_only=overflow,
                    fts_only_count=len(overflow), omitted_grid_sources=len(records)-len(selected),
                    pages=len({c["pdf_page"] for c in selected}), roles=Counter(c["role"] for c in selected),
                    types=Counter(c["type"] for c in selected), database=file_digest(dest / DB))
    if charts:
        require(isolation.bundle(parser=True)[1] == workers["parser"]
                and isolation.bundle(verify=True)[1] == workers["ocr"], "Chart helper changed during build")
        manifest["charts"] = dict(workers=workers, records=len(previews),
                                  images=len({v["png"] for v in previews.values() if "png" in v}),
                                  gaps={str(n): v["gap"] for n, v in previews.items() if "gap" in v})
    if extra:
        require(isolation.bundle(financial=True)[1] == extra["worker"], "Financial reader changed during build")
        manifest["infographics"] = extra
    (dest / "manifest.json").write_bytes(parse.encoded(manifest))
    target = HOME / dest.name.removeprefix(".building-")
    dest.rename(target)
    return target, manifest


def diverse_top(numbers, groups, limit=20):
    seen, first, rest = set(), [], []
    for n in numbers:
        group = groups.get(n)
        if group is not None and group in seen:
            rest.append(n)
            continue
        seen.add(group)
        first.append(n)
        if len(first) == limit:
            return first
    return (first + rest)[:limit]


def ranks(db, query, vector):
    terms = list(dict.fromkeys(re.findall(r"\w+", query.lower())))
    require(terms, "Enter words or numbers to search")
    expression = " OR ".join(f'"{word}"' for word in terms)
    groups = {n: (page, ref) for n, page, ref in db.execute("""
        SELECT ordinal,json_extract(record,'$.pdf_page'),json_extract(record,'$.grid.ref')
        FROM chunks WHERE json_extract(record,'$.recipe.partition')=?
        AND json_extract(record,'$.type')='table' AND json_extract(record,'$.grid.ref') IS NOT NULL
        AND json_extract(record,'$.entity_rows')=1""", (ENTITY_RECIPE["partition"],))}
    matches = db.execute(
        "SELECT rowid FROM terms WHERE terms MATCH ? ORDER BY bm25(terms,1,0.5),rowid", (expression,))
    lexical = diverse_top((n for n, in matches), groups)
    scores = [(n, float(np.frombuffer(data, dtype="<f4") @ vector))
              for n, data in db.execute("SELECT ordinal,vector FROM chunks WHERE vector IS NOT NULL")]
    semantic = diverse_top((n for n, _ in sorted(scores, key=lambda pair: (-pair[1], pair[0]))), groups)
    legs = [{n: i for i, n in enumerate(leg, 1)} for leg in (semantic, lexical)]
    combined = Counter()
    for leg in legs:
        for n, position in leg.items():
            combined[n] += 1/(60+position)
    return [(n, legs[0].get(n), legs[1].get(n)) for n in sorted(combined, key=lambda n: (-combined[n], n))]


def prose_scope(c):
    if c["type"] == "prose" and c["article"] and not c["inferred_article"]:
        return c["pdf_page"], c["article"]["id"], (c["section"] or {}).get("id")


def display_groups(records, ranked, limit=DEFAULT_LIMIT):
    """Keep fused order, showing shared passages once per question."""
    by_id = {c["chunk_id"]: c for c in records.values()}
    shown = {}
    count = 0
    for n, _, _ in ranked:
        hit = records[n]
        scope = prose_scope(hit)
        group = []
        for label, c in [("Match", hit),
                         ("Before", by_id.get(hit["previous_chunk_id"])),
                         ("After", by_id.get(hit["next_chunk_id"]))]:
            if label != "Match":
                back = "next_chunk_id" if label == "Before" else "previous_chunk_id"
                if not scope or not c or prose_scope(c) != scope or c[back] != hit["chunk_id"]:
                    continue
            key = c["chunk_id"]
            if scope:
                key = (scope, c["text"], c["method"], c["role"], tuple(c["quality_flags"]))
            if key in shown:
                if label == "Match":
                    break
                group.append((label, shown[key], True))
            else:
                shown[key] = c["ordinal"]
                group.append((label, c["ordinal"], False))
        if group:
            yield group
            count += 1
            if count == limit:
                return


def related_prose(first, second, *, inferred=False):
    """Adjacent prose only. Never bridge page, ownership or section boundaries."""
    if not second or first["ordinal"] + 1 != second["ordinal"]:
        return False
    def identity(c):
        owner = c["article"] or (c["inferred_article"] if inferred else None)
        if (c["type"] == "prose" and owner and owner.get("id") and c["page_digest"]
                and not (c["article"] and c["inferred_article"])):
            return (c["pdf_page"], c["page_digest"], owner["id"],
                    bool(c["inferred_article"]), (c["section"] or {}).get("id"))
    scope = identity(first)
    return bool(scope and scope == identity(second))


def continuation(records, hit):
    """Suggest a single fragment without rewriting the stored reading order."""
    n = hit["ordinal"] + 1
    if hit["text"].rstrip().endswith(":") and related_prose(hit, records.get(n), inferred=True):
        return n
    scope = prose_scope(hit)
    if (not scope or not scope[1] or hit["next_chunk_id"] or not hit["page_digest"]
            or not re.search(r"[\w,-]$", hit["text"].rstrip())):
        return None
    while n in records:
        c = records[n]
        if (c["page_digest"] != hit["page_digest"] or c["pdf_page"] != scope[0]
                or not c["article"] or c["article"]["id"] != scope[1] or c["inferred_article"]
                or (c["section"] or {}).get("id") != scope[2]):
            break
        if c["type"] != "caption":
            if prose_scope(c) == scope and re.match(r"[a-z(]", c["text"].lstrip()):
                return n
            break
        n += 1
    return None


def heading_callout(records, n):
    """Heading callout v1. Never use a series of axis ticks as a reading."""
    head = records[n]
    owner = (head["article"] or {}).get("id")
    if (head["type"] != "heading" or not owner or head["inferred_article"]
            or not head["page_digest"]):
        return
    for j in range(n + 1, n + 4):
        part = records.get(j)
        if (not part or part["type"] not in {"caption", "prose"}
                or part["inferred_article"] or (part["article"] or {}).get("id") != owner
                or part["page_digest"] != head["page_digest"] or part["pdf_page"] != head["pdf_page"]
                or (part["section"] or {}).get("id") != (head["section"] or {}).get("id")):
            return
        text = " ".join(part["text"].split())
        if part["type"] == "caption" and (text.count(";") >= 2 or not re.search(r"\d", text)):
            continue
        unit = re.search(r"(?:[₹$]\s*\d|\d\s*(?:%|per cent|crore|lakh|million|billion))", text, re.I)
        if unit and len(text.split()) >= 6 and (" — " in text or text.endswith((".", "!"))):
            return j
        return


def following_context(records, query, hits):
    """Return independent explanatory passages, without joining sections."""
    if not re.match(r"why\b", query.strip(), re.I):
        return
    seen = set(hits)
    added = 0
    for n in hits:
        hit = records[n]
        scope = prose_scope(hit)
        if not scope or not scope[1] or not hit["page_digest"]:
            continue
        for offset in (1, 2):
            other = records.get(n + offset)
            if (not other or other["page_digest"] != hit["page_digest"]
                    or other["pdf_page"] != scope[0] or other["inferred_article"]
                    or (other["article"] or {}).get("id") != scope[1]
                    or (other["section"] or {}).get("id") != scope[2]):
                break
            if other["type"] == "heading" and offset == 1:
                continue
            if other["type"] == "prose" and n + offset not in seen:
                yield n, n + offset
                seen.add(n + offset)
                added += 1
                if added == 2:
                    return
            break


def missing_context(records, query, selected):
    """Find at most two independent passages adjacent to incomplete search hits."""
    words = set(re.findall(r"\w+", query.casefold()))
    seen = set(selected)
    for n in sorted(selected):
        hit = records[n]
        text = hit["text"].strip()
        owner = hit["article"] or hit["inferred_article"]
        if not owner or not owner.get("id") or not hit["page_digest"] or hit["type"] not in {"prose", "heading"}:
            continue
        title = re.findall(r"\w+", text.casefold())
        definition = 1 <= len(title) <= 6 and set(title) <= words and not re.search(r"[.!?]$", text)
        fragment = text.endswith((",", "-", ":", "–")) or bool(re.search(r"\w$", text) and len(title) > 12)
        if not (definition or fragment):
            continue
        for j in (n + 1, n + 2):
            part = records.get(j)
            if not part or not part["page_digest"] or part["pdf_page"] not in {hit["pdf_page"], hit["pdf_page"] + 1}:
                break
            if ((part["article"] or part["inferred_article"] or {}).get("id") != owner["id"]
                    or (part["section"] or {}).get("id") != (hit["section"] or {}).get("id")):
                break
            same = part["pdf_page"] == hit["pdf_page"]
            if same and part["page_digest"] != hit["page_digest"]:
                break
            if part["type"] == "caption" and same and fragment:
                continue
            if part["type"] == "prose" and j not in seen and (
                    (definition and same) or (fragment and re.match(r"[a-z(]", part["text"].lstrip()))):
                yield j
                seen.add(j)
                if len(seen) >= len(selected) + 2:
                    return
            break


def prose_matches(records, query, selected):
    """Rescue distinctive words that a company name can crowd out of the top five."""
    def stems(text):
        words = re.findall(r"[a-z]{4,}", text.casefold())
        return {re.sub(r"(?<=[a-z]{4})(?:ed|ers?|ing|s)$", "", w) for w in words
                if w not in {"what", "where", "which", "from", "with", "were", "that",
                             "their", "does", "have", "when", "this", "than", "into"}}

    target = stems(query)
    pages = {records[n]["page_digest"] for n in selected}
    hits = {n: stems(c["text"]) & target for n, c in records.items()
            if c["type"] == "prose" and c["page_digest"]}
    freq = Counter(word for words in hits.values() for word in words)
    ranked = []
    for n, words in hits.items():
        if not words or n in selected:
            continue
        same = records[n]["page_digest"] in pages
        if len(words) < 2 and not (same and min(freq[w] for w in words) <= 5):
            continue
        score = sum(math.log((len(hits)+1)/freq[w]) for w in sorted(words))
        ranked.append((-score, not same, n))
    return [n for _, _, n in sorted(ranked)[:3]]


def row_matches(records, query):
    """Exact phrase lookup for named rows, even when their page was not ranked."""
    def phrase(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    question = " " + phrase(query) + " "
    matches = []
    for n, c in records.items():
        if not c["grid"] or not c["page_digest"]:
            continue
        for row in c["grid"].get("rows", []):
            label = phrase((row[0]["text"] or "").split(" / ")[0])
            if len(label.split()) >= 2 and len(label) >= 6 and " " + label + " " in question:
                matches.append((-len(label), n))
    return list(dict.fromkeys(n for _, n in sorted(matches)))[:2]


def grid_context(records, previews, query, selected):
    """Return whole nearby grids in deterministic priority order, without new ranks."""
    def page(c):
        return c["pdf_page"], c["page_digest"]

    def terms(text):
        return set(re.findall(r"\w{3,}", text.casefold())) - {
            "the", "and", "for", "what", "how", "was", "are", "from", "which", "with"}

    pages = Counter(page(records[n]) for n in selected)
    exact = set(row_matches(records, query))
    grids = defaultdict(list)
    labels = defaultdict(set)
    for n in selected:
        c = records[n]
        labels[page(c)].add(chart_images.key(c["text"].split("\n")[0]))
    for n, c in sorted(records.items()):
        if c["grid"] and c["page_digest"] and (page(c) in pages or n in exact):
            grids[page(c), c["grid"]["ref"]].append(n)
    words = terms(query)
    candidates = []
    for (source, _), numbers in grids.items():
        direct = bool(selected.intersection(numbers))
        grid = records[numbers[0]]["grid"]
        title = chart_images.key(chart_images.heading(grid)) if grid.get("title") else ""
        matched = bool(title and title in labels[source])
        body = "\n".join(records[n]["text"] for n in numbers)
        overlap = len(terms(body) & words)
        named = bool(exact.intersection(numbers))
        if direct or named or matched or overlap or pages[source] >= 2:
            candidates.append((not direct, not named, not matched, -pages[source], -overlap, numbers))

    def images(numbers):
        return {previews[n]["png"] for n in numbers if "png" in previews.get(n, {})}

    used = images(selected)
    count = size = 0
    for *_, numbers in sorted(candidates):
        extra = [n for n in numbers if n not in selected]
        if not extra:
            continue
        added = sum(len(chart_images.search_text(records[n], previews.get(n)).encode()) for n in extra)
        pngs = images(extra)
        if (len(numbers) > 8 or count+len(extra) > 16 or added > 16384
                or size+added > 32768 or len(used | pngs) > 4):
            print(f"Skipped related grid starting at #{numbers[0]} · context limit")
            continue
        count += len(extra)
        size += added
        used.update(pngs)
        yield from extra


def show_chunk(c, note, pdf, label, positions, *, chart=None, folder=None, displayed=None):
    n, page = c["ordinal"], c["pdf_page"]
    print(f"{label} · PDF p. {page} · #{n} · {c['type']} · {c['role']}")
    if positions:
        sem, lex = positions
        print(f"semantic {sem or '—'} · keyword {lex or '—'}")
    if c["method"] == "openai_vision":
        print("Hosted transcription, unverified")
    elif c["role"] == "review_only":
        print("Native extraction, unverified")
    if c["grid"]:
        print("Check grid alignment, unread values and signs against the PDF.")
    if c["quality_flags"]:
        print("Flags ·", ", ".join(c["quality_flags"]))
    if context(c):
        print("Article context (may be tentative) ·", " / ".join(context(c)))
    if chart:
        path = chart_images.validate(folder, c, chart)
        print("Chart metadata (inferred)")
        print(chart_images.description(chart))
        if path and chart["png"] not in displayed:
            displayed.add(chart["png"])
            print(f"Masked preview · {chart['width']} × {chart['height']} · small print may be hidden")
            if chart["rule"] == "price-inset-1":
                print("White cutout excludes surrounding text.")
            print(path.as_uri())
        elif path:
            print("Same chart as above.")
        else:
            print("No preview ·", chart["gap"])
    if not chart or not chart["labels_only"]:
        print(c["text"])
    if note:
        print(f"Local matches across chunk · {note['sentences']} sentences · {note['cells']} cells"
              + (" · label wording matched" if note["label"] else ""))
    print(f"{pdf}#page={page}")


def checked_index(folder):
    folder = folder.resolve()
    require(folder.parent == HOME.resolve() and not folder.name.startswith("."), "Select a published local index")
    require(not (folder / DB).is_symlink() and not (folder / "manifest.json").is_symlink(),
            "Select a local index without links")
    raw = (folder / "manifest.json").read_bytes()
    m = json.loads(raw)
    refs = m["inputs"]
    require(re.fullmatch(r"[a-z0-9_]+", refs["chunks"]), "Invalid chunks directory")
    require(m["schema"] == SCHEMA and file_digest(folder / DB) == m["database"], "Changed magazine database")
    source = parse.HOME / "chunks" / refs["chunks"]
    require(source.resolve() == source, "Invalid chunk location")
    identity, doc, _, _ = verification.inputs(source)
    require(identity == refs["chunk_manifest"] and doc["source_sha256"] == refs["source"]
            and doc["parse_id"] == refs["parse_id"], "Stale magazine index")
    job = json.loads((source / "manifest.json").read_bytes())["receipt"]["job"]
    require(job == refs["job"], "Changed source job")
    return m, doc, digest(raw)


def search(folder, queries, limit=DEFAULT_LIMIT, chunks_only=False):
    m, _, _ = checked_index(folder)
    pdf = (verification.source_folder(m["inputs"]["job"]) / "original.pdf").as_uri()
    recipe, encoder = model()
    require(recipe == m["recipe"], "Rebuild with the current BGE model")
    vectors, _ = encoder.embed(queries, "query")
    with closing(sqlite3.connect((folder/DB).as_uri()+"?mode=ro", uri=True)) as db:
        records, notes_by_number = {}, {}
        for n, record, checks in db.execute("SELECT ordinal,record,checks FROM chunks"):
            records[n] = json.loads(record)
            notes_by_number[n] = json.loads(checks)
        previews = {}
        if "charts" in m:
            previews = {n: json.loads(data) for n, data in db.execute("SELECT ordinal,info FROM charts")}
            require(set(previews) == {n for n, c in records.items() if c["type"] == "chart" and c["grid"]},
                    "Incomplete chart metadata. Rebuild with --charts.")
        for query, vector in zip(queries, vectors, strict=True):
            displayed = set()

            def display(n, label, ranks_by_number):
                show_chunk(records[n], notes_by_number[n], pdf, label, ranks_by_number.get(n),
                           chart=previews.get(n), folder=folder, displayed=displayed)

            print(f"\n{query}  ·  Discovery only")
            ranked = ranks(db, query, vector)
            comparisons = []

            def rank_subjects(parts):
                embeddings, _ = encoder.embed(parts, "query")
                comparisons.extend(ranks(db, part, vec)
                                   for part, vec in zip(parts, embeddings, strict=True))
                return comparisons

            decision = magazine_router.route(query, records, ranked, rank_subjects, chunks_only)
            print(f"Route · {decision.mode} · {decision.reason}")
            positions = {n: (sem, lex) for n, sem, lex in ranked}
            shown = set()
            for i, article_id in enumerate(decision.articles):
                numbers = magazine_router.members(records, article_id)
                article = records[numbers[0]]["article"]
                title = article["fields"]["title"]["value"] or "Untitled"
                inferred, figures = magazine_router.reading_context(records, doc["pages"], article_id)
                print(f"\nArticle {i+1} · {title} · {len(numbers)} direct · {len(inferred)} inferred"
                      f" · {len(figures)} possible supporting figure records · may be incomplete")
                ranks_for_article = positions
                if comparisons:
                    ranks_for_article = {n: (sem, lex) for n, sem, lex in comparisons[i]}
                for n in sorted(numbers + inferred):
                    label = "Possible continuation" if records[n]["inferred_article"] else "Article text"
                    display(n, label, ranks_for_article)
                    shown.add(n)
                if figures:
                    print("\nPossible supporting figures · ownership unconfirmed")
                inferred_pages = {records[n]["pdf_page"] for n in inferred}
                for n in figures:
                    label = "Figure on inferred continuation" if records[n]["pdf_page"] in inferred_pages else "Page figure"
                    display(n, label, ranks_for_article)
                    shown.add(n)
            if decision.articles:
                ranked = [hit for hit in ranked[:20]
                          if hit[0] not in shown and not magazine_router.owner(records[hit[0]])]
                if ranked:
                    print("\nSeparate matches · article ownership unconfirmed")
            selected = set()
            for index, group in enumerate(display_groups(records, ranked, limit), 1):
                print(f"\nResult {index}")
                for label, n, shared in group:
                    if shared:
                        print(f"{label} · see #{n} above")
                    else:
                        if decision.articles:
                            label = "Possible continuation" if records[n]["inferred_article"] else "Unassigned"
                        display(n, label, positions)
                        selected.add(n)
            for n in sorted(selected):
                callout = heading_callout(records, n)
                if callout and callout not in shown | selected:
                    display(callout, f"Under heading #{n} · association unconfirmed", {})
                    selected.add(callout)
            if not decision.articles:
                for n in sorted(selected):
                    following = continuation(records, records[n])
                    if following is not None and following not in selected:
                        label = "Possible continuation on inferred links" if records[n]["inferred_article"] else "Possible continuation"
                        display(following, f"{label} of #{n}", {})
                        selected.add(following)
                extra = prose_matches(records, query, selected)
                for n in extra:
                    display(n, "Independent paragraph match", {})
                hits = [n for n, _, _ in ranked if n in selected] + extra
                for parent, n in following_context(records, query, hits):
                    display(n, f"Following context for #{parent}", {})
                for n in missing_context(records, query, selected | set(extra)):
                    display(n, "Independent nearby passage · ownership unconfirmed", {})
                for n in grid_context(records, previews, query, selected):
                    display(n, "Related grid · ownership unconfirmed", {})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("--charts", action="store_true", help="Extract masked chart previews and metadata")
    builder.add_argument("--infographics", action="store_true", help="Recover aligned acquisition tables locally")
    for name in ("chunks", "comparison", "recovery"):
        builder.add_argument(name, type=Path)
    lookup = commands.add_parser("search")
    lookup.add_argument("index", type=Path)
    lookup.add_argument("queries", nargs="+")
    lookup.add_argument("--chunks-only", action="store_true", help="Skip article expansion")
    lookup.add_argument("--limit", type=int, choices=range(1, 21), default=DEFAULT_LIMIT)
    args = cli.parse_args()
    try:
        if args.command == "build":
            path, result = build(args.chunks, args.comparison, args.recovery, infographics=args.infographics, charts=args.charts)
            print(path, result)
        else:
            search(args.index, args.queries, args.limit, args.chunks_only)
    except (ValueError, OSError, KeyError, TypeError, IndexError, sqlite3.Error) as exc:
        cli.error(f"Check the local magazine inputs, BGE model and query. {exc}")
