"""Reusable, edition-profiled local comparison with source-level eligibility."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from .indexing import BM25_WEIGHTS, LocalBGE, MAX_TOKENS, SEED_INPUTS, file_sha, load_confirmed_evidence
from .ingest import (
    IngestionError, SEEDS, SEED_HASHES, UIN, Scope, box_text, compact, identity,
    fingerprint_numbers, inspect_numeric, layout_pages, layout_words, money_values, section,
    table_on, tools,
)
from .retrieval import QUERY_INSTRUCTION, keyword_expression, reciprocal_rank_fusion

DEFAULT_PROFILE = Path(__file__).parent / "profiles/four-policy-comparison.json"
RENDERED_FIXTURES = DEFAULT_PROFILE.with_name("comparison-rendered-fixtures.json")
WORKFLOW_VERSION = "edition-profile-comparison-2"
TIER_NAME = r"(?:Silver|Gold|Platinum|Classic|Select|Elite|Black)"
PRINTED_TIER = (
    rf"\b(?P<variants>{TIER_NAME}(?:\s+plan)?"
    rf"(?:\s*(?:,|&|\band\b)\s*{TIER_NAME}(?:\s+plan)?)*)\s+(?:plans?|variants?)\b"
)


class ComparisonError(IngestionError):
    """The edition or comparison selection could not be verified."""


def variant_labels(text: str, pattern: str) -> tuple[str, ...]:
    matches = re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE)
    labels = []
    for match in matches:
        names = match.groupdict().get("variants")
        if names:
            labels.extend(re.sub(r"\s+plan$", "", word.strip(), flags=re.I).title() for word in re.split(r",|\s+and\s+|\s*&\s*", names, flags=re.I) if word.strip())
    return tuple(dict.fromkeys(labels))


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def numeric_tokens(text: str) -> list[str]:
    return [f"{sign}{number.normalize():f}{unit}" for sign, number, unit in fingerprint_numbers(text)]


class VerifiedSources:
    """Both extraction views are tied to the four confirmed edition hashes."""

    def __init__(self, run: Path, fixtures: dict | None = None):
        try:
            import pymupdf
        except ModuleNotFoundError as e:
            raise ComparisonError("Install the pinned packages from requirements-ingestion.txt.") from e
        self.pdf = pymupdf
        self.run = run
        self.versions = tools(pymupdf)
        self.manifest_id, self.approved = load_confirmed_evidence(run)
        raw_confirmation = (run / "confirmation.json").read_bytes()
        if hashlib.sha256(raw_confirmation).hexdigest() != SEED_INPUTS["confirmation.json"]:
            raise ComparisonError("Owner confirmation changed while reading it.")
        self.confirmation = json.loads(raw_confirmation)
        self.fixtures = fixtures or {}
        self.root = (run / "sources").resolve()
        self.sources: dict[str, dict] = {}
        for spec in SEEDS:
            record = self.confirmation["documents"][spec.key]
            digest = SEED_HASHES[spec.key]
            if not record["confirmed"] or record["sha256"] != digest:
                raise ComparisonError(f"Edition confirmation is missing for {spec.key}.")
            blob = self.root / f"{digest}.pdf"
            if blob.resolve().parent != self.root:
                raise ComparisonError("Source path escaped the verified PDF store.")
            raw = blob.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ComparisonError(f"Approved PDF bytes changed for {spec.key}.")
            with pymupdf.open(stream=raw, filetype="pdf") as doc:
                native = [p.get_text(sort=True) for p in doc]
            layout = layout_pages(blob)
            if len(native) != len(layout) or file_sha(blob) != digest:
                raise ComparisonError(f"PDF changed or page counts disagree for {spec.key}.")
            self.sources[spec.key] = dict(
                raw=raw, digest=digest, uin=record["uin"], pdf=blob,
                role=spec.role, native=native, layout=layout,
            )

    def _require_current_safety(self):
        # Production profile/rendered fixtures cannot override current visibility.
        from .safety_gate import require_seed_safety, SafetyError
        try:
            require_seed_safety(self.run, SEED_HASHES, SEED_INPUTS)
        except SafetyError as exc:
            raise ComparisonError(str(exc)) from exc

    def text(self, source: str, page: int) -> tuple[str, str]:
        self._require_current_safety()
        doc = self.sources.get(source)
        if not doc or not 1 <= page <= len(doc["native"]):
            raise ComparisonError(f"Invalid source or page: {source}, page {page}.")
        texts = (doc["native"][page-1], doc["layout"][page-1])
        if any(not t.strip() or set(UIN.findall(t)) != {doc["uin"]} for t in texts):
            raise ComparisonError(f"Page identity or extraction cannot be verified: {source} p. {page}.")
        return texts

    def locate(self, source: str, spec: dict) -> tuple[str, str]:
        if "bbox" in spec:
            self.text(source, spec["page"])
            doc = self.sources[source]
            box = spec["bbox"]
            with self.pdf.open(stream=doc["raw"], filetype="pdf") as pdf:
                native = pdf[spec["page"] - 1].get_text(sort=True, clip=self.pdf.Rect(box))
            layout = box_text(self.words(source, spec["page"]), box)
            return native, layout
        return tuple(section(t, spec["start"], spec.get("end")) for t in self.text(source, spec["page"]))

    def words(self, source: str, page: int):
        self._require_current_safety()
        doc = self.sources[source]
        words = layout_words(doc["pdf"], page)
        if file_sha(doc["pdf"]) != doc["digest"]:
            raise ComparisonError("PDF bytes changed while reading coordinate evidence.")
        return words

    def variants(self, spec: dict, *, start: str | None = None, end: str | None = None) -> tuple[str, ...]:
        native, layout = self.text(spec["source"], spec["page"])
        views = (section(native, start, end), section(layout, start, end)) if start else (native, layout)
        a, b = (variant_labels(text, spec["pattern"]) for text in views)
        if not a or set(a) != set(b):
            raise ComparisonError("Variant labels did not align across the PDF extraction views.")
        return a

    def confirmed_scope(self, rule: dict, primary: list[str], known: tuple[str, ...]) -> tuple[dict, dict]:
        source = rule["source"]
        path = rule.get("confirmed_section")
        for approval in self.confirmation.get("section_defaults", ()):
            if (not path or approval["document"] != source
                    or approval["sha256"] != self.sources[source]["digest"]
                    or approval["section_path"] != path):
                continue
            anchor = approval["source_span_id"]
            for spec, excerpt in zip(rule["segments"], primary, strict=True):
                if not any(
                    record["scope_confirmation_span_id"] == anchor
                    and record["page"] == spec["page"]
                    and compact(record["text"]) == compact(excerpt)
                    for record in self.approved
                    if record.get("scope_confirmation_span_id") == anchor
                    and record["document"] == source and record.get("section_path") == path
                ):
                    raise ComparisonError("Excerpt falls outside the confirmed source spans.")
                labels = variant_labels(excerpt, PRINTED_TIER)
                if labels:
                    raise ComparisonError("A shared excerpt contains an explicit variant label.")
            scope = approval["scope"]
            if set(scope["variants"]).issubset(known):
                return scope | {"provenance": "owner-confirmed source section"}, {
                    "source": source, "section_path": path, "source_span_id": anchor,
                }
        raise ComparisonError("No matching owner-confirmed section scope.")

    def explicit_scope(self, rule: dict, excerpts: list[str], known: tuple[str, ...]) -> tuple[str, ...]:
        tier = rule["tier"]
        source = rule["source"]
        start, end = tier["start"], tier["end"]
        if tier["source"] != source:
            raise ComparisonError("Explicit tier anchor comes from a different PDF.")
        variants = self.variants(tier, start=start, end=end["start"] if tier.get("label_within") else None)
        if not set(variants).issubset(known):
            raise ComparisonError("A clause names an unrecognized variant.")
        for view in range(2):
            first = self.text(source, tier["page"])[view]
            last = self.text(source, end["page"])[view]
            if not section(first, start) or not section(last, end["start"]):
                raise ComparisonError("Printed tier region boundary did not resolve uniquely.")
            for spec in rule["segments"]:
                page = spec["page"]
                if not tier["page"] <= page <= end["page"]:
                    raise ComparisonError("Excerpt is outside the printed tier region.")
                text = self.text(source, page)[view]
                lines = text.splitlines()
                lower = lines.index(next(line for line in lines if compact(start) in compact(line))) if page == tier["page"] else 0
                upper = lines.index(next(line for line in lines if compact(end["start"]) in compact(line))) if page == end["page"] else len(lines)
                segment = section(text, spec["start"], spec.get("end"))
                # For coordinate spans the start marker locates the list inside the tier.
                if not segment or compact(segment) not in compact(" ".join(lines[lower:upper])):
                    raise ComparisonError("Excerpt is outside the printed tier region.")
        for excerpt in excerpts:
            labels = variant_labels(excerpt, PRINTED_TIER)
            if not set(labels).issubset(variants):
                raise ComparisonError("Excerpt contains a conflicting variant label.")
        return variants

    def numeric_fixture(self, source: str, key: str, index: int, spec: dict, excerpt: str) -> bool:
        tokens = numeric_tokens(excerpt)
        fixtures = self.fixtures.get(source, {})
        expected = fixtures.get("spans", {}).get(key, [])
        return (
            fixtures.get("sha256") == self.sources[source]["digest"]
            and str(spec["page"]) in fixtures.get("rendered_pages", {})
            and index < len(expected)
            and expected[index]["region"] == spec
            and expected[index]["tokens"] == tokens
            and ("bbox" not in spec or compact(expected[index].get("text", "")) == compact(excerpt))
        )

    def quote(self, source: str, page: int, excerpt: str, *, cells=None, bbox=None) -> dict:
        self._require_current_safety()
        doc = self.sources[source]
        return {
            "document": source, "source_type": doc["role"], "uin": doc["uin"], "sha256": doc["digest"],
            "pdf_page": page, "pdf_url": f'{doc["pdf"].as_uri()}#page={page}',
            "quote": normalized(excerpt), **({"verified_cells": cells} if cells else {}),
            **({"bbox": bbox} if bbox else {}),
        }


def evidence_rule(src: VerifiedSources, rule: dict, known: tuple[str, ...]) -> dict:
    source, segments = rule["source"], rule["segments"]
    value = {"field": rule["field"], "id": rule["id"]}
    locations = [{"document": source, "pdf_page": spec["page"]} for spec in segments]
    primary, alternative = zip(*(src.locate(source, spec) for spec in segments), strict=True)
    inspection = value | {"locations": locations, "native_preview": primary, "layout_preview": alternative}
    if rule.get("review"):
        return inspection | {"status": "inspection_only", "reason": rule["review"]}
    if any(not inspect_numeric(a, b) or compact(a) != compact(b) for a, b in zip(primary, alternative, strict=True)):
        return inspection | {"status": "quarantined", "reason": "The two clause or numeric views did not align."}
    try:
        if rule.get("option_note"):
            scope, proof = None, None
        elif "tier" in rule:
            variants = src.explicit_scope(rule, primary, known)
            lo = hi = None
            if "band" in rule:
                numbers = money_values(primary[0])
                count = 2 if rule["band"] == "range" else 1
                if len(numbers) != count or (count == 2 and numbers[0] > numbers[1]):
                    raise ComparisonError("Could not verify the sum-insured bounds.")
                lo, hi = numbers[0], numbers[1] if count == 2 else None
            scope = {"variants": variants, "minimum": lo, "maximum": hi,
                     "required_options": tuple(rule.get("options", ())),
                     "provenance": "bounded printed variant section"}
            proof = rule["tier"]
        else:
            scope, proof = src.confirmed_scope(rule, primary, known)
    except (ComparisonError, ValueError) as e:
        return inspection | {"status": "inspection_only", "reason": str(e)}

    if any(not src.numeric_fixture(source, rule["id"], i, spec, text)
           for i, (spec, text) in enumerate(zip(segments, primary, strict=True))):
        return inspection | {"status": "quarantined", "reason": "Rendered-page fixture missing or disagrees."}
    citations = [src.quote(source, spec["page"], text, bbox=spec.get("bbox"))
                 for spec, text in zip(segments, primary, strict=True)]
    if rule.get("option_note"):
        return value | {"status": "option_reference", "reason": rule["option_note"], "citations": citations}

    result = value | {
        "status": "verified_candidate", "scope": scope, "scope_anchor": proof, "citations": citations,
    }
    if "metric" in rule:
        pattern, unit = rule["metric"]
        found = re.search(pattern, normalized(" ".join(primary)), re.I)
        if not found:
            return value | {"status": "quarantined", "reason": "Expected numeric metric could not be resolved.",
                            "locations": [{"document": rule["source"], "pdf_page": p["page"]} for p in rule["segments"]]}
        result["metric"] = {"value": int(found["value"]), "unit": unit}
    return result


def evidence_table(src: VerifiedSources, table: dict, known: tuple[str, ...]) -> list[dict]:
    src._require_current_safety()
    source, number = table["source"], table["page"]
    src.text(source, number)
    doc = src.sources[source]
    base = {"id": table["id"], "field": table["field"]}
    try:
        words = src.words(source, number)
        fixtures = src.fixtures.get(source, {})
        expected = fixtures.get("tables", {}).get(table["id"], {})
        reviewed_rows = expected.get("rows", [])
        if (fixtures.get("sha256") != doc["digest"] or expected.get("page") != number
                or str(number) not in fixtures.get("rendered_pages", {})
                or len(reviewed_rows) != table["expected_rows"]):
            raise ComparisonError("Rendered-page table fixture is missing or does not match.")
        with src.pdf.open(stream=doc["raw"], filetype="pdf") as pdf:
            page = pdf[number-1]
            grid, native = table_on(page, tuple(table["headers"]))
            if len(native)-1 != table["expected_rows"]:
                raise ComparisonError("Edition table row count disagrees with the verified layout.")
            if [compact(box_text(words, box)) for box in grid.rows[0].cells] != table["headers"]:
                raise ComparisonError("Table header did not match in the second extraction view.")
            result = []
            for i, (row, cells) in enumerate(zip(grid.rows[1:], native[1:], strict=True), 1):
                alt = [box_text(words, c) for c in row.cells]
                values = [page.get_text(sort=True, clip=src.pdf.Rect(c)).strip() if c else "" for c in row.cells]
                variant = normalized(values[table["variant_column"]]).title()
                tag = base | {"id": f'{base["id"]}-{i}'}
                if (variant not in known or not all(values)
                        or [normalized(v) for v in values] != reviewed_rows[i - 1]
                        or [compact(c or "") for c in cells] != [compact(x) for x in alt]
                        or [compact(x) for x in values] != [compact(x) for x in alt]
                        or any(not inspect_numeric(a, b) for a,b in zip(values, alt, strict=True))):
                    result.append(tag | {"status": "quarantined", "reason": "Unaligned or disputed table row.",
                                         "locations": [{"document": source, "pdf_page": number}]})
                    continue
                result.append(tag | {
                    "status": "verified_candidate",
                    "scope": {"variants": (variant,), "minimum": None, "maximum": None,
                              "required_options": (), "provenance": "verified table variant cell"},
                    "scope_anchor": {"source": source, "page": number, "table_row": i},
                    "citations": [src.quote(source, number, " | ".join(values),
                                           cells=[{"text": normalized(v), "bbox": list(box)}
                                                  for v, box in zip(values, row.cells, strict=True)])],
                })
            return result
    except IngestionError as e:
        return [base | {"status": "quarantined", "reason": str(e),
                        "locations": [{"document": source, "pdf_page": number}]}]


def build_catalogue(run: Path, profile_path: Path = DEFAULT_PROFILE) -> dict:
    fixture_bytes = RENDERED_FIXTURES.read_bytes()
    src = VerifiedSources(run, json.loads(fixture_bytes))
    profile_bytes = profile_path.read_bytes()
    profile = json.loads(profile_bytes)
    if profile.get("schema") != 2:
        raise ComparisonError("Unknown edition profile schema.")
    fields = profile["fields"]
    field_ids = {f["id"] for f in fields}
    if len(field_ids) != len(fields):
        raise ComparisonError("Duplicate comparison field.")
    if any(not field.get("required_parts") for field in fields):
        raise ComparisonError("Every comparison field must declare its required evidence parts.")
    products = {}
    for key, info in profile["products"].items():
        wording = src.sources[info["wording"]]
        cis = src.sources[info["cis"]]
        approved_cis = src.confirmation["documents"][info["cis"]]
        if (wording["role"] != "policy_wording" or cis["role"] != "customer_information_sheet"
                or wording["uin"] != cis["uin"] or approved_cis["wording_sha256"] != wording["digest"]):
            raise ComparisonError(f"Invalid source grouping for {key}.")
        known = tuple(dict.fromkeys(v for label in info["variant_labels"] for v in src.variants(label)))
        if not known:
            raise ComparisonError(f"No verified variant list for {key}.")
        records = []
        for rule in [*info["rules"], *info.get("tables", ())]:
            if rule["source"] not in (info["wording"], info["cis"]) or rule["field"] not in field_ids:
                raise ComparisonError(f"Field or source mapping escapes its edition: {rule['id']}.")
            if "headers" in rule:
                records.extend(evidence_table(src, rule, known))
            else:
                records.append(evidence_rule(src, rule, known))
        validate_bands(info["rules"], records)
        for r in records:
            r["evidence_id"] = identity([key, r])
        products[key] = {"uin": wording["uin"], "title": info["title"], "variants": known, "records": records}
    return {"workflow_version": WORKFLOW_VERSION, "catalogue_id": identity([fields, products]),
            "source_manifest_id": src.manifest_id, "extractors": src.versions,
            "profile_sha256": hashlib.sha256(profile_bytes).hexdigest(),
            "rendered_fixtures_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
            "fields": fields, "products": products}


def validate_bands(rules: list[dict], records: list[dict]) -> None:
    band_ids = {rule["id"] for rule in rules if "band" in rule}
    groups = defaultdict(list)
    for record in records:
        if record["id"] in band_ids and record["status"] == "verified_candidate":
            for variant in record["scope"]["variants"]:
                groups[record["field"], variant].append(record)
    rejected = set()
    for bands in groups.values():
        for earlier, later in zip(bands, bands[1:]):
            upper = earlier["scope"]["maximum"]
            if upper is None or upper >= later["scope"]["minimum"]:
                rejected.update((earlier["id"], later["id"]))
    for record in records:
        if record["id"] in rejected:
            record["locations"] = [
                {"document": cite["document"], "pdf_page": cite["pdf_page"]} for cite in record["citations"]
            ]
            record.pop("citations")
            record.pop("scope")
            record.update(status="quarantined", reason="Sum-insured bands overlap or are out of order.")


def parse_selection(value: str) -> tuple[str,str,int]:
    try:
        product,variant,amount = value.split(":")
        number = int(amount)
        if not product or not variant or number < 1:
            raise ValueError()
        return product,variant,number
    except ValueError as e:
        raise ComparisonError("Use --select product:variant:base-sum-insured-in-rupees.") from e


def select_fields(catalogue: dict, selection: str) -> dict:
    product_id, variant, amount = parse_selection(selection)
    product = catalogue["products"].get(product_id)
    if not product:
        raise ComparisonError(f"Unsupported edition profile: {product_id}.")
    actual = next((v for v in product["variants"] if v.casefold() == variant.casefold()), None)
    if actual is None:
        raise ComparisonError(f"Variant {variant} was not verified. Choose from {', '.join(product['variants'])}.")
    grouped, options = defaultdict(list), defaultdict(list)
    review, excluded = [], []
    for r in product["records"]:
        if r["status"] == "option_reference":
            options[r["field"]].append(r)
            continue
        if r["status"] != "verified_candidate":
            review.append(r)
            continue
        if not Scope(**r["scope"]).includes(actual, amount, ()):
            excluded.append({"id": r["evidence_id"], "field": r["field"], "rule": r["id"],
                             "reason": "variant, sum-insured band, or option does not apply"})
            continue
        grouped[r["field"]].append(r)
    rows = {}
    for f in catalogue["fields"]:
        evidence = grouped[f["id"]]
        supported_parts, missing_parts = field_coverage(f, evidence)
        coverage = "insufficient_evidence" if not evidence else "partial" if missing_parts else "supported"
        rows[f["id"]] = {
            "title": f["title"], "status": coverage, "evidence": evidence,
            "option_references": options[f["id"]],
            "supported_parts": supported_parts, "missing_parts": missing_parts,
            "gap": None if coverage == "supported" else f["gap"],
        }
    return {"configuration": {"product_id": product_id, "product": product["title"], "uin": product["uin"],
                             "variant": actual, "base_sum_insured_rupees": amount, "options": [],
                             "basis": "user-selected comparison, not an issued schedule"},
            "fields": rows, "review_queue": review, "excluded": excluded}


def field_coverage(field: dict, evidence: list[dict]) -> tuple[dict, list[str]]:
    parts = {}
    missing = []
    for name, criterion in field["required_parts"].items():
        if isinstance(criterion, list):
            candidates = {
                cells[1]["text"]: record["evidence_id"]
                for record in evidence for cite in record["citations"]
                if len(cells := cite.get("verified_cells", ())) == 3
            }
            matches = [candidates[category] for category in criterion] if all(
                category in candidates for category in criterion
            ) else []
        else:
            matches = [
                record["evidence_id"] for record in evidence
                if re.search(criterion, " ".join(cite["quote"] for cite in record["citations"]), re.I)
            ]
        if matches:
            parts[name] = matches
        else:
            missing.append(name)
    return parts, missing


def embedding_chunks(r: dict, title: str, model: LocalBGE):
    # Span excerpts remain intact for citations. Only the ranking input is
    # split, at source word boundaries when the model cannot take it all.
    prefix = f"{title} | {r['field'].replace('_',' ')} | {r['id']} | "
    excerpts = [c["quote"] for c in r["citations"]]
    whole = prefix + "\n".join(excerpts)
    if len(model.tokenizer.encode(whole).ids) <= MAX_TOKENS:
        yield whole
        return
    pending = []
    for c in r["citations"]:
        for word in c["quote"].split():
            probe = prefix + " ".join([*pending, word])
            if pending and len(model.tokenizer.encode(probe).ids) > MAX_TOKENS:
                yield prefix + " ".join(pending)
                pending = []
            pending.append(word)
    if pending:
        yield prefix + " ".join(pending)


def rank_fields(selected: dict, model: LocalBGE) -> None:
    """Rank only eligible passages with isolated in-memory FAISS and BM25."""

    import faiss
    import numpy as np

    rows = selected["fields"]
    parents = []
    texts = []
    for row in rows.values():
        for r in row["evidence"]:
            for chunk in embedding_chunks(r, row["title"], model):
                parents.append(r["evidence_id"])
                texts.append(chunk)
    if not texts:
        return
    vectors, _ = model.embed(texts)
    query_keys = [k for k,row in rows.items() if row["evidence"]]
    questions, _ = model.embed([QUERY_INSTRUCTION + rows[k]["title"] for k in query_keys])
    eligible = {r["evidence_id"]: r for row in rows.values() for r in row["evidence"]}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE evidence USING fts5(topic, section, clause, body, tokenize='unicode61')")
        for i,(text,parent) in enumerate(zip(texts,parents,strict=True),1):
            r=eligible[parent]
            db.execute("INSERT INTO evidence(rowid,topic,section,clause,body) VALUES(?,?,?,?,?)",
                       (i, rows[r["field"]]["title"], r["field"], r["id"], text))
        weights=", ".join(map(str,BM25_WEIGHTS))
        for field, question in zip(query_keys, questions, strict=True):
            row=rows[field]
            subset=[i for i,parent in enumerate(parents) if eligible[parent]["field"]==field]
            index=faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors[subset])
            scores, positions=index.search(np.ascontiguousarray(question[None,:]),len(subset))
            ordered = sorted(zip(scores[0], positions[0], strict=True),
                             key=lambda x:(-float(x[0]), parents[subset[int(x[1])]]))
            semantic=list(dict.fromkeys(parents[subset[int(j)]] for _,j in ordered))
            expr=keyword_expression(row["title"])
            hits=db.execute(f"""SELECT rowid FROM evidence WHERE evidence MATCH ? AND section=?
                            ORDER BY bm25(evidence,{weights}),rowid""",(expr,field))
            lexical=list(dict.fromkeys(parents[i-1] for i, in hits))
            ranked=[key for key,_ in reciprocal_rank_fusion(semantic,lexical)]
            if set(ranked) != {r["evidence_id"] for r in row["evidence"]}:
                raise ComparisonError("Hybrid ranker output differs from the scoped field evidence.")
            row["evidence"]=[eligible[key] for key in ranked]
            row["ranking"]={"faiss":semantic,"bm25":lexical,"fused":ranked}


def compare(run: Path, profile: Path, model_dir: Path, selections: list[str]) -> dict:
    cat = build_catalogue(run, profile)
    try:
        model = LocalBGE(model_dir)
    except ModuleNotFoundError as e:
        raise ComparisonError("Install the pinned packages from requirements-indexing.txt.") from e
    results=[]
    for s in selections:
        selection=select_fields(cat,s)
        rank_fields(selection,model)
        results.append(selection)
    return {k:cat[k] for k in ("workflow_version","catalogue_id","source_manifest_id","extractors",
                               "profile_sha256","rendered_fixtures_sha256")} | {
        "status": "local_comparison_draft_only", "evidence_selection": "edition_profile",
        "field_count": len(cat["fields"]), "comparisons": results,
    }
