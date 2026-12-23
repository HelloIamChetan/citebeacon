"""Extract, check and scope evidence for the hash-pinned seed editions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import subprocess
from xml.etree import ElementTree

RULES_VERSION = "seed-layout-2"
EXPECTED_TOOLS = {"pymupdf": "2.1", "mupdf": "1.28.6", "poppler": "26.07.0"}
SECTION_CLASSES = (
    "definitions", "general_conditions", "benefits_and_limits", "waiting_periods",
    "exclusions", "annexures", "options",
)


class IngestionError(Exception):
    """An input needs correction or inspection before ingestion can continue."""


@dataclass(frozen=True)
class Scope:
    variants: tuple[str, ...]
    minimum: int | None = None
    maximum: int | None = None
    required_options: tuple[str, ...] = ()
    provenance: str = "explicit"

    def includes(self, variant: str, amount: int, options: tuple[str, ...]) -> bool:
        return (
            variant in self.variants
            and (self.minimum is None or amount >= self.minimum)
            and (self.maximum is None or amount <= self.maximum)
            and set(self.required_options).issubset(options)
        )


@dataclass(frozen=True)
class Source:
    key: str
    plan: str
    role: str
    filename: str


@dataclass(frozen=True)
class Plan:
    uin: str
    variant: str
    variants: tuple[str, ...]
    amount: int = 1_000_000
    options: tuple[str, ...] = ()


PLANS = {
    "haven-gold": Plan("DEMO-HAVEN-002", "Gold", ("Silver", "Gold", "Platinum")),
    "summit-elite": Plan("DEMO-SUMMIT-003", "Elite", ("Classic", "Select", "Elite", "Black")),
}
SEEDS = (
    Source("copperlark-wording", "haven-gold", "policy_wording",
           "unavailable-in-public-snapshot.pdf"),
    Source("copperlark-cis", "haven-gold", "customer_information_sheet",
           "unavailable-in-public-snapshot.pdf"),
    Source("lilacgrove-wording", "summit-elite", "policy_wording",
           "unavailable-in-public-snapshot.pdf"),
    Source("lilacgrove-cis", "summit-elite", "customer_information_sheet",
           "unavailable-in-public-snapshot.pdf"),
)
SEED_HASHES = {
    "copperlark-wording": "unavailable-in-public-snapshot",
    "copperlark-cis": "unavailable-in-public-snapshot",
    "lilacgrove-wording": "unavailable-in-public-snapshot",
    "lilacgrove-cis": "unavailable-in-public-snapshot",
}
UIN = re.compile(r"\b[A-Z]{3}HL[A-Z]{2}\d{5}V\d{6}\b")
NUMBER = re.compile(r"(?<!\w)\d+(?:,\d+)*(?:\.\d+)?")
MONEY = re.compile(r"(\d+(?:\.\d+)?)(?:lac(?:s)?|lakh(?:s)?|crore(?:s)?)", re.I)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def identity(value: object) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def read_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def scope_from_dict(value: dict, plan: Plan) -> Scope:
    variants = value["variants"]
    bounds = (value.get("minimum"), value.get("maximum"))
    options = value.get("required_options", [])
    if (
        not isinstance(variants, list) or not variants
        or any(v not in plan.variants for v in variants)
        or len(set(variants)) != len(variants)
        or any(b is not None and (type(b) is not int or b < 0) for b in bounds)
        or (None not in bounds and bounds[0] > bounds[1])
        or not isinstance(options, list)
        or any(x != "room-rent-capping-discount" for x in options)
    ):
        raise IngestionError("Invalid section scope. Use the named plan variants, rupee bounds and known option IDs.")
    return Scope(tuple(variants), *bounds, tuple(options), provenance="owner_confirmed_default")


def tools(pdf) -> dict:
    if not shutil.which("pdftotext"):
        raise IngestionError("Install the pinned Poppler command-line tools and put pdftotext on PATH.")
    result = subprocess.run(["pdftotext", "-v"], capture_output=True, text=True, check=True)
    match = re.search(r"pdftotext version (\S+)", result.stderr + result.stdout)
    actual = {"pymupdf": version("PyMuPDF"), "mupdf": pdf.VersionFitz,
              "poppler": match.group(1) if match else "unknown"}
    if actual != EXPECTED_TOOLS:
        raise IngestionError(f"Untested parser versions: {actual}. Use the pinned tools {EXPECTED_TOOLS}.")
    return actual


def scan(corpus: Path) -> dict:
    manifest = read_json(corpus / "manifest.json")
    specs = {item["relative_path"]: item for item in manifest
             if item.get("relative_path") and item.get("status") == "downloaded" and not item.get("duplicate_of")}
    documents = []
    for seed in SEEDS:
        row = specs.get(seed.filename)
        if row is None or row.get("document_type") != seed.role:
            raise IngestionError(f"Seed is absent or has the wrong role in the catalogue: {seed.filename}")
        recorded = SEED_HASHES[seed.key]
        if row["sha256"] != recorded:
            raise IngestionError(f"Catalogue no longer matches the pinned seed edition: {seed.key}.")
        path = corpus / seed.filename
        digest = None
        if not path.resolve().is_relative_to(corpus.resolve()):
            state = "outside_corpus"
        else:
            try:
                digest = sha(path.read_bytes())
                state = "matches_catalogue" if recorded == digest else "changed"
            except FileNotFoundError:
                state = "missing"
            except OSError:
                state = "unreadable"
        documents.append({
            **asdict(seed), "expected_sha256": recorded, "observed_sha256": digest,
            "catalogue_url": row["source_url"], "collected_at": row["retrieved_at_utc"],
            "uin": PLANS[seed.plan].uin, "status": state, "current_sale": "unverified",
        })
    return {"manifest_id": identity(documents), "documents": documents}


def confirmation_template(manifest: dict) -> dict:
    return {
        "manifest_id": manifest["manifest_id"],
        "confirmed_by": "",
        "documents": {row["key"]: {
            "sha256": row["observed_sha256"], "uin": row["uin"], "plan": row["plan"],
            "confirmed": False, "wording_sha256": None,
        } for row in manifest["documents"]},
        "section_defaults": [],
    }


def validate_confirmation(manifest: dict, record: dict | None) -> tuple[set[str], dict]:
    if record is None:
        return set(), {}
    if record.get("manifest_id") != manifest["manifest_id"]:
        raise IngestionError("Stale source confirmation. Scan again and review the new source manifest.")
    if not isinstance(record.get("confirmed_by"), str) or not record["confirmed_by"].strip():
        raise IngestionError("Source confirmation requires a name or local owner identifier.")
    if not isinstance(record.get("documents"), dict) or not isinstance(record.get("section_defaults", []), list):
        raise IngestionError("Use the scan confirmation template for documents and section defaults.")
    confirmed = record["documents"]
    keys = {d["key"] for d in manifest["documents"]}
    if set(confirmed) != keys:
        raise IngestionError("Confirmation must list the exact manifest sources.")
    accepted = set()
    for doc in manifest["documents"]:
        r = confirmed[doc["key"]]
        if not isinstance(r, dict) or type(r.get("confirmed")) is not bool:
            raise IngestionError(f"Expected explicit confirmed true or false for {doc['key']}.")
        if not r["confirmed"]:
            continue
        actual = [r.get("sha256"), r.get("uin"), r.get("plan")]
        expected = [doc["observed_sha256"], doc["uin"], doc["plan"]]
        if actual != expected or doc["status"] != "matches_catalogue":
            raise IngestionError(f"Confirmation does not match the exact supported edition: {doc['key']}.")
        if doc["role"] == "customer_information_sheet":
            wording = next(d for d in manifest["documents"]
                           if d["plan"] == doc["plan"] and d["role"] == "policy_wording")
            if (r.get("wording_sha256") != wording["observed_sha256"]
                    or not isinstance(confirmed[wording["key"]], dict)
                    or confirmed[wording["key"]].get("confirmed") is not True):
                raise IngestionError(f"Confirm the exact linked policy wording for {doc['key']}.")
        accepted.add(doc["key"])
    defaults = {}
    for entry in record.get("section_defaults", []):
        if not isinstance(entry, dict):
            raise IngestionError("Each section default must be a record.")
        doc = next((d for d in manifest["documents"] if d["key"] == entry.get("document")), None)
        section = entry.get("section")
        if (doc is None or doc["key"] not in accepted or entry.get("sha256") != doc["observed_sha256"]
                or section not in SECTION_CLASSES or entry.get("source_span_id") is None
                or not isinstance(entry.get("source_span_id"), str)
                or not isinstance(entry.get("scope"), dict)):
            raise IngestionError("A section default must identify a confirmed edition, section and preview span.")
        path = entry.get("section_path")
        if path is not None and (not isinstance(path, str) or not path.startswith(section + "/")):
            raise IngestionError("Section path must be within the confirmed section class.")
        k = (doc["key"], section, path)
        if k in defaults:
            raise IngestionError(f"Duplicate section default: {k}.")
        try:
            scope = scope_from_dict(entry["scope"], PLANS[doc["plan"]])
            defaults[k] = (entry["source_span_id"], scope)
        except (KeyError, TypeError) as e:
            raise IngestionError(f"Invalid scope record for {doc['key']} / {section}.") from e
    return accepted, defaults


def poppler(path: Path, flag: str, page: int | None = None) -> bytes:
    try:
        selection = ["-f", str(page), "-l", str(page)] if page else []
        return subprocess.run(["pdftotext", *selection, flag, str(path), "-"], capture_output=True,
                              check=True, timeout=60).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise IngestionError(f"Poppler extraction failed for {path.name}.") from e


def layout_pages(path: Path) -> list[str]:
    text = poppler(path, "-layout").decode("utf-8").split("\f")
    if text[-1] == "":
        text.pop()
    return text


def layout_words(path: Path, number: int) -> list[tuple[float, float, str]]:
    root = ElementTree.fromstring(poppler(path, "-bbox-layout", number))
    page = root.find(".//{*}page")
    if page is None:
        raise IngestionError(f"No coordinate view for PDF p. {number}.")
    return [((float(w.attrib["xMin"]) + float(w.attrib["xMax"])) / 2,
             (float(w.attrib["yMin"]) + float(w.attrib["yMax"])) / 2, w.text or "")
            for w in page.findall(".//{*}word")]


def box_text(words: list[tuple[float, float, str]], box) -> str:
    if box is None:
        return ""
    x0, y0, x1, y1 = box
    return " ".join(t for x, y, t in sorted(words, key=lambda w: (round(w[1] / 3), w[0]))
                    if x0 <= x < x1 and y0 <= y < y1)


def fingerprint_numbers(text: str) -> tuple:
    """Retain comparison signs, decimals and the unit attached to each number."""
    tokens = []
    for m in NUMBER.finditer(text):
        unit = re.match(r"\s*(lakh[s]?|lac[s]?|crore[s]?|months?|years?|days?|%)\b|\s*(%)",
                        text[m.end():], re.I)
        suffix = (next((g for g in unit.groups() if g), "") if unit else "").casefold().rstrip("s")
        if suffix == "lac":
            suffix = "lakh"
        sign = re.search(r"(?:[<>]=?|[≤≥₹])\s*$", text[:m.start()])
        tokens.append((sign.group().strip() if sign else "", Decimal(m.group().replace(",", "")), suffix))
    return tuple(tokens)


def inspect_numeric(native: str, layout: str) -> bool:
    return bool(native.strip() and layout.strip()) and fingerprint_numbers(native) == fingerprint_numbers(layout)


def money_values(text: str) -> list[int]:
    result = []
    for m in MONEY.finditer(compact(text)):
        multiplier = 10_000_000 if "crore" in m.group(0) else 100_000
        value = Decimal(m.group(1)) * multiplier
        if value != value.to_integral_value():
            raise ValueError("Non-integral rupee bound")
        result.append(int(value))
    return result


def evidence(doc: dict, page: int, label: str, section: str, native: str,
             layout: str, scope: Scope | None, bbox=None, issues=(), *, scope_preview=False) -> dict:
    flags = list(issues)
    if not inspect_numeric(native, layout):
        flags.append("numeric_disagreement_or_unaligned_span")
    return {
        "id": identity([doc["observed_sha256"], page, label, list(bbox) if bbox else None, native]),
        "document": doc["key"], "sha256": doc["observed_sha256"], "uin": doc["uin"],
        "page": page, "bbox": list(bbox) if bbox else None,
        "label": label, "section_class": section, "text": native, "layout_text": layout,
        "scope": asdict(scope) if scope else None, "issues": flags, "scope_preview": scope_preview,
    }


def section(text: str, start: str, end: str | None = None) -> str:
    lines = text.splitlines()
    begins = [i for i, x in enumerate(lines) if compact(start) in compact(x)]
    if len(begins) != 1:
        return ""
    i = begins[0]
    if end is None:
        return lines[i].strip()
    j = next((j for j in range(i+1, len(lines)) if compact(end) in compact(lines[j])), None)
    return "\n".join(x.strip() for x in lines[i:j]).strip() if j is not None else ""


def locator(page, text: str):
    lines = [x.strip().lstrip("•- ") for x in text.splitlines() if x.strip()]
    if not lines:
        return None
    start = page.search_for(" ".join(lines[0].split()[:6]))
    end = page.search_for(" ".join(lines[-1].split()[-6:]))
    if len(start) != 1 or len(end) != 1 or end[0].y1 < start[0].y0:
        return None
    return start[0] | end[0]


def clause(doc: dict, page, native: str, layout: str, label: str, class_: str,
           start: str, end: str | None, scope: Scope | None, *, preview=False) -> dict:
    a, b = section(native, start, end), section(layout, start, end)
    issues = []
    if not a or not b or compact(a) != compact(b):
        issues.append("clause_views_disagree_or_anchor_missing")
    return evidence(doc, page.number+1, label, class_, a, b, scope, locator(page, a), issues,
                    scope_preview=preview)


def table_on(page, headers: tuple[str, ...]):
    tables = []
    for table in page.find_tables(strategy="lines").tables:
        rows = table.extract()
        if rows and tuple(compact(c or "") for c in rows[0]) == headers:
            tables.append((table, rows))
    if len(tables) != 1:
        raise IngestionError(f"Expected exactly one table with headers {headers} on PDF p. {page.number+1}.")
    return tables[0]


def expand_table_units(text: str) -> str:
    # Native table output omits word spaces. Do not repair punctuation.
    text = re.sub(r"(?<=\d)(?=lacs?|lakhs?|crores?)", " ", text, flags=re.I)
    return re.sub(r"(lacs?|lakhs?|crores?)to(?=\d)", r"\1 to ", text, flags=re.I)


def table_rows(doc: dict, page, words, kind: str, preceding_pages) -> list[dict]:
    is_recharge = kind == "recharge"
    headers = ("suminsured", "limit(₹)") if is_recharge else ("varaint", "categoryclaimedfor", "co-payment")
    label = "Recharge Benefit" if is_recharge else "Annexure V co-payments"
    class_ = "benefits_and_limits" if is_recharge else "annexures"
    try:
        table, native = table_on(page, headers)
    except IngestionError:
        return [evidence(doc, page.number+1, label, class_, "", "", None,
                         issues=("table_not_uniquely_aligned",))]
    if len(native)-1 != (6 if is_recharge else 12):
        return [evidence(doc, page.number+1, label, class_, "", "", None, table.bbox,
                         issues=("unexpected_seed_table_row_count",))]
    layout_headers = [box_text(words, cell) for cell in table.rows[0].cells]
    headers_ok = tuple(compact(x) for x in layout_headers) == headers
    platinum = False
    if is_recharge:
        a, b = preceding_pages
        anchor = "COVERS APPLICABLE FOR PLATINUM PLAN ONLY"
        platinum = bool(section(a, anchor) and section(b, anchor))
    result = []
    prior_bound = None
    for i, (row, values) in enumerate(zip(table.rows[1:], native[1:]), 1):
        alt = [box_text(words, cell) for cell in row.cells]
        cells = [c or "" for c in values]
        reasons = [] if headers_ok else ["table_header_disagreement"]
        if len(cells) != len(alt) or any(not a or not b or compact(a) != compact(b)
                                         for a, b in zip(cells, alt)):
            reasons.append("table_cells_disagree_or_row_unaligned")
        scope = None
        if is_recharge:
            # Scope follows the Platinum-only heading on the preceding page.
            # The layout read supplies a second view, never an owner override.
            key, amount = money_values(alt[0]), money_values(alt[1])
            primary_key = money_values(cells[0])
            if len(key) not in (1, 2) or len(amount) != 1:
                reasons.append("unparseable_recharge_row")
            else:
                lo, hi = key[0], key[-1]
                if lo > hi or (prior_bound is not None and lo <= prior_bound):
                    reasons.append("recharge_bounds_overlap_or_out_of_order")
                if primary_key != key:
                    reasons.append("recharge_bound_disagreement")
                # Anchor later rows to the aligned reference, so a disputed
                # row cannot poison checks on its unaffected neighbours.
                prior_bound = hi
                if platinum and not reasons:
                    scope = Scope(("Platinum",), lo, hi, provenance="inherited:PDF p.11 Platinum-only heading")
            if not platinum:
                reasons.append("missing_platinum_section_anchor")
        else:
            variant = alt[0].strip()
            if variant not in PLANS["summit-elite"].variants or not re.fullmatch(r"\d+\s*%", alt[2].strip()):
                reasons.append("unparseable_copay_row")
            elif not reasons:
                scope = Scope((variant,))
        # Cell boundaries matter for evidence. Verify numeric values per cell,
        # including cases where compacting whitespace would hide a displacement.
        if any(not inspect_numeric(a, b) for a, b in zip(
                [expand_table_units(x) for x in cells], alt)):
            reasons.append("numeric_cell_disagreement")
        # Native table output can concatenate words. For fully matched cells,
        # layout text preserves spacing without changing the agreed content.
        primary = " | ".join(cells) if reasons else " | ".join(alt)
        span = evidence(doc, page.number+1, f"{label} row {i}", class_, primary,
                        " | ".join(alt), scope if not reasons else None, row.bbox, reasons)
        span.update({"native_cells": cells, "layout_cells": alt, "cell_boxes": row.cells})
        result.append(span)
    return result


def room_spans(doc: dict, page, native: str, layout: str) -> list[dict]:
    silver, gold = ("Silver",), ("Gold", "Platinum")
    specs = (
        ("Silver room limit", "Up to 1% of Sum Insured per day", None, Scope(silver)),
        ("Gold and Platinum lower room band", "Sum Insured 3 lacs to 7.5 lacs", None,
         Scope(gold, 300_000, 750_000, provenance="inherited:Gold and Platinum room heading")),
        ("Gold and Platinum upper room band", "Sum Insured 10 Lacs and above", None,
         Scope(gold, 1_000_000, provenance="inherited:Gold and Platinum room heading")),
        ("ICU expenses", "If admitted in ICU", None, None),
        ("Room charges and exceptions", "a) In case of admission to a room at rates exceeding", "2. Pre-Hospitalization:", None),
    )
    result = []
    for label, start, end, scope in specs:
        item = clause(doc, page, native, layout, label, "benefits_and_limits",
                      start, end, scope, preview=scope is None)
        if scope and scope.variants == gold:
            anchor = "Gold Plan and Platinum Plan:"
            if not (section(native, anchor) and section(layout, anchor)):
                item["scope"] = None
                item["issues"].append("scope_heading_missing")
        if scope and scope.variants == silver:
            if not (section(native, "Silver Plan:") and section(layout, "Silver Plan:")):
                item["scope"] = None
                item["issues"].append("scope_heading_missing")
        item["section_path"] = "benefits_and_limits/inpatient/room_and_icu"
        result.append(item)
    return result


def extract_document(pdf, doc: dict, blob: Path) -> tuple[list[dict], list[dict]]:
    from .page_inspection import inspect_document
    from .inspection_artifacts import InspectionError
    try:
        inspection = inspect_document(blob)
    except InspectionError as exc:
        raise IngestionError(str(exc)) from exc
    safety_pages = {p["page"]: p for p in inspection["pages"]}
    layouts = layout_pages(blob)
    pages, spans = [], []
    with pdf.open(blob) as file:
        if len(layouts) != len(file):
            raise IngestionError(f"Page alignment failed for {doc['key']}; inspect the document.")
        native_pages = [p.get_text(sort=True) for p in file]
        for page in file:
            n = page.number+1
            native, layout = native_pages[n-1], layouts[n-1]
            uins = sorted(set(UIN.findall(native)) | set(UIN.findall(layout)))
            matching = all(set(UIN.findall(text)) == {doc["uin"]} for text in (native, layout))
            pages.append({
                "page": n, "uins": uins,
                "status": "inspection_only" if matching and native.strip() and layout.strip() and safety_pages[n]["status"] == "clean" else "needs_inspection",
                "visibility_issues": safety_pages[n]["issues"],
                "inspection_policy": inspection["policy"],
                "text": native, "layout_text": layout,
                "blocks": [{"bbox": list(b[:4]), "text": b[4]} for b in page.get_text("blocks", sort=True)
                           if b[6] == 0],
            })
            if not matching or not native.strip() or not layout.strip() or safety_pages[n]["status"] != "clean":
                spans.append(evidence(doc, n, "Unverified page", "general_conditions",
                                      native, layout, None, issues=tuple(i["code"] for i in safety_pages[n]["issues"]) or ("page_identity_or_text_unverified",)))
                continue
            if doc["key"] == "copperlark-wording" and n == 8:
                spans.extend(room_spans(doc, page, native, layout))
            elif doc["key"] == "copperlark-wording" and n == 11:
                spans.append(clause(doc, page, native, layout, "Clause 14: Maternity expenses", "benefits_and_limits",
                                    "14. Maternity Expenses", "15. New Born Baby Cover", Scope(("Gold", "Platinum"))))
            elif doc["key"] == "copperlark-wording" and n == 12:
                spans.extend(table_rows(doc, page, layout_words(blob, n), "recharge", (native_pages[10], layouts[10])))
            elif doc["key"] == "copperlark-wording" and n == 15:
                spans.extend([
                    clause(doc, page, native, layout, "Excl18: Silver maternity exclusion", "exclusions",
                           "14. Maternity (Excl18)", "SECTION D) EXCLUSIONS UNDER THE POLICY-SPECIFIC EXCLUSIONS",
                           Scope(("Silver",))),
                    clause(doc, page, native, layout, "Gold and Platinum maternity waiting period", "waiting_periods",
                           "I. Waiting Period for Maternity Expenses", "II. General Exclusions",
                           Scope(("Gold", "Platinum"))),
                ])
            elif doc["key"] == "copperlark-wording" and n == 21:
                spans.append(clause(doc, page, native, layout, "Optional room rent cap", "options",
                                    "vi. Room Rent capping discount", "vii. Wellness Discount",
                                    Scope(("Gold", "Platinum"), 300_000,
                                          required_options=("room-rent-capping-discount",))))
            elif doc["key"] == "copperlark-cis" and n == 2:
                spans.extend([
                    clause(doc, page, native, layout, "CIS Gold and Platinum maternity", "benefits_and_limits",
                           "Maternity Expenses-Medical expenses", "New Born Baby Cover",
                           Scope(("Gold", "Platinum"), provenance="inherited:Gold and Platinum CIS heading")),
                    clause(doc, page, native, layout, "CIS Platinum Recharge", "benefits_and_limits",
                           "Recharge Benefit", "Optional Cover",
                           Scope(("Platinum",), provenance="inherited:Platinum-only CIS heading")),
                ])
            elif doc["key"] == "lilacgrove-cis" and n == 1:
                item = clause(doc, page, native, layout, "CIS selected sum insured depends on schedule",
                              "general_conditions", "The Sum Insured opted by you", None, None, preview=True)
                item["section_path"] = "general_conditions/policy_schedule/sum_insured"
                spans.append(item)
            elif doc["key"] == "lilacgrove-wording" and n == 62:
                spans.extend(table_rows(doc, page, layout_words(blob, n), "copay", ("", "")))
    return pages, spans


def assess(span: dict, plan: Plan, accepted: bool, default: Scope | None = None) -> str:
    if span["issues"]:
        return "quarantined"
    if span["uin"] != plan.uin or span["sha256"] != SEED_HASHES.get(span["document"]):
        return "out_of_scope"
    existing = span["scope"]
    scope = Scope(**existing) if existing else default
    if scope is None:
        return "unknown_scope"
    if not scope.includes(plan.variant, plan.amount, plan.options):
        return "out_of_scope"
    return "eligible" if accepted else "awaiting_source_confirmation"


def store_blob(source: Path, digest: str, store: Path) -> Path:
    content = source.read_bytes()
    if sha(content) != digest:
        raise IngestionError(f"Source changed during ingestion: {source.name}. Scan again.")
    path = store / f"{digest}.pdf"
    try:
        with path.open("xb") as handle:
            handle.write(content)
    except FileExistsError:
        if sha(path.read_bytes()) != digest:
            raise IngestionError(f"Stored copy failed hash verification: {path.name}. Use a new output folder.")
    if sha(path.read_bytes()) != digest:
        raise IngestionError(f"Could not verify stored bytes: {path.name}.")
    return path


def build(corpus: Path, output: Path, record: dict | None = None) -> dict:
    try:
        import pymupdf
    except ModuleNotFoundError as e:
        raise IngestionError("Install the pinned Python package from requirements-ingestion.txt.") from e
    from .inspection_artifacts import contained_output
    output = contained_output(output)
    versions = tools(pymupdf)
    manifest = scan(corpus)
    accepted, defaults = validate_confirmation(manifest, record)
    source_root = corpus.parent if corpus.parent.name == "input" else corpus
    if output.resolve().is_relative_to(source_root.resolve()):
        raise IngestionError("Choose an output directory outside the source corpus.")
    # The caller selects a fresh run path. Never replace a previous output.
    output.mkdir(parents=True, exist_ok=False)
    source_store = output / "sources"
    source_store.mkdir()
    write_json(output / "manifest.json", manifest)
    write_json(output / "confirmation-template.json", confirmation_template(manifest))
    if record is not None:
        write_json(output / "confirmation.json", record)
    documents, spans = [], []
    for doc in manifest["documents"]:
        status = doc["status"]
        if status != "matches_catalogue":
            documents.append({"document": doc["key"], "input_status": status, "pages": 0})
            continue
        blob = store_blob(corpus / doc["filename"], doc["observed_sha256"], source_store)
        try:
            pages, doc_spans = extract_document(pymupdf, doc, blob)
        except (IngestionError, ValueError, ElementTree.ParseError, pymupdf.FileDataError) as e:
            documents.append({"document": doc["key"], "input_status": "extraction_failed",
                              "reason": str(e), "pages": 0})
            continue
        write_json(output / f"{doc['key']}-pages.json", pages)
        document_verified = bool(pages) and all(page["status"] == "inspection_only" for page in pages)
        for span in doc_spans:
            if not document_verified:
                span["issues"].append("source_page_identity_or_text_review_required")
            span["plan"] = doc["plan"]
            spans.append(span)
        documents.append({"document": doc["key"], "input_status": status, "pages": len(pages),
                          "pages_needing_inspection": sum(p["status"] != "inspection_only" for p in pages),
                          "confirmed": doc["key"] in accepted})
    # Scope approvals can only cite previews this exact run could offer.
    preview = [{"document": s["document"], "sha256": s["sha256"], "section": s["section_class"],
                "section_path": s.get("section_path"), "source_span_id": s["id"],
                "page": s["page"], "label": s["label"], "excerpt": s["text"]}
               for s in spans if s["scope_preview"] and not s["issues"]]
    from .safety_gate import require_seed_safety, SafetyError
    from .indexing import SEED_INPUTS
    try:
        require_seed_safety(output, SEED_HASHES, SEED_INPUTS)
    except SafetyError as exc:
        # Fresh runs remain diagnostic until their exact approval/safety contracts can pass.
        preview = []
        for span in spans:
            span["issues"].append("seed_safety_attestation_required")
        safety_reason = str(exc)
    else:
        safety_reason = None
    previews_by_id = {s["source_span_id"]: s for s in preview}
    for (document, class_, path), (span_id, _) in defaults.items():
        offered = previews_by_id.get(span_id)
        if (not offered or (document, class_) != (offered["document"], offered["section"])
                or (path is not None and path != offered["section_path"])):
            raise IngestionError(f"Section default did not match an offered inspection span: {span_id}.")
    verified = {d["document"] for d in documents if d["input_status"] == "matches_catalogue"
                and d["pages"] and not d["pages_needing_inspection"]}
    for span in spans:
        source = next(d for d in SEEDS if d.key == span["document"])
        if source.role == "customer_information_sheet":
            wording = next(d for d in SEEDS if d.plan == source.plan and d.role == "policy_wording")
            if wording.key not in verified:
                span["issues"].append("linked_wording_unverified")
        if span["scope_preview"] and not span["issues"] and span["scope"] is None:
            key = (span["document"], span["section_class"])
            default = defaults.get((*key, span.get("section_path"))) or defaults.get((*key, None))
            if default:
                source_span_id, approved_scope = default
                span["scope"] = asdict(approved_scope)
                span["scope_confirmation_span_id"] = source_span_id
        span["status"] = assess(span, PLANS[span["plan"]], span["document"] in accepted)
    write_json(output / "section-previews.json", preview)
    write_json(output / "inspection-spans.json", spans)
    eligible = [s for s in spans if s["status"] == "eligible"]
    write_json(output / "eligible-evidence.json", eligible)
    statuses = {k: sum(s["status"] == k for s in spans) for k in
                ("eligible", "awaiting_source_confirmation", "unknown_scope", "quarantined", "out_of_scope")}
    result = {
        "artifact_status": "local_ingestion_only",
        "safety_admission_reason": safety_reason,
        "manifest_id": manifest["manifest_id"],
        "scope_rules": RULES_VERSION,
        "table_strategy": "pymupdf-lines/poppler-bbox",
        "versions": versions,
        "documents": documents,
        "span_status_counts": statuses,
        "source_confirmation_pending": sorted(set(d["key"] for d in manifest["documents"]) - accepted),
    }
    write_json(output / "summary.json", result)
    return result
