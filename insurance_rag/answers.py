"""Field-scoped local comparison drafts with verified PDF quotes."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from .indexing import PRODUCTS, load_confirmed_evidence
from .ingest import IngestionError, PLANS, SEEDS
from .retrieval import INDEX_MANIFEST_SHA256, SeedRetriever

GOLD, ELITE = tuple(PLANS)
ANSWER_VERSION = "seed-field-answers-1"


class CitationError(IngestionError):
    """A proposed citation could not be verified against its approved PDF."""


@dataclass(frozen=True)
class Quote:
    label: str
    text: str | tuple[str, ...]


@dataclass(frozen=True)
class Rule:
    statement: str
    quotes: tuple[Quote, ...]


@dataclass(frozen=True)
class Part:
    key: str
    query: str
    missing: str
    rules: dict[str, Rule] | None = None
    only_plan: str | None = None


@dataclass(frozen=True)
class Field:
    title: str
    parts: tuple[Part, ...]


ROOM = Quote("Gold and Platinum upper room band", "Sum Insured 10 Lacs and above - eligible for any room category.")
ICU = Quote("ICU expenses", "If admitted in ICU, the Company will pay up to actual ICU expenses provided by Hospital.")
ROOM_CONDITION = Quote("Room charges and exceptions", "In case of admission to a room at rates exceeding the limits as mentioned under (i)")
ROOM_NO_DIFFERENTIAL = Quote(
    "Room charges and exceptions", "Proportionate deductions shall not apply in respect of the Hospitals which do not follow differential billings"
)
ROOM_PRORATION = Quote(
    "Room charges and exceptions", "shall be payable in the same proportion as the admissible rate per day bears to the actual rate per day of room rent charges."
)
ROOM_COST_EXCEPTIONS = Quote(
    "Room charges and exceptions", "with the exception of cost of Pharmacy/medicines, consumables, implants, medical devices & diagnostics"
)
ROOM_NO_DIFFERENTIAL_EXPENSES = Quote(
    "Room charges and exceptions", "or for those expenses in respect of which differential billing is not adopted based on the room category."
)
SCHEDULE = Quote("CIS selected sum insured depends on schedule", "The Sum Insured opted by you is mentioned in the Policy Schedule.")
MATERNITY_TERM = Quote(
    "Clause 14: Maternity expenses", "Waiting period of 72 months as mentioned in the Policy Schedule would apply from the date of issuance of the first Health Guard Policy with Us."
)
MATERNITY_PORTABILITY = Quote(
    "Clause 14: Maternity expenses", "If the Insured Person is continuously covered without any break as defined under the portability norms of the extant IRDAI (Health Insurance) Regulations, then waiting period for the same would be reduced to the extent of prior coverage where Insured Person is having policy with Maternity Expense benefit."
)
MATERNITY_ECTOPIC = Quote(
    "Gold and Platinum maternity waiting period",
    "this exclusion will not apply to Ectopic Pregnancy proved by diagnostic means and certified to be life threatening by the attending Medical Practitioner.",
)
MATERNITY_SUBLIMIT = Quote(
    "Clause 14: Maternity expenses",
    "Our maximum liability per delivery or termination shall be limited to the amount specified in the Policy Schedule as per Sum Insured opted.",
)
MATERNITY_COUNT = Quote("Clause 14: Maternity expenses", "limited to maximum 2 deliveries or termination(s) or either")
ELITE_ROWS = tuple(
    Quote(f"Annexure V co-payments row {i}", ("Elite", category, copay))
    for i, category, copay in (
        (9, "General Ward", "0%"),
        (10, "Twin Sharing Room", "0%"),
        (11, "All Room Categories except deluxe and Suite", "0%"),
        (12, "All Room Categories", "20%"),
    )
)

FIELDS = {
    "base_sum_insured": Field("Base sum insured", (
        Part("policy_context", "base sum insured amount policy schedule inpatient hospital room band",
             "No approved passage explains the amount for this configuration.", {
                 GOLD: Rule("The wording puts Gold at the selected ₹10 lakh comparison amount in the ₹10 lakh-and-above room band.", (ROOM,)),
                 ELITE: Rule("The information sheet says the Policy Schedule records the selected sum insured.", (SCHEDULE,)),
             }),
        Part("issued_sum_insured", "issued Policy Schedule individual selected base sum insured",
             "No issued Policy Schedule is in the approved evidence. ₹10 lakh is the comparison configuration."),
    )),
    "room_and_icu": Field("Room and ICU", (
        Part("room_eligibility", "eligible inpatient hospital room category limit for base sum insured",
             "The approved passages do not establish the full room eligibility rule.", {
                 GOLD: Rule("The ₹10 lakh-and-above Gold band is eligible for any room category under this clause.", (ROOM,)),
             }),
        Part("icu", "limits and reimbursement for intensive care ICU expenses",
             "No applicable ICU limit or reimbursement clause is in the approved passages.", {
                 GOLD: Rule("The ICU clause states reimbursement up to actual ICU expenses provided by the hospital.", (ICU,)),
             }),
        Part("higher_room_category", "higher hospital room category room charge deduction deluxe suite and exceptions",
             "No eligible higher-room charge rule is in the approved passages.", {
                 GOLD: Rule(
                     "The deduction note applies when the room charge exceeds a limit under item (i). Certain items and expenses without differential billing are exempt from proration. The ₹10 lakh base room-band clause does not set a room-category cap.",
                     (ROOM, ROOM_CONDITION, ROOM_PRORATION, ROOM_COST_EXCEPTIONS, ROOM_NO_DIFFERENTIAL, ROOM_NO_DIFFERENTIAL_EXPENSES),
                 ),
                 ELITE: Rule(
                     "Annexure V lists 0% for the category excluding deluxe and suite, and 20% for the all-room-categories tier. These rows describe co-pay tiers. The approved passages do not establish an individual upgrade charge.",
                     ELITE_ROWS[2:],
                 ),
             }),
        Part("issued_upgrade_charge", "issued policy schedule room upgrade charge specific limits",
             "The approved table does not determine charges under an issued policy.", only_plan=ELITE),
    )),
    "waiting_periods": Field("Waiting periods", (
        Part("initial", "initial illness waiting period and accident exceptions", "The initial illness waiting period is missing from the approved passages."),
        Part("pre_existing", "pre-existing disease waiting period and exceptions", "The pre-existing disease waiting period is missing from the approved passages."),
        Part("specified_conditions", "specified disease procedures waiting period list and exceptions",
             "The specified disease or procedure waiting-period rules are missing from the approved passages."),
        Part("maternity_context", "maternity waiting period and portability conditions clause C.14",
             "The applicable maternity waiting-period conditions are missing from the approved passages.", {
                 GOLD: Rule(
                     "The Gold maternity wording states a 72-month waiting period tied to the first Health Guard policy. The wording describes reduced waiting for continuous prior coverage under portability when the prior policy included maternity benefits. The related exclusion has an exception for diagnostically proved, medically certified life-threatening ectopic pregnancy.",
                     (MATERNITY_TERM, MATERNITY_PORTABILITY, MATERNITY_ECTOPIC),
                 ),
             }, only_plan=GOLD),
    )),
    "copay_and_deductible": Field("Co-pay and deductible", (
        Part("copay", "co-payment room category general ward twin sharing deluxe suite and applicable rates",
             "No applicable co-pay schedule is in the approved passages.", {
                 ELITE: Rule(
                     "Elite Annexure V lists 0% for General Ward, Twin Sharing Room, and the category excluding deluxe and suite. It lists 20% for the All Room Categories tier.",
                     ELITE_ROWS,
                 ),
             }),
        Part("deductible", "policy deductible threshold annual aggregate or per claim",
             "The approved passages do not establish the applicable deductible."),
    )),
    "hospitalization_windows": Field("Before and after hospitalization", (
        Part("before", "general pre-hospitalization expenses number of days and eligible claim conditions",
             "General pre-hospitalization days and claim conditions are missing. Maternity-specific terms do not establish the general rule."),
        Part("after", "general post-hospitalization expenses number of days and eligible claim conditions",
             "General post-hospitalization days and claim conditions are missing. Maternity-specific terms do not establish the general rule."),
    )),
    "restoration": Field("Restoration of cover", (
        Part("trigger", "restoration reinstatement recharge benefit trigger sum insured",
             "An applicable restoration trigger is missing from the approved passages."),
        Part("amount", "restoration reinstatement how much cover is restored amount limit",
             "An applicable restoration amount is missing from the approved passages."),
        Part("reuse", "restoration replenishment repeat claim same illness frequency use conditions",
             "The circumstances and limits for using restored cover are missing."),
    )),
    "exclusions_and_sublimits": Field("Key exclusions and sub-limits", (
        Part("material_exclusions", "complete material exclusions section relevant to the selected variant",
             "The approved seed passages do not cover the exclusion section or a reviewed list of material exclusions."),
        Part("sublimits", "applicable benefit sub-limits and policy schedule caps including maternity",
             "The approved seed passages do not establish applicable benefit sub-limits.", {
                 GOLD: Rule(
                     "The Gold maternity wording limits the benefit to two deliveries or terminations in total, with the amount per event in the Policy Schedule. The approved passages do not give that amount.",
                     (MATERNITY_COUNT, MATERNITY_SUBLIMIT),
                 ),
             }),
        Part("issued_maternity_sublimit", "policy schedule amount maternity per delivery or termination",
             "No issued Policy Schedule establishes the maternity amount per event.", only_plan=GOLD),
    )),
}


def normalized(text: str) -> str:
    # Preserve punctuation, decimals, units, signs and case. PDF line wrapping
    # and layout whitespace may differ between the extraction views.
    return re.sub(r"\s+", " ", text).strip()


class PDFVerifier:
    def __init__(self, run: Path, scope: ExitStack):
        try:
            import pymupdf
        except ModuleNotFoundError as e:
            raise CitationError("Install requirements-ingestion.txt for local PDF verification.") from e
        self.pdf = pymupdf
        self.run = run
        self.root = (run / "sources").resolve()
        self.files = {}
        self.page_text = {}
        self.scope = scope
        _, sources = load_confirmed_evidence(run)
        self.sources = {s["id"]: s for s in sources}
        self.roles = {s.key: s.role for s in SEEDS}

    def _page(self, digest: str, number: int):
        file = self.root / f"{digest}.pdf"
        if digest not in self.files:
            if file.resolve().parent != self.root:
                raise CitationError("The pinned PDF resolves outside the source store.")
            try:
                raw = file.read_bytes()
            except OSError as e:
                raise CitationError(f"Cannot read approved PDF {digest}. Restore the verified copy and retry.") from e
            if hashlib.sha256(raw).hexdigest() != digest:
                raise CitationError(f"Approved PDF checksum mismatch for {digest}. Restore the verified copy and retry.")
            try:
                self.files[digest] = self.scope.enter_context(self.pdf.open(stream=raw, filetype="pdf"))
            except (ValueError, RuntimeError) as e:
                raise CitationError(f"Cannot open approved PDF {digest}.") from e
        doc = self.files[digest]
        if type(number) is not int or not 1 <= number <= len(doc):
            raise CitationError("Citation page lies outside the approved PDF.")
        return file, doc[number - 1]

    def cite(self, plan: str, chunk: dict, quote: Quote) -> dict:
        # Revalidate linkage before full-page or clipped/table-cell quote verification.
        load_confirmed_evidence(self.run)
        source = self.sources.get(chunk["source_span_id"])
        if (source is None or chunk["plan"] != plan or source["plan"] != plan
                or source["sha256"] != chunk["document_sha256"] or source["page"] != chunk["pdf_page"]
                or source["label"] != quote.label or source["document"] != chunk["document"]
                or source["text"] != chunk["body"]):
            raise CitationError("Claim refers to a different plan, page or unapproved source span.")
        digest, number = source["sha256"], source["page"]
        file, page = self._page(digest, number)
        if isinstance(quote.text, tuple):
            boxes = source.get("cell_boxes")
            expected = source.get("layout_cells")
            if not boxes or not expected or len(boxes) != len(quote.text) or tuple(expected) != quote.text:
                raise CitationError("Claim does not match the approved table row.")
            for cell, box in zip(quote.text, boxes, strict=True):
                if box is None or normalized(page.get_text(sort=True, clip=self.pdf.Rect(box))) != normalized(cell):
                    raise CitationError(f"Table cell verification failed on PDF page {number}.")
            rendered = " | ".join(quote.text)
            verified_as = "pdf_row_cells"
        else:
            pin = (digest, number)
            if pin not in self.page_text:
                self.page_text[pin] = normalized(page.get_text(sort=True))
            rendered = normalized(quote.text)
            if not rendered or rendered not in normalized(source["text"]) or rendered not in self.page_text[pin]:
                raise CitationError(f"Quote verification failed for {quote.label} on PDF page {number}.")
            verified_as = "pdf_page_verbatim"
        return {
            "source_span_id": source["id"], "chunk_id": chunk["chunk_id"],
            "document": source["document"], "document_role": self.roles[source["document"]],
            "source_sha256": digest, "pdf_page": number,
            "pdf_url": f"{file.as_uri()}#page={number}", "quote": rendered, "verified_as": verified_as,
        }


def answer_fields(search: SeedRetriever, run: Path, plan: str, field: str = "all") -> dict:
    if plan not in (*PLANS, "both") or field not in (*FIELDS, "all"):
        raise IngestionError("Choose a seed plan and a supported comparison field.")
    plans = list(PLANS) if plan == "both" else [plan]
    fields = list(FIELDS) if field == "all" else [field]
    result = {}
    with ExitStack() as scope:
        verifier = PDFVerifier(run, scope)
        for key in plans:
            cells = {}
            for field_key in fields:
                spec = FIELDS[field_key]
                parts = {}
                for part in spec.parts:
                    if part.only_plan and part.only_plan != key:
                        continue
                    trace = search.retrieve(key, query=part.query)["plans"][key]
                    candidates = {r["label"]: r for r in trace["passages"]}
                    candidates.update((e["passage"]["label"], e["passage"]) for e in trace["expanded"])
                    rule = (part.rules or {}).get(key)
                    claims, gaps = [], []
                    if rule and all(q.label in candidates for q in rule.quotes):
                        citations = [verifier.cite(key, candidates[q.label], q) for q in rule.quotes]
                        claims.append({"statement": rule.statement, "citations": citations})
                    else:
                        gaps.append(part.missing)
                    parts[part.key] = {
                        "status": "supported" if claims else "insufficient_evidence",
                        "claims": claims,
                        "evidence_gaps": gaps,
                        "retrieval": {
                            "query": part.query, "status": trace["status"],
                            "ranked_ids": [c["chunk_id"] for c in trace["passages"]],
                            "expanded_ids": [x["passage"]["chunk_id"] for x in trace["expanded"]],
                        },
                    }
                supported = sum(p["status"] == "supported" for p in parts.values())
                status = "supported" if supported == len(parts) else "partial" if supported else "insufficient_evidence"
                cells[field_key] = {"title": spec.title, "status": status, "parts": parts}
            plan_config = PLANS[key]
            result[key] = {
                "comparison_configuration": {
                    "product": PRODUCTS[key], "variant": plan_config.variant,
                    "base_sum_insured_rupees": plan_config.amount, "options": list(plan_config.options),
                    "basis": "owner_selected_comparison_configuration",
                },
                "fields": cells,
            }
    return {
        "status": "local_draft_only",
        "pdf_verification": {"pymupdf": verifier.pdf.VersionBind, "mupdf": verifier.pdf.VersionFitz}, "answer_rules": ANSWER_VERSION,
        "source_manifest_id": search.manifest["source_manifest_id"],
        "index_manifest_sha256": INDEX_MANIFEST_SHA256, "plans": result,
    }
