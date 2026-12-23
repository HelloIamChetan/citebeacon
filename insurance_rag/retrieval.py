"""Read-only retrieval over the verified, owner-confirmed seed indexes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from .indexing import (
    DIMENSION, MODEL_FILES, MODEL_NAME, MODEL_REVISION, LocalBGE,
    bm25_hits, chunk_passages, file_sha, load_confirmed_evidence,
)
from .ingest import IngestionError, PLANS, SEED_HASHES
from .safety_gate import require_seed_safety, SafetyError
from .indexing import SEED_INPUTS

INDEX_MANIFEST_SHA256 = "unavailable-in-public-snapshot"
RETRIEVAL_VERSION = "seed-retrieval-1"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
CANDIDATES = 8
FUSION_CONSTANT = 60
FINAL_HITS = 5
MAX_EXPANDED = 3
MAX_QUERY_LENGTH = 1200
STOPWORDS = set("a an and are as at be by can do does for from how i in is it me of on or our that the this to was what when where which who will with would you".split())

# Exact references are anchored to specific reviewed source locations. Do not
# infer a clause hit from a number in a body, footnote, or embedding result.
APPROVED_REFERENCES = {
    "health-guard-gold": {
        "clause:c1": ("Gold and Platinum upper room band", "ICU expenses", "Room charges and exceptions"),
        "clause:c14": ("Clause 14: Maternity expenses", "CIS Gold and Platinum maternity"),
    },
    "reassure-elite": {
        "annexure:v": tuple(f"Annexure V co-payments row {i}" for i in range(9, 13)),
    },
}
APPROVED_LINKS = {
    "health-guard-gold": {
        "Gold and Platinum upper room band": (("Room charges and exceptions", "conditional room-charge rule and exceptions"),),
        "Room charges and exceptions": (("Gold and Platinum upper room band", "room band referenced by the deduction rule"),),
        "Clause 14: Maternity expenses": (
            ("Gold and Platinum maternity waiting period", "related waiting-period condition"),
            ("CIS Gold and Platinum maternity", "linked customer information sheet"),
        ),
        "Gold and Platinum maternity waiting period": (("Clause 14: Maternity expenses", "related benefit and schedule conditions"),),
        "CIS Gold and Platinum maternity": (("Clause 14: Maternity expenses", "policy wording for the summarized benefit"),),
    },
    "reassure-elite": {
        "Annexure V co-payments row 11": (("Annexure V co-payments row 12", "companion room category row in the Elite table"),),
        "Annexure V co-payments row 12": (("Annexure V co-payments row 11", "companion room category row in the Elite table"),),
    },
}
INLINE_REFERENCE = re.compile(
    r"\b(?:excl\s*[-.]?\s*\d{1,3}|annexure\s+[ivxlcdm]+|"
    r"(?:clause|section)\s+[a-z]?\s*\.?\s*\d+(?:\.\d+)*|"
    r"c\s*\.?\s*\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)


class RetrievalError(IngestionError):
    """The requested retrieval could not be run safely."""


def normalize_reference(value: str) -> str:
    cleaned = re.sub(r"\s+", "", value.casefold())
    exclusion = re.fullmatch(r"excl[-.]?(\d{1,3})", cleaned)
    if exclusion:
        return f"excl:{int(exclusion[1])}"
    annexure = re.fullmatch(r"annexure([ivxlcdm]+)", cleaned)
    if annexure:
        return f"annexure:{annexure[1]}"
    clause = re.fullmatch(r"(?:clause|section)?([a-z]?)\.?(\d+(?:\.\d+)*)", cleaned)
    if clause:
        section, number = clause.groups()
        return f"clause:{section}{number}"
    raise RetrievalError("Use a clause or annexure reference such as C.14, 4.7, Excl18 or Annexure V.")


def query_references(query: str) -> list[str]:
    if re.fullmatch(r"\s*\d+(?:\.\d+)+\s*", query):
        return [normalize_reference(query)]
    return list(dict.fromkeys(normalize_reference(m.group()) for m in INLINE_REFERENCE.finditer(query)))


def keyword_expression(query: str) -> str:
    tokens = dict.fromkeys(re.findall(r"[^\W_]+", query.casefold()))
    return " OR ".join(f'"{token}"' for token in list(t for t in tokens if t not in STOPWORDS)[:48])


def reciprocal_rank_fusion(*rankings: list[str]) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (FUSION_CONSTANT + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def verified_bytes(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RetrievalError(f"Artifact checksum mismatch: {path.name}. Use the verified seed build.")
    return raw


class SeedRetriever:
    def __init__(self, run: Path, indexes: Path, model_dir: Path):
        try:
            import faiss
            import numpy as np
        except ModuleNotFoundError as e:
            raise RetrievalError("Install requirements-indexing.txt before running local retrieval.") from e

        self.indexes = indexes
        self.run = run
        self.model_dir = model_dir
        self.model = None
        manifest_id, evidence = load_confirmed_evidence(run)
        try:
            require_seed_safety(run, SEED_HASHES, SEED_INPUTS, index_manifest_sha256=INDEX_MANIFEST_SHA256)
        except SafetyError as exc:
            raise RetrievalError(str(exc)) from exc
        self.manifest = json.loads(verified_bytes(indexes / "manifest.json", INDEX_MANIFEST_SHA256))
        expected_model = {"model": MODEL_NAME, "revision": MODEL_REVISION, "files_sha256": MODEL_FILES,
                          "dimension": DIMENSION, "device": "CPU", "pooling": "CLS plus L2 normalization"}
        if (self.manifest["status"] != "verified_local_indexes_only"
                or self.manifest["source_manifest_id"] != manifest_id
                or self.manifest["embedding"] != expected_model):
            raise RetrievalError("The index build does not match the approved evidence and model.")
        chunks = json.loads(verified_bytes(indexes / "chunks.json", self.manifest["chunks_sha256"]))
        expected = chunk_passages(manifest_id, evidence)
        if len(chunks) != len(expected) or any(
            {k: v for k, v in actual.items() if k != "embedding_tokens"} != approved
            for actual, approved in zip(chunks, expected)
        ):
            raise RetrievalError("The chunk catalogue diverges from the approved evidence.")

        self.by_plan = {}
        self.vector_indexes = {}
        self.row_ids = {}
        self.references = {}
        self.links = {}
        for plan in PLANS:
            folder = indexes / plan
            files = self.manifest["plans"][plan]["files"]
            selected = [c for c in chunks if c["plan"] == plan]
            expected_map = [{"chunk_id": c["chunk_id"], "source_span_id": c["source_span_id"]}
                            for c in selected]
            if json.loads(verified_bytes(folder / "rows.json", files["rows.json"])) != expected_map:
                raise RetrievalError(f"FAISS row mapping differs from approved {plan} chunks.")
            raw_index = verified_bytes(folder / "vectors.faiss", files["vectors.faiss"])
            index = faiss.deserialize_index(np.frombuffer(raw_index, dtype=np.uint8))
            if index.ntotal != len(selected) or index.d != DIMENSION or index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise RetrievalError(f"FAISS metric, dimension or count mismatch for {plan}.")
            if file_sha(folder / "bm25.sqlite") != files["bm25.sqlite"]:
                raise RetrievalError(f"BM25 database checksum mismatch for {plan}.")
            by_label = {c["label"]: c["chunk_id"] for c in selected}
            self.by_plan[plan] = {c["chunk_id"]: c for c in selected}
            self.row_ids[plan] = [c["chunk_id"] for c in selected]
            self.vector_indexes[plan] = index
            self.references[plan] = {ref: tuple(by_label[label] for label in labels)
                                     for ref, labels in APPROVED_REFERENCES[plan].items()}
            self.links[plan] = {
                by_label[source]: tuple((by_label[target], why) for target, why in edges)
                for source, edges in APPROVED_LINKS[plan].items()
            }

    def _allowed(self, plan: str, chunk_id: str) -> dict:
        hit = self.by_plan[plan].get(chunk_id)
        if hit is None:
            raise RetrievalError(f"Search selected a passage outside the verified {plan} corpus.")
        return hit

    def _semantic(self, plan: str, vector) -> list[dict]:
        index = self.vector_indexes[plan]
        try:
            distances, order = index.search(vector, min(index.ntotal, CANDIDATES))
        except (ValueError, RuntimeError) as e:
            raise RetrievalError("Local FAISS search failed. Check the index and retry.") from e
        hits = []
        for score, row in zip(distances[0], order[0], strict=True):
            if not math.isfinite(score) or not 0 <= row < len(self.row_ids[plan]):
                raise RetrievalError("FAISS returned an invalid row mapping.")
            chunk = self._allowed(plan, self.row_ids[plan][row])
            hits.append({"chunk_id": chunk["chunk_id"], "cosine": float(score)})
        return sorted(hits, key=lambda hit: (-hit["cosine"], hit["chunk_id"]))

    def _keyword(self, plan: str, query: str) -> list[str]:
        expr = keyword_expression(query)
        if not expr:
            return []
        file = self.indexes / plan / "bm25.sqlite"
        if file_sha(file) != self.manifest["plans"][plan]["files"]["bm25.sqlite"]:
            raise RetrievalError(f"BM25 database changed for {plan}. Restore the verified index and retry.")
        try:
            hits = bm25_hits(file, expr)[:CANDIDATES]
        except sqlite3.Error as e:
            raise RetrievalError("Local BM25 search failed. Check the index and retry.") from e
        if file_sha(file) != self.manifest["plans"][plan]["files"]["bm25.sqlite"]:
            raise RetrievalError(f"BM25 database changed during retrieval for {plan}.")
        for hit in hits:
            self._allowed(plan, hit)
        return hits

    def _exact(self, plan: str, references: list[str]) -> dict[str, list[str]]:
        return {ref: [self._allowed(plan, c)["chunk_id"] for c in self.references[plan].get(ref, ())]
                for ref in references}

    def _expand(self, plan: str, selected: list[str], seeds: list[str], limit: int) -> list[dict]:
        if not limit:
            return []
        seen = set(selected)
        expanded = []
        for seed in seeds:
            self._allowed(plan, seed)
            for target, why in self.links[plan].get(seed, ()):
                if target in seen:
                    continue
                expanded.append({"passage": self._allowed(plan, target), "from_chunk_id": seed, "reason": why})
                seen.add(target)
                if len(expanded) == limit:
                    return expanded
        return expanded

    def retrieve(self, plan: str, *, query: str | None = None, reference: str | None = None,
                 top: int = FINAL_HITS, expand: int = MAX_EXPANDED) -> dict:
        load_confirmed_evidence(self.run)
        try:
            require_seed_safety(self.run, SEED_HASHES, SEED_INPUTS, index_manifest_sha256=INDEX_MANIFEST_SHA256)
        except SafetyError as exc:
            raise RetrievalError(str(exc)) from exc
        if plan not in (*PLANS, "both"):
            raise RetrievalError("Choose one of the approved seed plans or both.")
        if (query is None) == (reference is None):
            raise RetrievalError("Provide either a query or an exact reference.")
        if not 1 <= top <= FINAL_HITS or not 0 <= expand <= MAX_EXPANDED:
            raise RetrievalError("Use top 1–5 and expansion 0–3.")
        value = (query if query is not None else reference).strip()
        if not value or len(value) > MAX_QUERY_LENGTH:
            raise RetrievalError(f"Enter between 1 and {MAX_QUERY_LENGTH} characters.")
        if query is not None and not re.search(r"[^\W_]", value):
            raise RetrievalError("Enter a query containing words or a clause reference.")
        requested = list(PLANS) if plan == "both" else [plan]
        refs = [normalize_reference(value)] if reference is not None else query_references(value)
        exacts = {key: self._exact(key, refs) for key in requested}

        # A request for an unavailable exact reference yields an explicit
        # evidence gap. Approximate neighbours cannot stand in for that clause.
        vector = None
        if query is not None and (not refs or any(any(x.values()) for x in exacts.values())):
            try:
                if self.model is None:
                    self.model = LocalBGE(self.model_dir)
                vector, _ = self.model.embed([QUERY_INSTRUCTION + value])
            except (OSError, RuntimeError, ValueError, ModuleNotFoundError) as e:
                raise RetrievalError("Local query embedding failed. Check the model files and retry.") from e

        results = {}
        for key in requested:
            exact = exacts[key]
            exact_ids = list(dict.fromkeys(c for matches in exact.values() for c in matches))
            missing = [ref for ref, matches in exact.items() if not matches]
            semantic, keyword, fused = [], [], []
            if refs and not exact_ids:
                selected = []
                status = "exact_reference_unavailable"
            elif reference is not None:
                selected = exact_ids
                status = "exact_matches"
            else:
                semantic = self._semantic(key, vector)
                keyword = self._keyword(key, value)
                fused = reciprocal_rank_fusion([h["chunk_id"] for h in semantic], keyword)
                selected = list(dict.fromkeys([*exact_ids, *(item for item, _ in fused)]))[:top]
                status = "ranked_candidates"
            # Expand selected exact hits and the lead ranked hit. Lower-ranked
            # candidates can be inspected without adding all their neighbours.
            selected_exact = [item for item in selected if item in exact_ids]
            anchors = selected_exact or selected[:1]
            results[key] = {
                "status": status, "exact_matches": exact, "unavailable_references": missing,
                "semantic": semantic, "keyword_chunk_ids": keyword,
                "fused": [{"chunk_id": item, "rrf_score": score} for item, score in fused],
                "passages": [self._allowed(key, item) for item in selected],
                "expanded": self._expand(key, selected, anchors, expand),
            }
        return {
            "status": "retrieval_trace_only", "retrieval_rules": RETRIEVAL_VERSION,
            "source_manifest_id": self.manifest["source_manifest_id"],
            "index_manifest_sha256": INDEX_MANIFEST_SHA256,
            "query": value, "mode": "exact" if reference is not None else "hybrid", "plans": results,
        }
