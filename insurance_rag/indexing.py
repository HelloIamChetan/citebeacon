"""Build isolated local search indexes from the approved seed evidence export."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from importlib.metadata import version

from .ingest import IngestionError, PLANS, SEEDS, SEED_HASHES, assess, identity, write_json
from .safety_gate import SafetyError, require_seed_safety

TOPIC_VERSION = "seed-topics-1"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_FILES = {
    "model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
# Admission is limited to the owner-reviewed and independently enumerated seed run.
# A later edition or eligibility run requires its own approved input pin.
SEED_INPUTS = {
    "confirmation.json": "unavailable-in-public-snapshot",
    "verification.json": "unavailable-in-public-snapshot",
    "eligible-evidence.json": "unavailable-in-public-snapshot",
}
TOPICS = {
    "Gold and Platinum upper room band": "hospital room eligibility",
    "ICU expenses": "intensive care expenses",
    "Room charges and exceptions": "proportionate room charge deduction",
    "Clause 14: Maternity expenses": "maternity expenses and conditions",
    "Gold and Platinum maternity waiting period": "maternity waiting period",
    "CIS Gold and Platinum maternity": "maternity benefit summary",
    "Annexure V co-payments row 9": "general ward co-pay",
    "Annexure V co-payments row 10": "twin sharing room co-pay",
    "Annexure V co-payments row 11": "room co-pay excluding deluxe and suite",
    "Annexure V co-payments row 12": "co-pay by hospital room category",
    "CIS selected sum insured depends on schedule": "policy schedule sum insured",
}
PRODUCTS = {
    "health-guard-gold": "Bajaj General Health Guard",
    "reassure-elite": "Niva Bupa ReAssure 3.0",
}
BM25_WEIGHTS = (2.0, 1.5, 1.0, 1.0)
MAX_TOKENS = 512
DIMENSION = 384


class IndexBuildError(IngestionError):
    """Index inputs failed the approval, provenance or consistency checks."""


def file_sha(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def load_confirmed_evidence(run: Path) -> tuple[str, list[dict]]:
    try:
        require_seed_safety(run, SEED_HASHES, SEED_INPUTS)
    except SafetyError as exc:
        raise IndexBuildError(str(exc)) from exc
    inputs = {}
    for name, digest in SEED_INPUTS.items():
        # Verify the very bytes parsed, so a replacement cannot sneak between reads.
        raw = (run / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise IndexBuildError(f"{name} is not the pinned owner-confirmed seed artifact.")
        inputs[name] = json.loads(raw)

    verification = inputs["verification.json"]
    confirmation = inputs["confirmation.json"]
    evidence = inputs["eligible-evidence.json"]
    manifest_id = confirmation["manifest_id"]
    allow = {(s["id"], s["document"], s["pdf_page"], s["label"]) for s in verification["eligible"]}
    membership = {(s["id"], s["document"], s["page"], s["label"]) for s in evidence}
    if verification["status"] != "passed" or verification["manifest_id"] != manifest_id:
        raise IndexBuildError("The approval and evidence verification do not agree.")
    if len(evidence) != 11 or len({s["id"] for s in evidence}) != 11 or membership != allow:
        raise IndexBuildError("The eligible passages do not match the verified membership.")
    for s in evidence:
        mapping = confirmation["documents"].get(s["document"], {})
        if (
            not mapping.get("confirmed") or mapping.get("sha256") != s["sha256"]
            or mapping.get("uin") != s["uin"] or mapping.get("plan") != s["plan"]
            or s["status"] != "eligible" or s["plan"] not in PLANS
            or assess(s, PLANS[s["plan"]], True) != "eligible"
        ):
            raise IndexBuildError(f"Passage is not eligible for the confirmed plan: {s['id']}.")
    return manifest_id, evidence


def chunk_passages(manifest_id: str, evidence: list[dict]) -> list[dict]:
    chunks = []
    for source in evidence:
        label = source["label"]
        topic = TOPICS.get(label)
        if topic is None or not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){2,7}", topic):
            raise IndexBuildError(f"No valid neutral topic for approved passage {source['id']}.")
        plan = PLANS[source["plan"]]
        role = next(seed.role for seed in SEEDS if seed.key == source["document"])
        section = source.get("section_path") or source["section_class"]
        section_text = section.replace("_", " ").replace("/", " / ")
        scope = source["scope"]
        # Spell out the table row columns in the prefix. The separated body
        # remains the approved source rendering, not generated coverage text.
        table_columns = " | Columns: variant, room category, co-payment" if "layout_cells" in source else ""
        prefix = (
            f"{PRODUCTS[source['plan']]} | Selected configuration: {plan.variant}, INR {plan.amount} "
            f"base cover, options off | UIN: {source['uin']} | {role.replace('_', ' ')} | "
            f"PDF page {source['page']} | {section_text} | {label} | Topic: {topic}{table_columns}"
        )
        chunks.append({
            "chunk_id": identity([manifest_id, TOPIC_VERSION, source["id"], prefix]),
            "source_span_id": source["id"], "plan": source["plan"],
            "document": source["document"], "document_sha256": source["sha256"],
            "pdf_page": source["page"], "bbox": source["bbox"], "scope": scope,
            "topic": topic, "section": section_text, "label": label,
            "prefix": prefix, "body": source["text"],
        })
    return chunks


class LocalBGE:
    """Tokenize and embed on CPU using the pinned public ONNX model."""

    def __init__(self, model_dir: Path):
        import numpy
        import onnxruntime
        from tokenizers import Tokenizer

        for name, digest in MODEL_FILES.items():
            if file_sha(model_dir / name) != digest:
                raise IndexBuildError(f"Local model file failed checksum verification: {name}.")
        self.np = numpy
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        settings = onnxruntime.SessionOptions()
        settings.intra_op_num_threads = 1
        settings.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(model_dir / "model.onnx"), sess_options=settings, providers=["CPUExecutionProvider"]
        )
        self.inputs = {entry.name for entry in self.session.get_inputs()}

    def embed(self, texts: list[str]):
        np = self.np
        encodings = self.tokenizer.encode_batch(texts)
        counts = [len(enc.ids) for enc in encodings]
        if not counts or max(counts) > MAX_TOKENS:
            raise IndexBuildError("The approved passage and prefix exceed the local model context. Split and reverify first.")
        pad = self.tokenizer.token_to_id("[PAD]")
        ids = np.full((len(texts), max(counts)), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, encoding in enumerate(encodings):
            ids[i, :counts[i]] = encoding.ids
            mask[i, :counts[i]] = encoding.attention_mask
        tensors = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden, = self.session.run(["last_hidden_state"], {k: tensors[k] for k in self.inputs})
        vectors = np.ascontiguousarray(hidden[:, 0, :], dtype=np.float32)
        if vectors.shape != (len(texts), DIMENSION) or not np.isfinite(vectors).all():
            raise IndexBuildError("Local embedding shape or values failed validation.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms <= 0).any() or not np.isfinite(norms).all():
            raise IndexBuildError("Local embedding normalization failed.")
        return np.ascontiguousarray(vectors / norms), counts


def write_keyword_index(path: Path, chunks: list[dict]) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(topic, section, clause, body, tokenize='unicode61')")
        db.execute("CREATE TABLE membership (row_id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, "
                   "source_span_id TEXT UNIQUE NOT NULL, source_document TEXT NOT NULL, pdf_page INTEGER NOT NULL)")
        for i, chunk in enumerate(chunks, 1):
            db.execute("INSERT INTO passages(rowid, topic, section, clause, body) VALUES (?, ?, ?, ?, ?)", (
                i, chunk["topic"], chunk["section"], chunk["label"], chunk["body"],
            ))
            db.execute("INSERT INTO membership VALUES (?, ?, ?, ?, ?)", (
                i, chunk["chunk_id"], chunk["source_span_id"], chunk["document"], chunk["pdf_page"],
            ))


def read_only_sql(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def bm25_hits(path: Path, expression: str) -> list[str]:
    """Execute a trusted diagnostic FTS expression against one read-only corpus."""
    weights = ", ".join(str(x) for x in BM25_WEIGHTS)
    query = f"""SELECT m.chunk_id
        FROM passages JOIN membership m ON m.row_id=passages.rowid
        WHERE passages MATCH ? ORDER BY bm25(passages, {weights}), m.chunk_id"""
    with closing(read_only_sql(path)) as db:
        return [row[0] for row in db.execute(query, (expression,))]


def check_plan_index(folder: Path, chunks: list[dict], vectors) -> dict:
    import faiss
    import numpy as np

    expected = [c["chunk_id"] for c in chunks]
    mapping = json.loads((folder / "rows.json").read_text(encoding="utf-8"))
    if mapping != [{"chunk_id": c["chunk_id"], "source_span_id": c["source_span_id"]} for c in chunks]:
        raise IndexBuildError("FAISS row mapping failed membership verification.")
    index = faiss.read_index(str(folder / "vectors.faiss"))
    if index.ntotal != len(chunks) or index.d != DIMENSION or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise IndexBuildError("FAISS row count, dimension or metric does not match the build.")
    if not np.array_equal(index.reconstruct_n(0, index.ntotal), vectors):
        raise IndexBuildError("FAISS persisted vectors differ from the verified input vectors.")
    scores, positions = index.search(vectors, index.ntotal)
    if not np.isfinite(scores).all() or any(sorted(p.tolist()) != list(range(len(chunks))) for p in positions):
        raise IndexBuildError("FAISS search returned a row outside the approved plan mapping.")

    sql = folder / "bm25.sqlite"
    with closing(read_only_sql(sql)) as db:
        actual = db.execute("""SELECT p.rowid, m.chunk_id, m.source_span_id, m.source_document,
            m.pdf_page, p.topic, p.section, p.clause, p.body
            FROM passages p LEFT JOIN membership m ON m.row_id=p.rowid ORDER BY p.rowid""").fetchall()
        expected_rows = [
            (i, c["chunk_id"], c["source_span_id"], c["document"], c["pdf_page"],
             c["topic"], c["section"], c["label"], c["body"]) for i, c in enumerate(chunks, 1)
        ]
        if actual != expected_rows or db.execute("SELECT count(*) FROM membership").fetchone()[0] != len(chunks):
            raise IndexBuildError("BM25 indexed content or membership differs from the approved chunks.")
    forbidden = '"Excl18" OR "Recharge" OR "Classic" OR "single private air-conditioned room"'
    if bm25_hits(sql, forbidden):
        raise IndexBuildError("An excluded seed passage appeared in keyword search.")
    smoke = bm25_hits(sql, "maternity" if chunks[0]["plan"] == "health-guard-gold" else "Elite")
    if not smoke or not set(smoke).issubset(expected):
        raise IndexBuildError("BM25 failed its plan-specific smoke check.")
    return {
        "faiss_rows": index.ntotal, "bm25_rows": len(actual),
        "files": {f: file_sha(folder / f) for f in ("vectors.faiss", "rows.json", "bm25.sqlite")},
        "excluded_term_hits": 0,
    }


def build_indexes(run: Path, model_dir: Path, output: Path) -> dict:
    from .inspection_artifacts import contained_output
    output = contained_output(output)
    manifest_id, evidence = load_confirmed_evidence(run)
    chunks = chunk_passages(manifest_id, evidence)
    if output.resolve().is_relative_to(run.resolve()) or output.resolve().is_relative_to(model_dir.resolve()):
        raise IndexBuildError("Choose a new index output directory outside the approved run and model folders.")
    if output.exists():
        raise IndexBuildError("Choose a fresh output path. Existing index artifacts are preserved.")
    try:
        import faiss
        model = LocalBGE(model_dir)
    except ModuleNotFoundError as e:
        raise IndexBuildError("Install the pinned packages from requirements-indexing.txt.") from e

    vectors, counts = model.embed([f'{c["prefix"]}\n\n{c["body"]}' for c in chunks])
    for chunk, count in zip(chunks, counts, strict=True):
        chunk["embedding_tokens"] = count
    output.mkdir(parents=True, exist_ok=False)
    plan_results = {}
    for plan in PLANS:
        ordinals = [i for i, chunk in enumerate(chunks) if chunk["plan"] == plan]
        selected = [chunks[i] for i in ordinals]
        plan_vectors = vectors[ordinals]
        folder = output / plan
        folder.mkdir()
        index = faiss.IndexFlatIP(DIMENSION)
        index.add(plan_vectors)
        faiss.write_index(index, str(folder / "vectors.faiss"))
        write_json(folder / "rows.json", [
            {"chunk_id": c["chunk_id"], "source_span_id": c["source_span_id"]} for c in selected
        ])
        write_keyword_index(folder / "bm25.sqlite", selected)
        plan_results[plan] = check_plan_index(folder, selected, plan_vectors)

    write_json(output / "chunks.json", chunks)
    result = {
        "status": "verified_local_indexes_only", "source_manifest_id": manifest_id,
        "approved_inputs_sha256": SEED_INPUTS, "topic_rules": TOPIC_VERSION, "chunk_count": len(chunks),
        "chunk_strategy": "one intact eligible passage per chunk, no truncation",
        "chunks_sha256": file_sha(output / "chunks.json"), "max_observed_tokens": max(counts),
        "embedding": {"model": MODEL_NAME, "revision": MODEL_REVISION, "files_sha256": MODEL_FILES,
                      "dimension": DIMENSION, "device": "CPU", "pooling": "CLS plus L2 normalization"},
        "versions": {**{p: version(p) for p in ("faiss-cpu", "onnxruntime", "tokenizers", "numpy")},
                     "sqlite": sqlite3.sqlite_version},
        "bm25": {"columns": ["topic", "section", "clause", "body"], "weights": BM25_WEIGHTS,
                 "tokenizer": "unicode61"},
        "plans": plan_results,
    }
    # Downstream consumers can require this completion marker and the file hashes.
    write_json(output / "manifest.json", result)
    return result
