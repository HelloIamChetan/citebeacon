"""Private native Qdrant service, immutable span inventories and hybrid lookup."""
from collections import defaultdict
import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import time
import uuid

import numpy as np

from .. import learning_embeddings as le
from ..chunking import CHUNKER, chunk_text, verify_coverage
from ..inspection_artifacts import ROOT, canonical, digest, file_digest
from ..learning_backends.onnx_token_encoder_3 import ContextError
from .layout import skipped
from .isolation import corroborate


def key(value):
    return digest(canonical(value))


class Search:
    def __init__(self, folder):
        recipe = le.load_recipe(ROOT / "config/learning-embeddings/bge-small.v3.recipe.json")
        # Batch independent fragments in the reader only. Bind the actual
        # runtime to this collection, leaving the shared pilot recipe intact.
        recipe["runtime"]["batch_size"] = 16
        self.recipe = le.recipe_hash(recipe)
        self.encoder = le.encoder(recipe)
        self.path = "/collections/reader_" + self.recipe
        binary = ROOT / "tools/qdrant-native/v1.20.2/qdrant"
        if file_digest(binary) != "09cde9dd08ebd4d738e93f332c9d1c54c2a6800924d2eeb1be8f23042293c6c4":
            raise ValueError("Check the local Qdrant installation.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.secret = secrets.token_hex(32)
        cfg = folder / "reader.yaml"
        cfg.write_bytes(canonical({
            "telemetry_disabled": True, "log_level": "ERROR",
            "service": {"host": "127.0.0.1", "http_port": self.port, "grpc_port": None,
                        "enable_cors": False, "enable_static_content": False},
            "cluster": {"enabled": False},
            "storage": {"storage_path": str(folder / "vectors"),
                        "snapshots_path": str(folder / "snapshots")}}))
        self.proc = subprocess.Popen([binary, "--config-path", cfg, "--disable-telemetry"],
                                     env={"QDRANT__SERVICE__API_KEY": self.secret,
                                          "QDRANT__SERVICE__HOST": "127.0.0.1",
                                          "TMPDIR": str(folder), "PATH": "/usr/bin:/bin"},
                                     stdin=subprocess.DEVNULL, cwd=folder,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(80):
                try:
                    listing = self.api("GET", "/collections")
                    break
                except ConnectionRefusedError:
                    time.sleep(.1)
            else:
                raise RuntimeError("Local search service did not start.")
            if not any("/collections/" + x["name"] == self.path for x in listing["collections"]):
                self.api("PUT", self.path, {"vectors": {"size": 384, "distance": "Dot"}})
        except Exception:
            self.close()
            raise

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=10)

    def api(self, method, path, data=None):
        if self.proc.poll() is not None:
            raise RuntimeError("Restart local search.")
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            connection.request(method, path, canonical(data) if data else None,
                               {"Content-Type": "application/json", "api-key": self.secret})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Local search failed ({response.status}).")
            return json.loads(response.read())["result"]
        finally:
            connection.close()

    def split(self, text, start, end):
        try:
            self.encoder.encode(text[start:end])
            yield start, end
        except ContextError:
            gaps = [m.end() for m in re.compile(r"\s+").finditer(text, start, end)
                    if m.end() < end]
            if not gaps:
                raise ValueError("Indivisible passage exceeds encoder limit.")
            mid = min(gaps, key=lambda n: abs(n-(start+end)/2))
            yield from self.split(text, start, mid)
            yield from self.split(text, mid, end)

    def stage(self, cid, doc, generation, report):
        # Finish page preflight before binding spans to the final extraction.
        prepared = []
        for i, page in enumerate(report["pages"]):
            if "skip" in page:
                continue
            text = page["text"]
            try:
                ranges = []
                for region, (start, end) in enumerate(page["regions"]):
                    fragment = text[start:end]
                    chunks = chunk_text(fragment)
                    verify_coverage(fragment, chunks)
                    ranges.extend((a, b, chunk.section, region) for chunk in chunks
                                  for a, b in self.split(text, start+chunk.start, start+chunk.end))
            except ValueError:
                report["pages"][i] = skipped(page["page"], "Unsupported text for indexing")
                continue
            prepared.append((page, ranges))
        corroborate(report["pages"], preflight=True)
        extraction = key(report)
        spans = []
        for p, ranges in prepared:
            if "skip" in report["pages"][p["page"]-1]:
                continue
            independent = bool(p.get("magazine") or p["excluded"] or len(p["regions"]) > 1)
            for a, b, section, region in ranges:
                value = p["text"][a:b]
                identity = [cid, doc, generation, p["page"], a, b, p["sha"]]
                spans.append(dict(id=str(uuid.UUID(key(identity)[:32])), cid=cid, doc=doc,
                                  gen=generation, source=report["source"], page=p["page"],
                                  sha=p["sha"], start=a, end=b, text=value, quote=key(value),
                                  section=section, extraction=extraction, chunker=CHUNKER,
                                  independent=independent, region=region, ocr=p.get("ocr", False)))
        if not spans:
            return []
        for i, span in enumerate(spans):
            for field, j in (("prev", i-1), ("next", i+1)):
                if not 0 <= j < len(spans):
                    continue
                peer = spans[j]
                same = peer["page"] == span["page"] and peer["region"] == span["region"]
                adjacent = (abs(peer["page"] - span["page"]) == 1
                            and not (span["independent"] or peer["independent"]))
                if same or adjacent:
                    span[field] = spans[j]["id"]
        for offset in range(0, len(spans), 64):
            part = spans[offset:offset+64]
            vectors = self.encoder.embed([s["text"] for s in part])[0]
            points = []
            for span, vector in zip(part, vectors, strict=True):
                span["vector"] = digest(vector.astype("<f4").tobytes())
                points.append(dict(id=span["id"], vector=vector.tolist(), payload=payload(span)))
            self.api("PUT", self.path + "/points?wait=true", {"points": points})
        self.verify(spans)
        return spans

    def verify(self, spans):
        expected = {s["id"]: s for s in spans}
        after = None
        while True:
            request = {"filter": scope_filter([spans[0]]), "limit": 64,
                       "with_payload": True, "with_vector": True}
            if after:
                request["offset"] = after
            result = self.api("POST", self.path + "/points/scroll", request)
            for point in result["points"]:
                verify_point(expected.pop(point["id"]), point)
            after = result["next_page_offset"]
            if after is None:
                break
        if expected:
            raise ValueError("Missing vectors")

    def lookup(self, db, groups, query, separate, context=""):
        vector = self.encoder.embed([query + " " + context], "query")[0][0].tolist()
        stop = set("a an and are at both by do does for from how in is it of on or the to when "
                   "what where which who will with first second third site sites issue issues".split())
        terms = [t for t in dict.fromkeys(re.findall(r"\w+", query.lower())) if t not in stop][:60]
        days = set(terms) & set("monday tuesday wednesday thursday friday saturday sunday".split())
        match = " OR ".join(f'"{word}"' for word in terms)
        batches = [[g] for g in groups] if separate else [groups]
        hits = []
        for batch in batches:
            inventory = {s["id"]: s for g in batch for s in g}
            ids = [g[0]["gen"] for g in batch]
            rows = db.execute(f"""SELECT id,text FROM passages WHERE passages MATCH ?
                AND gen IN ({','.join('?' for _ in ids)}) ORDER BY rank,id LIMIT 12""",
                              (match, *ids)).fetchall() if match else []
            ranks = defaultdict(float)
            for rank, (ident, text) in enumerate(rows):
                if days.intersection(re.findall(r"\w+", text.lower())):
                    ranks[ident] += .1
                if inventory[ident]["text"] != text:
                    raise ValueError("Changed keyword evidence")
                ranks[ident] += 1/(10+rank)
            results = self.api("POST", self.path + "/points/query", {
                "query": vector, "filter": scope_filter([g[0] for g in batch]),
                "with_payload": True, "with_vector": True, "limit": 12})["points"]
            for rank, point in enumerate(results):
                ident = point["id"]
                verify_point(inventory[ident], point)
                if point["score"] >= .42:
                    ranks[ident] += 1/(10+rank)
            # Prefer the current question over the (usually broader) antecedent.
            # Anchor explicit dates and keep semantic fallback for paraphrases.
            ordered = sorted(ranks, key=lambda i: (-ranks[i], i))
            exact = {ident for ident, _ in rows}
            anchors = {ident for ident, text in rows
                       if days.intersection(re.findall(r"\w+", text.lower()))}
            if anchors or exact:
                allowed = anchors or exact
                ordered = [i for i in ordered if i in allowed]
            else:
                ordered = ordered[:1]
            hits.append([inventory[i] for i in ordered[:5]])
        return hits


def payload(span):
    return {k: span[k] for k in ("cid", "doc", "gen", "quote", "vector")}


def scope_filter(spans):
    return {"should": [{"must": [{"key": k, "match": {"value": s[k]}}
                                 for k in ("cid", "doc", "gen")]} for s in spans]}


def verify_point(span, point):
    if (point["payload"] != payload(span)
            or digest(np.asarray(point["vector"], dtype="<f4").tobytes()) != span["vector"]):
        raise ValueError("Changed semantic evidence")
