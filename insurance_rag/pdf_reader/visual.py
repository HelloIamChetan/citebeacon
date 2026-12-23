"""Local, page-level image retrieval. Only signed previews enter the image path."""
import base64
from collections import Counter
import math
from pathlib import Path
import re
import subprocess
from threading import Lock

import numpy as np
import pymupdf as pdf

from ..inspection_artifacts import digest
from . import isolation
from .build_worker import HOME
from .library import Problem, require
from .search import key

RUNTIME = HOME / "vision"
MODEL = "ColModernVBERT/17604b47/4c604428/maxsim-v1"
MASK = "preview-2x-footer5-ad4-v1"
BUSY = Lock()
UNAVAILABLE = "Visual search unavailable. Check the offline model installation or use text search."
WINDOW = 4
FOLLOW_UP = re.compile(r"^(?:and|what about|how about)\b|\b(?:it|its|they|them|their|that|those|these|same|former|latter|above)\b", re.I)
STOP = set("""a an and are as at be both by can chart charts compare did do does each for
from graphic had has have how in is it its magazine of on or page show the their them these
include give list provide figures units values numbers please
they this those to was were what when where which who why with would""".split())


def masked(raw, page):
    require("text" in page and "skip" not in page)
    w, h, rgb = isolation.preview(raw, page["page"])
    pixels = np.frombuffer(rgb, dtype=np.uint8).reshape(h, w, 3).copy()
    pixels[math.floor(h*.95):] = 255
    for kind, box in page["excluded"]:
        if kind != "advertisement":
            continue
        # Signed preview uses 2x unless its long side reaches the 2000px cap.
        # Without the original page dimensions the capped scale is ambiguous.
        require(max(w, h) < 2000 and len(box) == 4 and all(map(math.isfinite, box)))
        x0, y0, x1, y1 = (2*x for x in box)
        require(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)
        pixels[max(0, math.floor(y0)-4):math.ceil(y1)+4,
               max(0, math.floor(x0)-4):math.ceil(x1)+4] = 255
    return w, h, pixels.tobytes()


def png(image):
    w, h, rgb = image
    return pdf.Pixmap(pdf.csRGB, w, h, rgb, False).tobytes("png")


def matrix(data):
    require(0 < len(data) <= 4096*512 and len(data) % 512 == 0, UNAVAILABLE)
    vectors = np.frombuffer(data, dtype="<f4").reshape(-1, 128)
    require(np.isfinite(vectors).all(), UNAVAILABLE)
    return vectors


def embed(proc, payload):
    proc.stdin.write(payload)
    proc.stdin.flush()
    line = proc.stdout.readline(3_000_000)
    if line == b"skip\n":
        return None
    require(line.endswith(b"\n"), UNAVAILABLE)
    return matrix(base64.b64decode(line[:-1], validate=True))


def document(proc, cache, identity, raw, page):
    path = cache / identity
    if path.is_file() and not path.is_symlink() and path.stat().st_size <= 4096*512+64:
        record = path.read_bytes()
        if record[:64] == digest(identity.encode()+record[64:]).encode():
            return matrix(record[64:])
    w, h, rgb = masked(raw, page)
    vectors = embed(proc, f"{w} {h}\n".encode()+rgb)
    if vectors is not None:
        data = vectors.tobytes()
        try:
            with path.open("xb") as out:
                out.write(digest(identity.encode()+data).encode()+data)
        except OSError:
            # Never overwrite an existing entry or require storage to search.
            pass
    return vectors


def prefer_labels(question, pages, ranked):
    """Disambiguate visually similar pages using complete, published line labels."""
    def words(s):
        return tuple(re.findall(r"\w+", s.casefold()))

    query = words(question)

    def matches(number):
        labels = {words(line) for line in pages[number-1]["text"].splitlines()}
        covered = set()
        for label in labels:
            if len(label) < 2:
                continue
            for i in range(len(query)-len(label)+1):
                if query[i:i+len(label)] == label:
                    covered.update(range(i, i+len(label)))
        return len(covered)

    # Stable ordering retains the visual rank when labels don't distinguish pages.
    return sorted(ranked[:8], key=matches, reverse=True) + ranked[8:]


def candidates(question, pages, ranked, previous=()):
    """Give each named topic a chance even when the visual top hits look alike."""
    def terms(text):
        return [w for w in re.findall(r"\w+", text.casefold()) if w not in STOP]

    topics = [part.strip(" ,.?") for part in re.split(
        r"\b(?:and|versus|vs)\b|[;?]", question, flags=re.I) if terms(part)]
    require(len(topics) <= WINDOW, "Please split this comparison into up to four topics per question.")
    documents = {n: terms(pages[n-1]["text"]) for n in ranked}
    frequency = Counter(word for row in documents.values() for word in set(row))
    priority = [n for n in previous if n in documents]
    missing, named = [], []
    for topic in topics:
        words = terms(topic)
        weights = {w: math.log1p(len(ranked)/frequency[w]) for w in words if frequency[w]}
        pairs = set(zip(words, words[1:]))

        def score(number):
            row = documents[number]
            matched = set(row).intersection(weights)
            return (sum(weights[w] for w in sorted(matched))
                    + 4*len(pairs.intersection(zip(row, row[1:]))))

        best = max(ranked, key=score)
        if score(best):
            priority.append(best)
            for line in pages[best-1]["text"].splitlines():
                label = terms(line)
                if len(label) >= 2 and any(words[i:i+len(label)] == label for i in range(len(words))):
                    named.append(best)
                    break
        else:
            missing.append(topic)
    # Avoid padding a fully resolved comparison with unrelated page images.
    limit = WINDOW
    if len(named) == len(topics) and len(set(named)) >= 2:
        limit = min(WINDOW, len(set(priority)))
    elif len(set(previous)) >= 2 and not set(named).difference(previous):
        limit = min(WINDOW, len(set(previous)))
    return list(dict.fromkeys(priority + ranked)), missing, limit


def select_images(question, raw, report, item, previous=(), prior_question=""):
    query = question if not prior_question else question + "\n" + prior_question
    ranked, failed = rank(query, raw, report, item["gen"], RUNTIME/"index")
    ordered, missing, limit = candidates(question, report["pages"], ranked, previous)
    images, refs = {}, []
    for number in ordered:
        page = report["pages"][number-1]
        try:
            image = png(masked(raw, page))
        except (isolation.WorkerError, Problem, ValueError, RuntimeError):
            failed.append(number)
            continue
        if sum(map(len, images.values())) + len(image) > 33_000_000:
            failed.append(number)
            continue
        refs.append(receipt(item, page))
        images[number] = image
        if len(images) == limit:
            break
    require(images, "No eligible page could be rendered. Try local text search.")
    info = dict(sent=list(images), matched=len(ranked), missing=missing, followup=bool(prior_question))
    return images, refs, info, failed


def rank(question, raw, report, generation, cache):
    require((RUNTIME/"env/bin/python").is_file() and (RUNTIME/"models/offline").is_dir(), UNAVAILABLE)
    require(BUSY.acquire(blocking=False), "Another visual search is running. Try again when it finishes.")
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(not cache.is_symlink() and not cache.stat().st_mode & 0o077)
        env = dict(HOME=str(RUNTIME), PATH="/usr/bin:/bin", HF_HUB_OFFLINE="1",
                   HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
                   TOKENIZERS_PARALLELISM="false")
        args = [RUNTIME/"env/bin/python", "-IB", Path(__file__).with_name("visual_model.py")]
        with subprocess.Popen(args, cwd=RUNTIME, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env=env) as proc:
            query = embed(proc, base64.b64encode(question.encode())+b"\n")
            require(query is not None, UNAVAILABLE)
            scores, failed = [], []
            for page in report["pages"]:
                if "text" not in page or "skip" in page:
                    continue
                number = page["page"]
                identity = key([MODEL, MASK, report["source"], generation, number, page["sha"]])
                try:
                    vectors = document(proc, cache, identity, raw, page)
                except (isolation.WorkerError, Problem):
                    vectors = None
                if vectors is None:
                    failed.append(number)
                    continue
                # ColBERT late interaction: best page patch per question token.
                score = float((query @ vectors.T).max(axis=1).sum())
                scores.append((score, number))
        require(scores, "No visual matches available. Try text search or check the page previews.")
        ranked = [n for _, n in sorted(scores, reverse=True)]
        return prefer_labels(question, report["pages"], ranked), failed
    except (OSError, RuntimeError) as exc:
        raise Problem(UNAVAILABLE) from exc
    finally:
        BUSY.release()


def receipt(item, page):
    require("text" in page and "skip" not in page)
    return dict(visual=MASK, cid=item["cid"], doc=item["id"], gen=item["gen"],
                source=item["source"], page=page["page"], sha=page["sha"])


def seal(secret, request, image):
    """An image ask is valid only for the exact preview issued by this process."""
    import hmac
    from ..inspection_artifacts import canonical
    fields = {k: v for k, v in request.items() if k != "proof"}
    w, h, rgb = image
    return hmac.digest(secret, canonical([fields, MASK, w, h, digest(rgb)]), "sha256").hex()
