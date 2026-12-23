"""Fail-closed boundary for PDF inspection and raw RGB page previews."""

import json
import math
import os
import plistlib
import re
import selectors
import signal
import struct
import subprocess
import sys
import time

from ..inspection_artifacts import ROOT, canonical, digest, file_digest
from .build_worker import HOME, SANDBOX, INHERIT, receipt_name, sources, system_build, versions
from .layout import CRASH, MAX_PAGES, POLICY, RESOURCE, RETRYABLE, TIMEOUT, skipped

MAX_BYTES = 50_000_000
REASONS = {
    "invalid": "Choose a readable PDF.",
    "encrypted": "Choose a copy without encryption.",
    "unsupported": "Choose an intact PDF with 1 to 4,096 pages.",
}


class WorkerError(ValueError):
    pass


def bundle(*, parser=False, verify=False, financial=False):
    verify = verify or financial
    parser = parser or verify
    try:
        receipt = json.loads((HOME / receipt_name(parser, verify, financial)).read_bytes())
        if (
            sys.platform != "darwin"
            or not re.fullmatch(r"tmp\w+", receipt["build"])
            or receipt["os"] != system_build()
            or receipt["tools"] != versions(parser)
            or receipt["sources"] != {str(p.relative_to(ROOT)): file_digest(p) for p in sources(parser, verify, financial)}
        ):
            raise ValueError
        app = HOME / receipt["build"] / "Reader.app"
        contents = app / "Contents"
        binaries = contents / "MacOS"
        subprocess.run(
            ["/usr/bin/codesign", "--verify", "--deep", "--strict", app],
            check=True,
            capture_output=True,
            timeout=15,
        )
        if receipt["seal"] != file_digest(contents / "_CodeSignature/CodeResources"):
            raise ValueError
        programs = [("reader", SANDBOX)]
        if not parser:
            programs.extend([("pdftotext", INHERIT), ("recognize", INHERIT)])
        if verify:
            programs.append(("recognize", INHERIT))
        if parser and set(receipt["executables"]) != {name for name, _ in programs}:
            raise ValueError
        for name, required in programs:
            target = binaries / name
            entitlements = subprocess.check_output(
                ["/usr/bin/codesign", "-d", "--xml", "--entitlements", "-", target],
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            if (
                plistlib.loads(entitlements) != required
                or file_digest(target) != receipt["executables"][name]
            ):
                raise ValueError
        return contents, digest(canonical(receipt))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
        plistlib.InvalidFileException,
    ) as exc:
        raise WorkerError("PDF processing disabled. Rebuild the signed helper.") from exc


class PageFailure(Exception):
    """Only raised after confirming which page the isolated worker started."""


def run(raw: bytes, page: int = 0, *, manifest=None, expected_worker=None, parser=False, verify=False, financial=False) -> tuple[bytes, str]:
    if not 0 < len(raw) <= MAX_BYTES or not 0 <= page <= MAX_PAGES:
        raise WorkerError("Check file size and page number.")
    if financial:
        contents, identity = bundle(financial=True)
    else:
        contents, identity = bundle(verify=True) if verify else (bundle(parser=True) if parser else bundle())
    if expected_worker is not None and expected_worker != identity:
        raise WorkerError("PDF helper changed during import. Restart and retry.")
    marker = canonical(dict(manifest, page=page)) + b"\n" if manifest else None
    binaries = contents / "MacOS"
    env = {"PATH": str(binaries), "PYTHONHOME": str(contents / "Resources")}
    command = [
        binaries / "reader",
        "-B",
        "-s",
        "-S",
        "-P",
        "-m",
        "insurance_rag.pdf_reader." + ("financial_worker" if financial else "verification_worker" if verify else "parse_worker" if parser else "worker"),
        str(page),
        "inspect" if marker else "preview",
    ]
    with (
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=binaries,
            start_new_session=True,
        ) as proc,
        selectors.DefaultSelector() as selector,
    ):
        deadline = time.monotonic() + (75 if marker else 300)
        check = 0
        data = memoryview(raw)
        output = bytearray()

        def fail(reason):
            if marker and output.startswith(marker):
                raise PageFailure(reason)
            raise WorkerError("Isolated PDF processing failed. Check the helper or try a readable copy.")

        try:
            selector.register(proc.stdin, selectors.EVENT_WRITE)
            selector.register(proc.stdout, selectors.EVENT_READ)
            while selector.get_map():
                now = time.monotonic()
                if now > deadline:
                    fail(TIMEOUT)
                if now >= check:
                    # Darwin does not enforce RLIMIT_RSS. Include Poppler in the limit.
                    rows = subprocess.check_output(
                        ["/bin/ps", "-ax", "-o", "pgid=,rss="], text=True, timeout=3
                    )
                    if (
                        sum(
                            int(rss)
                            for group, rss in map(str.split, rows.splitlines())
                            if int(group) == proc.pid
                        )
                        > 1024 * 1024
                    ):
                        fail(RESOURCE)
                    check = now + 0.15
                for key, _ in selector.select(0.1):
                    if key.fileobj == proc.stdin:
                        try:
                            data = data[os.write(key.fd, data[:4096]) :]
                        except BrokenPipeError:
                            data = data[:0]
                        if not data:
                            selector.unregister(proc.stdin)
                            proc.stdin.close()
                    else:
                        block = os.read(key.fd, 65536)
                        if not block:
                            selector.unregister(proc.stdout)
                        output.extend(block)
                        if len(output) > (1_000_000 if marker else 16_000_000):
                            fail(RESOURCE)
            try:
                rc = proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                fail(TIMEOUT)
            if rc:
                if rc < 0:
                    fail(CRASH)
                raise WorkerError("PDF helper error. Check the local installation and retry.")
            if marker:
                if not output.startswith(marker):
                    raise WorkerError("PDF page identity changed. Recheck the helper.")
                output = output[len(marker) :]
        finally:
            if proc.returncode != 0:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    return bytes(output), identity


def validate(page, n):
    if page["page"] != n or len(page["excluded"]) > 33000:
        raise ValueError
    for kind, box in page["excluded"]:
        if (
            kind not in ("outside", "image", "advertisement", "line")
            or len(box) != 4
            or not all(map(math.isfinite, box))
        ):
            raise ValueError
    if "skip" in page:
        if (
            set(page) != {"page", "excluded", "skip"}
            or not page["skip"].isprintable()
            or not 1 <= len(page["skip"]) <= 120
        ):
            raise ValueError
        return
    text, regions = page["text"], page["regions"]
    magazine = page.get("magazine", False)
    identity = [text, regions, page["excluded"], magazine, page.get("ocr", False)]
    if "title" in page:
        if (
            not page.get("ocr")
            or len(page["title"]) != len(text.split("\n"))
            or any(len(b) != 4 or not all(map(math.isfinite, b)) for b in page["title"])
        ):
            raise ValueError
        identity.append(page["title"])
    if (
        set(page) - {"magazine", "ocr", "title"} != {"page", "text", "regions", "sha", "excluded"}
        or type(magazine) is not bool
        or ("ocr" in page and (page["ocr"] is not True or not magazine))
        or not 1 <= len(text) <= 120000
        or not 1 <= len(regions) <= (2000 if magazine else 3)
        or not text.replace("\n", " ").isprintable()
        or digest(canonical(identity)) != page["sha"]
    ):
        raise ValueError
    cursor = 0
    for start, end in regions:
        if start != cursor or not start < end <= len(text) or text[end : end + 1] not in ("", "\n"):
            raise ValueError
        cursor = end + 1
    if cursor != len(text) + 1:
        raise ValueError


def inspect(raw: bytes, previous=None) -> dict:
    data, identity = run(raw)
    try:
        manifest = json.loads(data)
        if "error" in manifest:
            return {"error": manifest["error"], "reason": REASONS[manifest["error"]]}
        count = manifest["count"]
        if (
            type(count) is not int
            or not 1 <= count <= MAX_PAGES
            or manifest != dict(count=count, source=digest(raw), policy=POLICY)
        ):
            raise ValueError
        cached = {}
        if (
            previous
            and previous["source"] == manifest["source"]
            and previous["worker"] == identity
            and previous["policy"] == POLICY
            and len(previous["pages"]) == count
        ):
            for n, page in enumerate(previous["pages"], 1):
                validate(page, n)
                if page.get("skip") not in RETRYABLE:
                    cached[n] = page
        pages = []
        for n in range(1, count + 1):
            if n in cached:
                page = cached[n]
            else:
                try:
                    data, _ = run(raw, n, manifest=manifest, expected_worker=identity)
                    page = json.loads(data)
                    validate(page, n)
                except PageFailure as exc:
                    page = skipped(n, str(exc))
            pages.append(page)
        corroborate(pages)
        return dict(manifest, pages=pages, worker=identity)
    except WorkerError:
        raise
    except (AttributeError, KeyError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise WorkerError("Invalid inspection result. Recheck the PDF helper.") from exc


def preview(raw: bytes, page: int):
    if page > 0:
        data, _ = run(raw, page)
        if len(data) >= 8:
            w, h = struct.unpack(">II", data[:8])
            if 0 < w <= 2001 and 0 < h <= 2001 and len(data) == 8 + 3 * w * h:
                return w, h, data[8:]
    raise WorkerError("Page preview unavailable.")


def title_words(text):
    return [
        word
        for word in re.findall("[a-z]{4,}", text.casefold())
        if word not in {"that", "this", "with", "from", "into", "what", "your", "have", "will"}
    ]


def corroborate(pages, *, preflight=False):
    """Only corroborated title observations can survive into an index generation."""
    titles = set()
    for page in pages:
        if "title" in page or "text" not in page:
            continue
        header = re.search(r"(?im)^ *[| ]*cover story[| ]*$", page["text"])
        if header:
            words = title_words(" ".join(page["text"][header.end() :].split()[:30]))
            titles.update(zip(words, words[1:], words[2:]))
    for i, p in enumerate(pages):
        if "title" not in p:
            continue
        rows = p["text"].split("\n")
        indexed = [(word, j) for j, line in enumerate(rows) for word in title_words(line)]
        keep = set()
        for j in range(len(indexed) - 2):
            triple = indexed[j : j + 3]
            if tuple(w for w, _ in triple) in titles:
                keep.update(k for _, k in triple)
        # After tokenizer preflight, offsets have been fixed. Withdraw
        # the entire candidate if any supporting line is no longer valid.
        if not keep or (preflight and len(keep) != len(rows)):
            pages[i] = skipped(p["page"], "Image title not confirmed in the cover story")
            continue
        text, regions, boxes = "", [], []
        for n, (line, box) in enumerate(zip(rows, p["title"], strict=True)):
            if n not in keep:
                p["excluded"].append(["line", box])
                continue
            start = len(text) + bool(text)
            text += ("\n" if text else "") + line
            regions.append([start, len(text)])
            boxes.append(box)
        p.update(
            text=text,
            regions=regions,
            title=boxes,
            sha=digest(canonical([text, regions, p["excluded"], True, True, boxes])),
        )
        validate(p, i + 1)
