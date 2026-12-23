"""Signed helper entry point. Never run from the web process."""
import ctypes
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
from xml.etree.ElementTree import ParseError

from ..inspection_artifacts import EXPECTED, canonical, digest


def sandboxed():
    # Check the running process as well as the parent's static signature check.
    lib = ctypes.CDLL("/usr/lib/libsandbox.dylib")
    return (lib.sandbox_check(os.getpid(), None, 0) == 1
            and lib.sandbox_check(os.getpid(), b"network-outbound", 0) == 1
            and lib.sandbox_check(os.getpid(), b"file-read-data", 1,
                                  b"/Users/Shared/pdf-reader-probe") == 1)


def main():
    if not sandboxed():
        raise RuntimeError("Missing isolation")
    for kind, limit in [(resource.RLIMIT_CPU, 240), (resource.RLIMIT_FSIZE, 0),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)]:
        resource.setrlimit(kind, (limit, limit))
    import numpy
    import pymupdf as pdf
    from ..ligatures import LIGATURE_POLICY
    from ..render_visibility import AnalysisIncomplete
    from .layout import inspect_page, skipped, Unsafe, POLICY, MAX_PAGES, RESOURCE, TIMEOUT
    version = subprocess.run(["pdftotext", "-v"], capture_output=True, check=True).stderr
    if (os.environ["PATH"] != str(Path(sys.executable).parent)
            or pdf.VersionBind != EXPECTED["pymupdf"] or pdf.VersionFitz != EXPECTED["mupdf"]
            or numpy.__version__ != EXPECTED["numpy"]
            or version.splitlines()[0].decode() != "pdftotext version " + EXPECTED["poppler"]):
        raise RuntimeError("Unexpected PDF tools")
    raw = sys.stdin.buffer.read(50_000_001)
    if not raw.startswith(b"%PDF-") or len(raw) > 50_000_000:
        return canonical({"error": "invalid"})
    try:
        opened = pdf.open(stream=raw, filetype="pdf")
    except (ValueError, RuntimeError, pdf.mupdf.FzErrorBase):
        return canonical({"error": "invalid"})
    with opened as doc:
        if doc.needs_pass or doc.metadata.get("encryption"):
            return canonical({"error": "encrypted"})
        count = len(doc)
        if doc.is_repaired or not 1 <= count <= MAX_PAGES:
            return canonical({"error": "unsupported"})
        number = int(sys.argv[1])
        manifest = dict(count=count, source=digest(raw), policy=POLICY)
        if number == 0:
            return canonical(manifest)
        if not 1 <= number <= count:
            raise ValueError("Invalid page")
        if sys.argv[2] == "preview":
            page = doc[number - 1]
            scale = min(2, 2000 / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), alpha=False)
            return struct.pack(">II", pix.width, pix.height) + pix.samples
        if sys.argv[2] != "inspect":
            raise ValueError("Invalid inspection request")
        # This process serves just one reader page. Keep the seed policy in
        # other processes and the inventory, shape and time budgets intact.
        LIGATURE_POLICY["max_document_pages"] = MAX_PAGES
        # A process failure before this point is not attributable to one page.
        sys.stdout.buffer.write(canonical(dict(manifest, page=number)) + b"\n")
        sys.stdout.buffer.flush()
        try:
            page = doc.load_page(number - 1)
            if page.number != number - 1:
                raise RuntimeError("Unexpected page")
            from .recognition import recover
            try:
                outcome = inspect_page(raw, page)
            except Unsafe:
                outcome = skipped(number, "Hidden text or visibility could not be verified")
                outcome = recover(page, outcome)
            else:
                if outcome.get("skip") in ("No supported text", "No verified article text",
                                           "Image and text cannot be separated"):
                    outcome = recover(page, outcome)
        except (subprocess.TimeoutExpired, TimeoutError):
            outcome = skipped(number, TIMEOUT)
        except (MemoryError, pdf.mupdf.FzErrorLimit):
            outcome = skipped(number, RESOURCE)
        except AnalysisIncomplete as error:
            code = str(error)
            reason = TIMEOUT if "time_budget" in code else RESOURCE if "budget" in code else "Incomplete visibility check"
            outcome = skipped(number, reason)
        except (ValueError, RuntimeError, LookupError, ArithmeticError, pdf.mupdf.FzErrorBase,
                ParseError, subprocess.CalledProcessError):
            outcome = skipped(number, "Page could not be read or checked")
        return canonical(outcome)


if __name__ == "__main__":
    sys.stdout.buffer.write(main())
