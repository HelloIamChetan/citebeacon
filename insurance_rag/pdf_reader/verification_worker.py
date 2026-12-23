"""One offline, sandboxed page reading. No paths or PDF bytes go to Vision."""
import base64
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

from ..inspection_artifacts import EXPECTED, canonical, digest
from .worker import sandboxed


def main():
    if not sandboxed() or os.environ["PATH"] != str(Path(sys.executable).parent):
        raise RuntimeError("Missing isolation")
    for kind, limit in [(resource.RLIMIT_CPU, 240), (resource.RLIMIT_FSIZE, 0),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)]:
        resource.setrlimit(kind, (limit, limit))
    import numpy
    import pymupdf as pdf
    from ..ligatures import LIGATURE_POLICY
    from .layout import MAX_PAGES, POLICY, Skip
    from .parse_worker import observe

    if (pdf.VersionBind, pdf.VersionFitz, numpy.__version__) != tuple(
            EXPECTED[k] for k in ("pymupdf", "mupdf", "numpy")):
        raise RuntimeError("Unexpected PDF tools")
    raw = sys.stdin.buffer.read(50_000_001)
    n = int(sys.argv[1])
    if not raw.startswith(b"%PDF-") or len(raw) > 50_000_000 or sys.argv[2] != "inspect":
        raise ValueError("Invalid verification request")
    with pdf.open(stream=raw, filetype="pdf") as doc:
        if doc.needs_pass or doc.is_repaired or doc.metadata.get("encryption") or not 1 <= n <= len(doc) <= MAX_PAGES:
            raise ValueError("Unsupported PDF")
        LIGATURE_POLICY["max_document_pages"] = MAX_PAGES
        sys.stdout.buffer.write(canonical(dict(count=len(doc), source=digest(raw), policy=POLICY, page=n)) + b"\n")
        sys.stdout.buffer.flush()
        try:
            page = doc[n - 1]
            if page.number != n - 1 or page.first_widget:
                return {"gap": "unsupported_page"}
            details = dict(page=n, vision=False)
            observe(page, details)
            if "image" in details:
                image = base64.b64decode(details["image"], validate=True)
                pix = pdf.Pixmap(image)
                identity = digest(image)
            else:
                scale = 2599 / max(page.rect.width, page.rect.height)
                matrix = pdf.Matrix(scale, scale)
                pix = page.get_pixmap(matrix=matrix, annots=False, alpha=False)
                for _, coords in details["excluded"]:
                    pix.set_rect((pdf.Rect(coords) * matrix).irect, (255, 255, 255))
                identity = None
            if pix.n != 3 or not 0 < max(pix.width, pix.height) <= 2600:
                return {"gap": "invalid_render"}
            result = subprocess.run(["recognize", str(pix.width), str(pix.height)],
                                    input=pix.samples, capture_output=True, timeout=35, check=True)
            return dict(image=identity, pixels=digest(pix.samples), lines=json.loads(result.stdout))
        except (Skip, ValueError, RuntimeError, OSError, subprocess.SubprocessError, pdf.mupdf.FzErrorBase):
            return {"gap": "render_or_ocr_failed"}


if __name__ == "__main__":
    sys.stdout.buffer.write(canonical(main()))
