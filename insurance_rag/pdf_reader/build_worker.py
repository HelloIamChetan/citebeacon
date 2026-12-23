"""Build an immutable, local App Sandbox bundle from the pinned Mac tools."""

import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from ..inspection_artifacts import ROOT, EXPECTED, file_digest

HOME = ROOT / "outputs/pdf-reader"
IDENTIFIER = "local.insurance-rag.PDFWorker"
MODULES = (
    "__init__",
    "page_inspection",
    "inspection_artifacts",
    "render_visibility",
    "ligatures",
    "ocr",
    "decorative_assets",
    "extractor_layout",
)
SANDBOX = {"com.apple.security.app-sandbox": True}
INHERIT = {**SANDBOX, "com.apple.security.inherit": True}


def system_build():
    return subprocess.check_output(["/usr/bin/sw_vers", "-buildVersion"], text=True, timeout=5).strip()


def receipt_name(parser, verify, financial=False):
    if financial:
        return "financial-worker.json"
    if verify:
        return "verification-worker.json"
    return "parser-worker.json" if parser else "worker.json"


def sources(parser=False, verify=False, financial=False):
    base = ROOT / "insurance_rag"
    extra = (
        [base / "pdf_reader/parse_worker.py", base / "pdf_reader/figure_observations.py"] if parser else []
    )
    if financial:
        extra.extend(base / "pdf_reader" / name for name in ("financial_worker.py", "WordBoxes.swift"))
    elif verify:
        extra.append(base / "pdf_reader/verification_worker.py")
    return (
        extra
        + [base / f"{m}.py" for m in MODULES]
        + [
            base / "pdf_reader" / f"{m}.py"
            for m in ("__init__", "worker", "layout", "magazine", "recognition")
        ]
        + ([] if financial or (parser and not verify) else [base / "pdf_reader/Recognize.swift"])
    )


def sign(path, entitlement=None):
    args = []
    if entitlement:
        args = ["--entitlements", entitlement]
    subprocess.run(
        ["/usr/bin/codesign", "--force", "-s", "-", *args, path], check=True, stderr=subprocess.PIPE
    )


def bundle_poppler(binary, library):
    """Resolve Homebrew install names inside the helper, including transitive dependencies."""
    pending = {binary: Path("/opt/homebrew/bin/pdftotext").resolve()}
    done = {}
    while pending:
        target, source = pending.popitem()
        if target in done:
            if done[target] != source:
                raise ValueError("Conflicting library names")
            continue
        done[target] = source
        shutil.copyfile(source, target)
        target.chmod(0o700)
        deps = subprocess.check_output(["/usr/bin/otool", "-L", source], text=True)
        changes = []
        for line in deps.splitlines()[1:]:
            name = line.strip().split(" (compatibility")[0]
            if name.startswith(("/usr/lib/", "/System/")):
                continue
            dep = Path(
                name.replace("@rpath/", "/opt/homebrew/lib/").replace(
                    "@loader_path/", str(source.parent) + "/"
                )
            ).resolve(strict=True)
            if dep == source:
                continue
            if not dep.is_relative_to("/opt/homebrew"):
                raise ValueError("Unexpected Poppler dependency")
            pending[library / dep.name] = dep
            prefix = "@executable_path/../Resources/" if target == binary else "@loader_path/"
            changes.extend(["-change", name, prefix + dep.name])
        if changes:
            subprocess.run(
                ["/usr/bin/install_name_tool", *changes, target], check=True, stderr=subprocess.PIPE
            )
        if target != binary:
            sign(target)


def versions(parser):
    return {k: v for k, v in EXPECTED.items() if not parser or k in ("pymupdf", "mupdf", "numpy")}


def build(*, parser=False, verify=False, financial=False):
    verify = verify or financial
    parser = parser or verify
    if sys.platform != "darwin" or sys.prefix == sys.base_prefix:
        raise RuntimeError("Use the project Mac virtual environment.")
    HOME.mkdir(mode=0o700, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=HOME))
    app = stage / "Reader.app"
    contents = app / "Contents"
    bin_dir = contents / "MacOS"
    resources = contents / "Resources"
    bin_dir.mkdir(parents=True)
    resources.mkdir()
    (contents / "Info.plist").write_bytes(
        plistlib.dumps(
            dict(
                CFBundleIdentifier=IDENTIFIER,
                CFBundleExecutable="reader",
                CFBundlePackageType="APPL",
                CFBundleVersion="1",
            )
        )
    )
    for name, entitlement in (("worker", SANDBOX), ("child", INHERIT)):
        (stage / name).write_bytes(plistlib.dumps(entitlement))
    shutil.copy(sys.executable, bin_dir / "reader")
    lib = resources / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    ignore = shutil.ignore_patterns(
        "__pycache__", "test", "tests", "site-packages", "ensurepip", "mupdf-devel", "*.pyc"
    )
    shutil.copytree(sysconfig.get_path("stdlib"), lib, ignore=ignore)
    for name in ("pymupdf", "numpy"):
        shutil.copytree(Path(sysconfig.get_path("purelib")) / name, lib / name, ignore=ignore)
    for source in sources(parser, verify, financial):
        target = lib / source.relative_to(ROOT)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target)
    if not parser:
        bundle_poppler(bin_dir / "pdftotext", resources)
        sign(bin_dir / "pdftotext", stage / "child")
    if not parser or verify:
        subprocess.run(
            [
                "/usr/bin/swiftc",
                "-module-cache-path",
                HOME / "swift-cache",
                ROOT / "insurance_rag/pdf_reader" / ("WordBoxes.swift" if financial else "Recognize.swift"),
                "-o",
                bin_dir / "recognize",
            ],
            check=True,
        )
        sign(bin_dir / "recognize", stage / "child")
    sign(app, stage / "worker")
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app], check=True)
    receipt = {
        "build": stage.name,
        "tools": versions(parser),
        "os": system_build(),
        "seal": file_digest(contents / "_CodeSignature/CodeResources"),
        "executables": {p.name: file_digest(p) for p in bin_dir.iterdir()},
        "sources": {str(p.relative_to(ROOT)): file_digest(p) for p in sources(parser, verify, financial)},
    }
    manifest = stage / "manifest.json"
    manifest.write_text(json.dumps(receipt, sort_keys=True))
    os.replace(manifest, HOME / receipt_name(parser, verify, financial))
    print("Built", app)


if __name__ == "__main__":
    build(parser=sys.argv[1:] == ["--parser"], verify=sys.argv[1:] == ["--verify"],
          financial=sys.argv[1:] == ["--financial"])
