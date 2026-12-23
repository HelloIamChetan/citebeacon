"""Inspection producer identity, contained fresh outputs and durable JSON artifacts."""
from __future__ import annotations

import ast
import hashlib
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'hidden-text-ocr-2'
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PRODUCERS = ('__init__', 'page_inspection', 'render_visibility', 'inspection_artifacts', 'ocr')
EXPECTED = {'pymupdf': '2.1', 'mupdf': '1.28.6', 'poppler': '26.07.0', 'numpy': '2.5.5'}


class InspectionError(ValueError):
    """Inspection cannot establish a complete result."""


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_digest(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def producer_identity() -> dict:
    pending, files = list(PRODUCERS), {}
    while pending:
        name = pending.pop()
        if name in files:
            continue
        module = importlib.import_module('insurance_rag' if name=='__init__' else 'insurance_rag.'+name)
        path = Path(module.__file__).resolve()
        expected = ROOT / 'insurance_rag' / (name.replace('.', '/') + '.py')
        if path != expected.resolve():
            raise InspectionError('Producer loaded outside the reviewed package: ' + name)
        source = path.read_bytes()
        if getattr(module,'LOADED_SOURCE_SHA256',None) != digest(source):
            raise InspectionError('Producer changed since import: '+name)
        files[name] = digest(source)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import) and any(a.name.startswith('insurance_rag') for a in node.names):
                raise InspectionError('Use explicit relative producer imports: '+name)
            if isinstance(node, ast.ImportFrom) and not node.level and (node.module or '').startswith('insurance_rag'):
                raise InspectionError('Use explicit relative producer imports: '+name)
            if isinstance(node,ast.Call) and ((isinstance(node.func,ast.Name) and node.func.id=='__import__') or
                    (isinstance(node.func,ast.Attribute) and node.func.attr=='import_module' and name!='inspection_artifacts')):
                raise InspectionError('Unsupported dynamic producer import: '+name)
            if isinstance(node, ast.ImportFrom) and node.level:
                if node.level != 1 or not node.module or node.module in {
                    'ingest', 'indexing', 'retrieval', 'answers', 'comparison', 'safety_gate', 'approvals'}:
                    raise InspectionError('Unsupported producer dependency in ' + name)
                pending.append(node.module)
    return {'files': dict(sorted(files.items())), 'sha256': digest(canonical(files))}


def tool_identity() -> dict:
    import shutil
    import pymupdf
    import numpy
    exe = shutil.which('pdftotext')
    if not exe:
        raise InspectionError('Install the pinned Poppler 26.07.0 before inspection; no automatic download.')
    proc = subprocess.run([exe, '-v'], capture_output=True, timeout=5, check=True)
    import re
    match = re.search(rb'pdftotext version (\S+)', proc.stdout + proc.stderr)
    actual = {'pymupdf': version('PyMuPDF'), 'mupdf': pymupdf.VersionFitz,
              'poppler': match.group(1).decode() if match else 'unknown', 'numpy': numpy.__version__}
    if actual != EXPECTED:
        raise InspectionError(f'Untested inspection tools {actual}; expected {EXPECTED}.')
    binaries = {'python': file_digest(Path(sys.executable).resolve()), 'pdftotext': file_digest(Path(exe).resolve())}
    # Bind loaded native backend plus its Python interface and NumPy arithmetic extension.
    import numpy._core._multiarray_umath as arithmetic
    for name, module in [('mupdf_native', pymupdf.mupdf._mupdf), ('pymupdf', pymupdf),
                         ('mupdf_binding', pymupdf.mupdf), ('numpy_native', arithmetic)]:
        binaries[name] = file_digest(Path(module.__file__).resolve())
    return {'versions': actual, 'binaries': binaries}


def contained_output(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT) or resolved == ROOT or resolved.is_relative_to(ROOT / 'input'):
        raise InspectionError('Choose a fresh output under the project root, outside input/.')
    return resolved


def write_bytes(path: Path, raw: bytes):
    with path.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def write_json(path: Path, value):
    write_bytes(path, canonical(value) + b'\n')


def finish(run: Path, manifest: dict):
    hashes = {}
    for path in sorted(run.rglob('*')):
        if not path.resolve().is_relative_to(run.resolve()):
            raise InspectionError('Artifact escaped its fresh run directory.')
        if path.is_file():
            descriptor = os.open(path,os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            hashes[path.relative_to(run).as_posix()] = file_digest(path)
    for directory in sorted((p for p in run.rglob('*') if p.is_dir()),reverse=True):
        descriptor = os.open(directory,os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    value = dict(manifest, artifacts=hashes, completion='complete')
    temporary = run / 'manifest.pending.json'
    write_json(temporary, value)
    os.rename(temporary, run / 'manifest.json')
    for path in (run, run.parent):
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return value
