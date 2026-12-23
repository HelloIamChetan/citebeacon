"""Local OCR candidates only: exact dependency pins and bounded subprocess execution."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import shutil
import subprocess

from .inspection_artifacts import InspectionError, contained_output, file_digest


LOADED_SOURCE_SHA256 = file_digest(Path(__file__))


@dataclass(frozen=True)
class OCRConfig:
    executable: str
    executable_sha256: str
    version: str
    model: str
    model_sha256: str
    family: str


def parse_tsv(raw: str, width: int, height: int) -> list[dict]:
    words = []
    fields = {'level', 'left', 'top', 'width', 'height', 'conf', 'text'}
    reader = csv.DictReader(io.StringIO(raw), delimiter='\t')
    if not fields.issubset(reader.fieldnames or ()):
        raise InspectionError('Malformed OCR TSV header.')
    for row in reader:
        if int(row['level']) != 5:
            continue
        confidence = float(row['conf'])
        x, y, w, h = [int(row[k]) for k in ('left', 'top', 'width', 'height')]
        if (not math.isfinite(confidence) or not 0 <= confidence <= 100 or min(x, y) < 0
                or min(w, h) <= 0 or x+w > width or y+h > height):
            raise InspectionError('Invalid OCR confidence or word geometry.')
        if row['text'].strip():
            words.append({'text': row['text'], 'bbox_pixels': [x,y,x+w,y+h], 'confidence': confidence})
    if not words:
        raise InspectionError('OCR produced no valid words.')
    return words


def run_ocr(image: Path, output: Path, dimensions: tuple[int, int], config: OCRConfig | None = None):
    executable = config.executable if config else shutil.which('tesseract')
    base = {'review_state': 'unreviewed', 'raw_fidelity': 'not_evaluated', 'source_review': 'incomplete'}
    if not executable or not Path(executable).is_file():
        return dict(base, status='blocked_missing_tool', recovery='Provide a tested pinned local Tesseract executable; no download is performed.')
    if config is None:
        return dict(base, status='blocked_model', recovery='Provide executable/model hashes, tested version and traineddata family.')
    model = Path(config.model)
    try:
        if (config.family not in {'tessdata', 'tessdata_fast', 'tessdata_best'} or model.name != 'eng.traineddata'
                or file_digest(Path(executable)) != config.executable_sha256
                or file_digest(model) != config.model_sha256):
            raise InspectionError('OCR executable/model pin mismatch.')
        check = subprocess.run([executable, '--version'], capture_output=True, timeout=5, check=True)
        lines = check.stdout.decode(errors='replace').splitlines()
        if not lines or lines[0] != config.version:
            raise InspectionError('OCR executable version mismatch.')
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(base, status='blocked_model', reason=str(exc), recovery='Restore matching pinned dependencies and use a fresh run.')
    output = contained_output(output)
    output.mkdir(exist_ok=False)
    env = dict(os.environ, TMPDIR=str(output.resolve()), OMP_THREAD_LIMIT='1')
    try:
        proc = subprocess.run([executable, str(image.resolve()), str((output/'candidate').resolve()),
                               '--tessdata-dir', str(model.parent.resolve()), '-l', 'eng', '--oem', '1',
                               '--psm', '3', 'txt', 'tsv'], cwd=output, env=env,
                              capture_output=True, timeout=60, check=True)
        raw_path = output/'candidate.tsv'
        if raw_path.stat().st_size > 4_000_000:
            raise InspectionError('OCR result exceeds the 4 MB limit.')
        words = parse_tsv(raw_path.read_text(), *dimensions)
        if file_digest(Path(executable)) != config.executable_sha256 or file_digest(model) != config.model_sha256:
            raise InspectionError('OCR dependency changed during execution.')
        return dict(base, status='completed_unreviewed', words=words,
                    executable_sha256=config.executable_sha256, model_sha256=config.model_sha256,
                    family=config.family, version=config.version,
                    raw_tsv_sha256=file_digest(raw_path), raw_text_sha256=file_digest(output/'candidate.txt'))
    except subprocess.TimeoutExpired:
        return dict(base, status='timed_out', recovery='Review the region/tool resource limit and retry in a fresh run.')
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(base, status='empty' if str(exc)=='OCR produced no valid words.' else 'failed', reason=str(exc)[:500], recovery='Inspect retained raster/raw output and retry a documented configuration in a fresh run.')
