"""Shared inspection records, contained CLI runs and worker-isolated page budgets."""
from __future__ import annotations

from collections import Counter
import html
import json
from pathlib import Path
import subprocess
import sys
import time

import pymupdf as pdf

from .inspection_artifacts import (SCHEMA, InspectionError, canonical, contained_output, digest, finish,
                                   producer_identity, tool_identity, write_bytes, write_json)
from .ocr import OCRConfig, run_ocr
from .decorative_assets import approval_snapshot, classify_declarations
from .extractor_layout import line_break_evidence
from .render_visibility import AnalysisIncomplete, POLICY, analyze

LOADED_SOURCE_SHA256 = digest(Path(__file__).read_bytes())
MAX_SOURCE_BYTES = 100_000_000


def ordered_content(text: str):
    # Compare ordered nonempty lines within the same verified page. Preserve sequence,
    # punctuation and controls, including U+001C–001F (Python calls those whitespace).
    lines = [''.join(c for c in line if c != '\t' and not (c.isspace() and ord(c) >= 32))
             for line in text.replace('\r\n','\n').removesuffix('\f').split('\n')]
    return [line for line in lines if line]


def page_record(raw: bytes, number: int, layout: str, approvals=(), *, read_bbox=None):
    with pdf.open(stream=raw, filetype='pdf') as doc:
        page = doc[number-1]
        native = page.get_text(sort=True)
        try:
            result = analyze(page)
        except Exception as exc:
            # SWIG wraps Python callback errors in native exception types. Keep the
            # already-extracted views and reject the page rather than lose provenance.
            message = str(exc).splitlines()[0][:300]
            reason = 'glyph_attribution_unsupported' if 'glyph_without_attributable_outline' in str(exc) else 'render_backend_failed'
            result = {'observations':[], 'image_regions':[],
                      'issues':[{'code':'visibility_analysis_incomplete','reason_code':reason,
                                 'reason':message,
                                 'recovery':'This construct needs supported glyph/render attribution; unchanged retries cannot clear it.'}]}
        if ordered_content(native) != ordered_content(layout):
            evidence = line_break_evidence(page, native, layout, read_bbox)
            if evidence is None:
                result['issues'].append({'code': 'extractor_content_disagreement', 'recovery': 'Review both raw extraction views and glyph mapping.'})
            else:
                result['extractor_line_break_evidence'] = evidence
        source_hash = digest(raw)
        classify_declarations(page,result,source_hash,approvals)
        for item in result['observations']:
            item['span_id'] = digest(canonical([source_hash,number,item['event'],item['glyph'],item['bbox'],POLICY]))
        for item in result['image_regions']:
            item['region_id'] = digest(canonical([source_hash,number,item['event'],item['bbox'],POLICY]))
        trace_text = ''.join(o['text'] for o in result['observations'])
        if Counter(c for c in native if not c.isspace()) - Counter(c for c in trace_text if not c.isspace()):
            result['issues'].append({'code': 'visibility_analysis_incomplete', 'reason': 'Native content lacks paint attribution.'})
        result.update(page=number, page_rect=list(page.rect), rotation=page.rotation,
                      cropbox=list(page.cropbox), mediabox=list(page.mediabox),
                      native_text=native, poppler_text=layout,
                      status='needs_inspection' if result['issues'] else 'clean')
        return result


def inspect_document(path: Path, *, pages: list[int] | None = None):
    path = path.resolve()
    raw = path.read_bytes()
    if len(raw) > MAX_SOURCE_BYTES or not raw.startswith(b'%PDF-'):
        raise InspectionError('Expected a PDF of at most 100 MB.')
    tools, code = tool_identity(), producer_identity()
    approval_hash, _ = approval_snapshot()
    project = Path(__file__).resolve().parents[1]
    commit = subprocess.run(['git','rev-parse','HEAD'],cwd=project,capture_output=True,text=True,check=True).stdout.strip()
    dirty = subprocess.run(['git','status','--porcelain','--','insurance_rag'],cwd=project,capture_output=True,text=True,check=True).stdout
    vcs = {'commit':commit,'producer_tree_dirty':bool(dirty)}
    with pdf.open(stream=raw, filetype='pdf') as doc:
        if doc.is_encrypted:
            raise InspectionError('Encrypted PDFs are unsupported; supply an authorized readable edition.')
        count = len(doc)
    selected = list(range(1,count+1)) if pages is None else pages
    if not selected or len(set(selected)) != len(selected) or any(type(n) is not int or not 1 <= n <= count for n in selected):
        raise InspectionError('Page selection must contain unique valid 1-based PDF pages.')
    records = []
    for number in selected:
        started = time.monotonic()
        try:
            proc = subprocess.run([sys.executable, '-m', 'insurance_rag.page_inspection', str(number),
                                   digest(raw), str(path), approval_hash or '-'], capture_output=True, timeout=POLICY['page_seconds']+5,
                                  cwd=Path(__file__).resolve().parents[1], check=True)
            result = json.loads(proc.stdout)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            result = {'page': number, 'status': 'needs_inspection', 'observations': [], 'image_regions': [],
                      'issues': [{'code': 'visibility_analysis_incomplete',
                                  'reason': 'Page worker failed or exceeded its budget: '+type(exc).__name__,
                                  'recovery': 'Inspect input/dependency support and retry in a fresh run.'}]}
        result['worker_seconds'] = time.monotonic()-started
        records.append(result)
    if digest(path.read_bytes()) != digest(raw) or code != producer_identity() or tools != tool_identity() or approval_hash != approval_snapshot()[0]:
        raise InspectionError('Source or producer/tool identity changed during inspection; use a fresh run.')
    return {'schema': SCHEMA, 'source_sha256': digest(raw), 'byte_length': len(raw), 'page_count': count,
            'selected_pages': selected, 'coverage': 'all_pages' if selected == list(range(1,count+1)) else 'partial',
            'policy': POLICY, 'code_identity': code, 'tools': tools, 'decorative_approvals_sha256':approval_hash, 'vcs':vcs, 'pages': records,
            'status': 'clean' if all(p['status']=='clean' for p in records) else 'needs_inspection'}


def inspect_run(path: Path, output: Path, *, ocr=False, config: OCRConfig | None = None,
                pages: list[int] | None = None):
    output = contained_output(output)
    if output == path.resolve() or path.resolve().is_relative_to(output):
        raise InspectionError('Output cannot contain or replace the source.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    try:
        report = inspect_document(path, pages=pages)
        write_json(output/'pages.json', report)
        ocr_results = []
        with pdf.open(path) as doc:
            for page in report['pages']:
                for index, region in enumerate(page['image_regions']):
                    if region['role'] == 'nonvisible_image':
                        continue
                    raster = doc[page['page']-1].get_pixmap(dpi=300, colorspace=pdf.csRGB, alpha=False,
                                                          clip=pdf.Rect(region['bbox']))
                    stem = f"page-{page['page']}-region-{index}"
                    image = output/(stem+'.png')
                    write_bytes(image, raster.tobytes('png'))
                    if region['role'] in {'decorative_logo','decorative_watermark'}:
                        continue
                    result = run_ocr(image, output/(stem+'-ocr'), (raster.width,raster.height), config) if ocr else {
                        'status':'not_requested', 'review_state':'unreviewed', 'recovery':'Run --ocr with tested pinned dependencies in a fresh run.'}
                    box = region['bbox']
                    origin_x, origin_y = raster.x*72/300, raster.y*72/300
                    transform = [origin_x, origin_y, 72/300, 72/300]
                    for word in result.get('words', []):
                        x0,y0,x1,y1 = word['bbox_pixels']
                        word['bbox_page'] = [origin_x+x0*72/300,origin_y+y0*72/300,
                                             origin_x+x1*72/300,origin_y+y1*72/300]
                    ocr_results.append(dict(result, page=page['page'], region=index, bbox=box,
                                            raster_sha256=digest(image.read_bytes()), dimensions=[raster.width,raster.height],
                                            pixel_to_page=transform, dpi=300))
        if digest(path.read_bytes()) != report['source_sha256'] or report['code_identity'] != producer_identity() or report['tools'] != tool_identity() or report['decorative_approvals_sha256'] != approval_snapshot()[0]:
            raise InspectionError('Source or producer/tool identity changed while producing artifacts.')
        write_json(output/'ocr.json', ocr_results)
        rows = ['<!doctype html><meta charset="utf-8"><title>PDF inspection</title>',
                '<h1>Untrusted inspection content — no evidence adoption</h1>']
        for page in report['pages']:
            rows += [f"<h2>Original PDF page {page['page']}: {page['status']}</h2>",
                     '<h3>Raw native extraction (untrusted)</h3><pre>'+html.escape(page.get('native_text',''))+'</pre>',
                     '<h3>Suspicious content / reason and location</h3><pre>'+html.escape(json.dumps(
                         [o for o in page['observations'] if o.get('reasons')], ensure_ascii=False, indent=2))+'</pre>',
                     '<h3>Extraction view / disagreement</h3><pre>'+html.escape(page.get('poppler_text',''))+'</pre>']
        rows += ['<h2>Separate OCR candidates (unreviewed)</h2><pre>'+html.escape(json.dumps(ocr_results,ensure_ascii=False,indent=2))+'</pre>']
        write_bytes(output/'reconstruction.html', '\n'.join(rows).encode())
        summary = {'status': report['status'], 'pages': len(report['pages']), 'coverage':report['coverage'],
                   'pages_needing_inspection': sum(p['status']!='clean' for p in report['pages']),
                   'ocr_statuses': [r['status'] for r in ocr_results], 'output':str(output)}
        write_json(output/'summary.json', summary)
        finish(output, {k:v for k,v in report.items() if k!='pages'})
        return summary
    except Exception as exc:
        if not (output/'failure.json').exists():
            write_json(output/'failure.json', {'completion':'failed', 'reason':str(exc)[:1000],
                                               'recovery':'Keep this run; retry in a new contained directory.'})
        raise


def poppler_extract(source, number, option):
    return subprocess.run(['pdftotext', '-f', number, '-l', number, option, '-', '-'],
                          input=source, capture_output=True, timeout=10, check=True).stdout


if __name__ == '__main__':
    number, expected, path, expected_approvals = sys.argv[1:]
    approvals_hash, approvals = approval_snapshot()
    if (approvals_hash or '-') != expected_approvals:
        raise InspectionError('Decorative approvals changed before worker read.')
    source = Path(path).read_bytes()
    if digest(source) != expected:
        raise InspectionError('Source changed before worker read.')
    try:
        layout = poppler_extract(source, number, '-layout').decode('utf-8')

        def read_bbox():
            try:
                return poppler_extract(source, number, '-bbox-layout')
            except (OSError, subprocess.SubprocessError):
                return b''

        record = page_record(source, int(number), layout, approvals, read_bbox=read_bbox)
    except (ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        record = {'page':int(number), 'status':'needs_inspection', 'observations':[], 'image_regions':[],
                  'issues':[{'code':'visibility_analysis_incomplete','reason':str(exc)[:500],
                             'recovery':'Inspect supported renderer/glyph mapping and retry in a fresh run.'}]}
    print(json.dumps(record,ensure_ascii=False,allow_nan=False))
