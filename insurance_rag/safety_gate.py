"""Additive attestation verification, separate from producer identity and historical pins."""
from __future__ import annotations

import json
from pathlib import Path

from .inspection_artifacts import (ROOT, SCHEMA, InspectionError, canonical, digest, producer_identity,
                                   tool_identity)
from .render_visibility import POLICY
from .decorative_assets import approval_snapshot

PIN_PATH = ROOT/'insurance_rag/approvals/seed-safety-pin.json'


class SafetyError(ValueError):
    """Evidence access refused for an explicit safety-record reason."""


def verified_json(path: Path, expected: str):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise SafetyError('safety_artifact_tampered: '+str(path))
    return json.loads(raw)


def artifact_path(root: Path, relative: str):
    if not isinstance(relative,str) or Path(relative).is_absolute():
        raise SafetyError('safety_path_invalid: expected a relative contained artifact.')
    path = (root/relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise SafetyError('safety_path_escape: '+relative)
    return path


def verify_record(record: dict, run: Path, source_hashes: dict[str,str], input_hashes: dict[str,str],
                  current_code: dict, current_tools: dict):
    """Real verifier; explicit identities form a test seam, never a production CLI bypass."""
    approval_hash, declarations = approval_snapshot()
    declared_roles = {(d['edition_sha256'],digest(canonical(d))):d['role'] for d in declarations}
    if (record.get('decorative_approvals_sha256') != approval_hash
            or record.get('schema') != 'seed-safety-1' or record.get('source_hashes') != source_hashes
            or record.get('input_hashes') != input_hashes or record.get('code_identity') != current_code
            or record.get('tools') != current_tools or record.get('policy') != POLICY):
        raise SafetyError('safety_record_stale: source/input/policy/code/tool identity differs; inspect afresh and obtain approval.')
    if set(record.get('inspections',{})) != set(source_hashes):
        raise SafetyError('safety_coverage_missing: every seed requires a complete inspection.')
    for name, expected in input_hashes.items():
        if digest(artifact_path(run,name).read_bytes()) != expected:
            raise SafetyError('safety_input_changed: '+name)
    for source, expected in source_hashes.items():
        if digest((run/'sources'/f'{expected}.pdf').read_bytes()) != expected:
            raise SafetyError('safety_source_changed: '+source)
        entry = record['inspections'][source]
        manifest_path = artifact_path(ROOT, entry['manifest'])
        manifest = verified_json(manifest_path,entry['sha256'])
        if (manifest.get('schema') != SCHEMA or manifest.get('completion') != 'complete'
                or manifest.get('source_sha256') != expected or manifest.get('coverage') != 'all_pages'
                or manifest.get('code_identity') != current_code or manifest.get('tools') != current_tools
                or manifest.get('policy') != POLICY or manifest.get('decorative_approvals_sha256') != approval_hash):
            raise SafetyError('safety_manifest_stale: '+source)
        hashes = manifest.get('artifacts',{})
        if not {'pages.json','summary.json','ocr.json','reconstruction.html'}.issubset(hashes):
            raise SafetyError('safety_artifact_missing: '+source)
        parsed = {}
        for relative, expected_hash in hashes.items():
            artifact = artifact_path(manifest_path.parent,relative)
            raw = artifact.read_bytes()
            if digest(raw) != expected_hash:
                raise SafetyError('safety_artifact_tampered: '+source+' '+relative)
            if relative == 'pages.json':
                parsed = json.loads(raw)
        count = manifest['page_count']
        if (type(count) is not int or count < 1 or parsed.get('source_sha256') != expected
                or parsed.get('coverage') != 'all_pages' or parsed.get('page_count') != count
                or parsed.get('code_identity') != current_code or parsed.get('tools') != current_tools
                or parsed.get('policy') != POLICY or parsed.get('decorative_approvals_sha256') != approval_hash or manifest.get('selected_pages') != list(range(1,count+1))):
            raise SafetyError('safety_coverage_invalid: '+source)
        pages = parsed.get('pages',[])
        if [p.get('page') for p in pages] != list(range(1,count+1)):
            raise SafetyError('safety_page_missing: '+source)
        for page in pages:
            if not all(isinstance(page.get(k),list) for k in ('issues','observations','image_regions')):
                raise SafetyError('safety_page_malformed: '+source)
            if not all(isinstance(page.get(k),str) for k in ('native_text','poppler_text')):
                raise SafetyError('safety_page_malformed: missing extraction views for '+source)
            if page['native_text'].strip() and not page['observations']:
                raise SafetyError('safety_page_malformed: native text lacks observations for '+source)
            issues = page.get('issues',[])
            if issues or page.get('status') != 'clean' or any(o.get('reasons') for o in page.get('observations',[])):
                codes = ','.join(i.get('code','unknown') for i in issues) or 'incomplete'
                raise SafetyError(f"visibility_refused: {source} page {page['page']}: {codes}; inspect source, no manual release in this scope.")
            if any(r.get('role') in {'decorative_logo','decorative_watermark'}
                   and declared_roles.get((expected,r.get('declaration_sha256'))) != r.get('role')
                   for r in page['image_regions']):
                raise SafetyError('safety_decorative_provenance_missing: '+source)
            if any(r.get('role') not in {'decorative_logo','decorative_watermark','nonvisible_image'} for r in page.get('image_regions',[])):
                raise SafetyError(f"visibility_refused: {source} page {page['page']}: image_role_unresolved")
        if parsed.get('status') != 'clean' or manifest.get('status') != 'clean':
            raise SafetyError('visibility_refused: inconsistent aggregate status for '+source)
    if approval_snapshot()[0] != approval_hash:
        raise SafetyError('safety_decorative_approvals_changed')
    return record


def require_seed_safety(run: Path, source_hashes: dict, input_hashes: dict, *, index_manifest_sha256: str | None = None):
    if not PIN_PATH.is_file():
        raise SafetyError('safety_record_missing: no owner-approved seed-safety pin exists. Restore the exact approved inputs, inspect all seed pages and obtain approval for the concrete record; legacy evidence remains blocked.')
    try:
        pin = json.loads(PIN_PATH.read_bytes())
        record = verified_json(artifact_path(ROOT,pin['record']),pin['sha256'])
        if index_manifest_sha256 is not None and record.get('index_manifest_sha256') != index_manifest_sha256:
            raise SafetyError('safety_index_identity_mismatch: attestation does not bind the pinned index.')
        return verify_record(record,run,source_hashes,input_hashes,producer_identity(),tool_identity())
    except SafetyError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SafetyError('safety_record_invalid: '+str(exc)[:300]+'; restore approved artifacts and inspect in a fresh run.') from exc
