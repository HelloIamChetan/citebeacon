"""Verification of exact, explicitly approved decorative asset placements."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pymupdf as pdf

from .inspection_artifacts import ROOT, canonical, digest

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
APPROVALS = ROOT / 'insurance_rag/approvals/decorative-assets.json'
SCHEMA = 'decorative-assets-1'


def approval_snapshot():
    """Return a content identity and validated declarations from the dedicated trust file."""
    try:
        raw = APPROVALS.read_bytes()
    except FileNotFoundError:
        return None, []
    data = json.loads(raw)
    if data['schema'] != SCHEMA or not isinstance(data['assets'], list):
        raise ValueError('Invalid decorative asset approval schema')
    seen = set()
    for entry in data['assets']:
        if (entry['role'] not in {'decorative_logo','decorative_watermark'}
                or not isinstance(entry['owner_approval'], str) or not entry['owner_approval'].strip()
                or not re.fullmatch(r'[a-f0-9]{64}', entry['edition_sha256'])):
            raise ValueError('Invalid decorative asset approval')
        key = (entry['edition_sha256'],entry['image']['xref'])
        if key in seen or type(key[1]) is not int or key[1] <= 0:
            raise ValueError('Duplicate or invalid decorative image identity')
        seen.add(key)
        placements = entry['placements']
        keys = {(p['page'],p['event']) for p in placements}
        if (not placements or len(keys) != len(placements)
                or entry['placement_count'] != len(placements)
                or entry['pages'] != sorted({p['page'] for p in placements})):
            raise ValueError('Invalid decorative placement inventory')
    return digest(raw),data['assets']


def pixel_identity(doc, xref, *, mask=False):
    width = int(doc.xref_get_key(xref,'Width')[1])
    height = int(doc.xref_get_key(xref,'Height')[1])
    if width*height > 25_000_000:
        raise ValueError('Decorative image exceeds the pixel budget')
    pix = pdf.Pixmap(doc,xref)
    if mask and pix.n != 1:
        raise ValueError('Mask must have one decoded coverage channel')
    description = [pix.width,pix.height] if mask else [
        pix.width,pix.height,pix.n,pix.alpha,pix.colorspace.name if pix.colorspace else None]
    return digest(canonical(description)+b'\n'+pix.samples)


def native_pixel_identity(image, *, mask=False):
    m = pdf.mupdf
    if image.w * image.h > 25_000_000:
        raise ValueError('Decorative image exceeds the pixel budget')
    pix = m.ll_fz_get_unscaled_pixmap_from_image(image)
    try:
        cs = m.ll_fz_pixmap_colorspace(pix)
        if mask and pix.n != 1:
            raise ValueError('Mask must have one decoded coverage channel')
        description = [pix.w,pix.h] if mask else [
            pix.w,pix.h,pix.n,pix.alpha,m.ll_fz_colorspace_name(cs) if cs else None]
        samples = m.ll_fz_pixmap_samples_memoryview(pix)
        return digest(canonical(description)+b'\n'+bytes(samples))
    finally:
        m.ll_fz_drop_pixmap(pix)


def image_identity(doc, xref, dimensions):
    mask_type, mask_value = doc.xref_get_key(xref,'SMask')
    if mask_type not in {'null','xref'} or doc.xref_get_key(xref,'Mask')[0] != 'null':
        return None
    mask_xref = int(mask_value.split()[0]) if mask_type == 'xref' else None
    object_mask = doc.xref_get_key(xref,'ImageMask')
    if object_mask not in {('null','null'),('bool','false')}:
        return None
    return {'xref':xref, 'dimensions':dimensions, 'pixels_sha256':pixel_identity(doc,xref),
            'mask_xref':mask_xref,'mask_sha256':pixel_identity(doc,mask_xref,mask=True) if mask_xref else None}


def placement_identity(page, region):
    return {'page':page.number+1,'event':region['event'],'bbox':region['paint_bbox'],
            'visible_bbox':region['bbox'],'transform':region['paint_transform'],
            'opacity':region['opacity'],'masked':region['masked']}


def classify_declarations(page, result, edition_sha, approvals):
    for entry in approvals:
        if entry['edition_sha256'] != edition_sha:
            continue
        if any(type(p['page']) is not int or not 1 <= p['page'] <= len(page.parent)
               for p in entry['placements']):
            result['issues'].append({'code':'decorative_asset_placement_invalid'})
            continue
        declared = [p for p in entry['placements'] if p['page'] == page.number+1]
        xref = entry['image']['xref']
        regions = [r for r in result['image_regions'] if r.get('source_xref')==xref]
        observed = [placement_identity(page,r) for r in regions]
        if sorted(map(canonical,declared)) != sorted(map(canonical,observed)):
            result['issues'].append({'code':'decorative_asset_placement_mismatch','xref':xref})
            continue
        for region in regions:
            if region.get('image_identity') != entry['image']:
                result['issues'].append({'code':'decorative_asset_identity_mismatch','xref':xref})
                continue
            bbox = pdf.Rect(region['bbox'])
            if entry['role']=='decorative_logo' and any(
                    pdf.Rect(g['bbox']).intersects(bbox) for g in result['observations']
                    if not g['text'].isspace()):
                result['issues'].append({'code':'decorative_logo_overlaps_text','xref':xref})
                continue
            if region['role'] != 'nonvisible_image':
                region['role'] = entry['role']
                region['declaration_sha256'] = digest(canonical(entry))
                result['issues'] = [i for i in result['issues'] if
                                    (i['code'],i.get('event')) != ('image_only_content_region',region['event'])]
