"""Pinned MuPDF paint observation and bounded counterfactual visibility analysis.

No PDF objects are rewritten. All page state and clipping are forwarded to the draw
backend; selected text/image paint callbacks alone can be omitted.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import hashlib
from pathlib import Path
import time

import numpy as np
import pymupdf as pdf

from .decorative_assets import image_identity, native_pixel_identity
from .ligatures import LIGATURE_POLICY, verify_ligatures
from .extractor_layout import LAYOUT_POLICY

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m = pdf.mupdf
DPI = 300
SCALE = DPI / 72
MAX_PIXELS = 25_000_000
MAX_EVENTS = 3000
MAX_GLYPHS = 30000
PAGE_SECONDS = 60
POLICY = {"version": "visibility-6", "dpi": DPI, "colorspace": "RGB",
          "background": [255,255,255], "annotations": "included-but-unverified",
          "page_box": "CropBox_intersect_MediaBox", "core_darkness": .75,
          "visible_fraction": .9, "contrast_fraction": .9, "contrast": 1.5,
          "pixel_delta": 2, "small_text_pt": 4, "low_opacity": .1, "ambiguous_core_overlap": .05,
          "duplicate_matrix_tolerance": .01, "duplicate_tolerance_pt": .25, "page_seconds": PAGE_SECONDS,
          "max_pixels": MAX_PIXELS, "max_events": MAX_EVENTS, "max_glyphs": MAX_GLYPHS,
          "decorative_images": "edition-bound-v1", "ligatures": LIGATURE_POLICY,
          "extractor_comparison": LAYOUT_POLICY}
OPS = ("fill_path stroke_path clip_path clip_stroke_path fill_text stroke_text clip_text "
       "clip_stroke_text ignore_text fill_shade fill_image fill_image_mask clip_image_mask "
       "pop_clip begin_mask end_mask begin_group end_group begin_tile end_tile render_flags "
       "set_default_colorspaces begin_layer end_layer begin_structure end_structure "
       "begin_metatext end_metatext").split()
PAINT = {"fill_text", "stroke_text", "ignore_text", "fill_image", "fill_image_mask"}


class AnalysisIncomplete(ValueError):
    """A supported, attributable visibility result could not be established."""


def rect_tuple(r):
    return tuple(float(getattr(r, k)) for k in ("x0", "y0", "x1", "y1"))


@dataclass
class Glyph:
    text: object
    codepoint: int
    bbox: tuple
    origin: tuple
    size: float
    font: str
    font_token: int
    glyph_id: int
    matrix: tuple
    ctm: tuple
    stroke: object = None
    span_index: int = 0
    writing_mode: int = 0


@dataclass
class Event:
    index: int
    kind: str
    bbox: tuple
    glyphs: list[Glyph]
    opacity: float
    masked: bool = False
    transform: tuple = ()
    state: int = 0
    light_gray: bool = False
    native_pixels: tuple | None = None


def glyphs_from_text(text, ctm, stroke=None) -> list[Glyph]:
    result = []
    matrix = (ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f)
    span = text.head
    span_index = 0
    while span:
        wrapped = m.FzTextSpan(span)
        font = wrapped.font()
        for n in range(span.len):
            item = wrapped.items(n)
            tr = wrapped.trm()
            tr.e, tr.f = item.x, item.y
            combined = pdf.Matrix(tr.a, tr.b, tr.c, tr.d, tr.e, tr.f) * pdf.Matrix(*matrix)
            glyph = None
            box = (combined.e, combined.f, combined.e, combined.f)
            if item.gid >= 0:
                glyph = m.fz_new_text()
                m.fz_show_glyph(glyph, font, tr, item.gid, item.ucs, span.wmode,
                               span.bidi_level, span.markup_dir, span.language)
                bound = m._mupdf.ll_fz_bound_text(
                    glyph.m_internal, stroke.m_internal if stroke else None, ctm)
                box = rect_tuple(bound)
            result.append(Glyph(glyph, item.ucs, box, (combined.e,combined.f),
                                math.hypot(combined.c,combined.d), m.ll_fz_font_name(span.font),
                                int(span.font.this), item.gid, tuple(combined), matrix, stroke, span_index, span.wmode))
        span = span.next
        span_index += 1
    return result


class PaintDevice(m.FzDevice2):
    def __init__(self, target, suppress=(), collect=False, deadline=None):
        super().__init__()
        self.target, self.suppress, self.collect = target, set(suppress), collect
        self.events: list[Event] = []
        self.index = 0
        self.deadline = deadline
        self.count = 0
        self.state = 0
        self.image_hashes = {}
        for name in OPS:
            getattr(self, "use_virtual_" + name)()

    def forward(self, name, args):
        if name == "begin_tile":
            raise AnalysisIncomplete("tiling_pattern_analysis_incomplete")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise AnalysisIncomplete("page_time_budget_exceeded")
        # A different graphics callback between a fill and stroke invalidates pairing.
        if name not in PAINT:
            self.state += 1
        if name in PAINT:
            index = self.index
            self.index += 1
            if self.index > MAX_EVENTS:
                raise AnalysisIncomplete("paint_event_budget_exceeded")
            if self.collect:
                if "text" in name:
                    # The callback lends its stroke state. Keep an owned copy for later renders.
                    stroke = (m.FzStrokeState(m.ll_fz_clone_stroke_state(args[1]))
                              if name == "stroke_text" else None)
                    glyphs = glyphs_from_text(args[0], args[2] if stroke else args[1], stroke)
                    self.count += len(glyphs)
                    if self.count > MAX_GLYPHS:
                        raise AnalysisIncomplete("glyph_budget_exceeded")
                    box = pdf.Rect()
                    for glyph in glyphs:
                        box |= pdf.Rect(glyph.bbox)
                    alpha = float(args[-2]) if name != "ignore_text" else 0.
                    # Restrict the white-fill outline distinction to a known device gray.
                    light_gray = False
                    if name != "ignore_text":
                        colorspace,color = args[-4:-2]
                        light_gray = (m.ll_fz_colorspace_n(colorspace) == 1
                                      and m.floats_getitem(color,0) >= .99)
                    self.events.append(Event(index,name,tuple(box),glyphs,alpha,
                                             state=self.state,light_gray=light_gray))
                else:
                    ctm = args[1]
                    box = pdf.Rect(0, 0, 1, 1) * pdf.Matrix(ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f)
                    native_pixels = None
                    if name == "fill_image":
                        image = args[0]
                        key = int(image.this)
                        if key not in self.image_hashes:
                            try:
                                self.image_hashes[key] = (
                                    native_pixel_identity(image),
                                    native_pixel_identity(image.mask, mask=True) if image.mask else None)
                            except (ValueError,RuntimeError):
                                self.image_hashes[key] = None
                        native_pixels = self.image_hashes[key]
                    self.events.append(Event(index,name,tuple(box),[],float(args[-2]),
                                             bool(args[0].mask) if name == "fill_image" else True,
                                             (ctm.a,ctm.b,ctm.c,ctm.d,ctm.e,ctm.f),
                                             native_pixels=native_pixels))
            if index in self.suppress:
                return
        fn = "ll_fz_end_mask_tr" if name == "end_mask" else "ll_fz_" + name
        return getattr(m._mupdf, fn)(self.target.m_internal, *args)


for _name in OPS:
    def _forward(self, ctx, *args, _op=_name):
        return self.forward(_op, args)
    setattr(PaintDevice, _name, _forward)


def pixels(pix):
    return np.frombuffer(pix.fz_pixmap_samples_memoryview(), dtype=np.uint8).reshape(
        pix.h(), pix.w(), pix.n()).copy()


def new_pixmap(box):
    pix = m.fz_new_pixmap_with_bbox(m.FzColorspace(m.FzColorspace.Fixed_RGB),
                                   m.FzIrect(*box), m.FzSeparations(), 0)
    pix.fz_clear_pixmap_with_value(255)
    return pix


def pixel_box(rect):
    return (math.floor(rect[0] * SCALE), math.floor(rect[1] * SCALE),
            math.ceil(rect[2] * SCALE), math.ceil(rect[3] * SCALE))


def render(page, box, suppress=(), collect=False, deadline=None, expected_events=None):
    pix = new_pixmap(box)
    draw = m.fz_new_draw_device(m.FzMatrix(), pix)
    device = PaintDevice(draw, suppress, collect, deadline)
    try:
        m.fz_run_page(page.this, device, m.FzMatrix(SCALE, 0, 0, SCALE, 0, 0), m.FzCookie())
        m.fz_close_device(draw)
        if expected_events is not None and device.index != expected_events:
            raise AnalysisIncomplete("paint_event_attribution_changed")
        return pixels(pix), device.events
    finally:
        # The Python wrappers own the devices and retained font/text references.
        device = None


def collect(page, deadline):
    # Identity coordinates are used for inspection records, independent of render scale.
    pix = new_pixmap((0, 0, 1, 1))
    draw = m.fz_new_draw_device(m.FzMatrix(), pix)
    device = PaintDevice(draw, collect=True, deadline=deadline)
    m.fz_run_page(page.this, device, m.FzMatrix(), m.FzCookie())
    m.fz_close_device(draw)
    return device.events


def reference_core(glyph, box):
    pix = new_pixmap(box)
    draw = m.fz_new_draw_device(m.FzMatrix(), pix)
    matrix = pdf.Matrix(*glyph.ctm) * pdf.Matrix(SCALE,SCALE)
    transform = m.FzMatrix(*tuple(matrix))
    rgb = m.FzColorspace(m.FzColorspace.Fixed_RGB)
    if glyph.stroke:
        color = m.new_floats(3)
        try:
            for i in range(3):
                m.floats_setitem(color,i,0)
            m.ll_fz_stroke_text(draw.m_internal,glyph.text.m_internal,glyph.stroke.m_internal,
                                transform.internal(),rgb.m_internal,color,1,m.FzColorParams().internal())
        finally:
            m.delete_floats(color)
    else:
        m.fz_fill_text(draw,glyph.text,transform,rgb,(0,0,0),1,m.FzColorParams())
    m.fz_close_device(draw)
    return pixels(pix).min(axis=2) <= round(255 * (1 - POLICY["core_darkness"]))


def crop_pixels(array, source_box, wanted_box):
    result = np.full((wanted_box[3]-wanted_box[1], wanted_box[2]-wanted_box[0],3),255,np.uint8)
    x0,y0 = max(source_box[0],wanted_box[0]), max(source_box[1],wanted_box[1])
    x1,y1 = min(source_box[2],wanted_box[2]), min(source_box[3],wanted_box[3])
    if x1>x0 and y1>y0:
        result[y0-wanted_box[1]:y1-wanted_box[1],x0-wanted_box[0]:x1-wanted_box[0]] = array[
            y0-source_box[1]:y1-source_box[1],x0-source_box[0]:x1-source_box[0]]
    return result


def cells(rect):
    return [(x,y) for x in range(math.floor(rect[0]/16),math.floor(rect[2]/16)+1)
            for y in range(math.floor(rect[1]/16),math.floor(rect[3]/16)+1)]


def luminance(rgb):
    v = rgb.astype(np.float64) / 255
    v = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    return v @ np.array([.2126, .7152, .0722])


def duplicate(a, b):
    return (a.kind == b.kind == "fill_text" and a.state == b.state and len(a.glyphs) == len(b.glyphs)
            and bool(a.glyphs) and all(
                x.codepoint == y.codepoint and x.font_token == y.font_token and x.glyph_id == y.glyph_id
                and max(abs(u-v) for u,v in zip(x.matrix[:4],y.matrix[:4])) < POLICY['duplicate_matrix_tolerance']
                and abs(x.size-y.size) < .01
                and max(abs(u-v) for u, v in zip(x.origin, y.origin)) <= .25
                for x, y in zip(a.glyphs, b.glyphs)))


def paired_stroke(fill, stroke):
    return (fill.kind == 'fill_text' and stroke.kind == 'stroke_text'
            and stroke.index == fill.index+1 and stroke.state == fill.state
            and fill.opacity == stroke.opacity == 1 and len(fill.glyphs) == len(stroke.glyphs)
            and bool(fill.glyphs) and all(
                a.glyph_id >= 0 and (a.codepoint,a.glyph_id,a.font_token,a.matrix,a.ctm)
                == (b.codepoint,b.glyph_id,b.font_token,b.matrix,b.ctm)
                for a,b in zip(fill.glyphs,stroke.glyphs)))


def analyze(page):
    started = time.monotonic()
    deadline = started + PAGE_SECONDS
    bounds = tuple(page.rect)
    pbox = pixel_box(bounds)
    if (pbox[2]-pbox[0]) * (pbox[3]-pbox[1]) > MAX_PIXELS:
        raise AnalysisIncomplete("page_pixel_budget_exceeded")
    events = collect(page, deadline)
    ligatures = verify_ligatures(page, events, deadline)
    actual_page, _ = render(page,pbox,deadline=deadline,expected_events=len(events))
    spatial = {}
    for candidate in events:
        for index,glyph in enumerate(candidate.glyphs):
            if all(math.isfinite(v) for v in glyph.bbox) and pdf.Rect(glyph.bbox).intersects(page.rect):
                for cell in cells(tuple(pdf.Rect(glyph.bbox)&page.rect)):
                    spatial.setdefault(cell,[]).append((candidate.index,index,glyph))
    observations, issues, images = [], [], []
    skipped = set()
    image_info = None
    image_identities = {}
    for event in events:
        if time.monotonic() > deadline:
            raise AnalysisIncomplete("page_time_budget_exceeded")
        if event.index in skipped:
            continue
        pair = next((e for e in events if paired_stroke(event,e)),None)
        group = [event,pair] if pair else [event] + [
            e for e in events if e.index > event.index and e.index not in skipped and duplicate(event,e)]
        skipped.update(e.index for e in group[1:])
        region = pdf.Rect(event.bbox) & page.rect
        if event.kind in {"fill_image","fill_image_mask"}:
            if region.is_empty:
                continue
            box = pixel_box(region)
            actual, _ = render(page, box, deadline=deadline,expected_events=len(events))
            background, _ = render(page, box, [event.index], deadline=deadline,expected_events=len(events))
            contribution = np.abs(actual.astype(np.int16)-background.astype(np.int16)).max(axis=2)
            area = region.get_area() / page.rect.get_area()
            # Distinct line origins, not glyph or paint-call counts.
            lines = {round(g.origin[1], 1) for e in events if e.index > event.index
                     for g in e.glyphs if pdf.Rect(g.bbox).intersects(region) and 0 <= g.codepoint <= 0x10ffff and not chr(g.codepoint).isspace()}
            # A low-amplitude or sparsely painted image can still contain readable content.
            visible = bool(np.any(contribution))
            role = "image_only_content_region" if visible else "nonvisible_image"
            record = {"event": event.index, "bbox": list(region), "footprint": area,
                      "masked": event.masked, "opacity": event.opacity, "later_native_lines": len(lines),
                      "contribution_p99": float(np.percentile(contribution, 99)), "role": role,
                      "paint_transform": list(event.transform), "paint_bbox": list(event.bbox)}
            if image_info is None:
                image_info = page.get_image_info(hashes=True,xrefs=True)
            matching = [info for info in image_info if tuple(info['transform']) == event.transform]
            if sum(e.transform == event.transform for e in events) != 1:
                matching = []
            if len(matching) == 1:
                info = matching[0]
                width,height = int(info['width']),int(info['height'])
                record['native_dimensions'] = [width,height]
                xref = info.get('xref',0)
                record['source_xref'] = xref
                if xref and event.kind == 'fill_image':
                    if xref not in image_identities:
                        try:
                            image_identities[xref] = image_identity(page.parent,xref,[width,height])
                        except (ValueError,RuntimeError):
                            image_identities[xref] = None
                    identity = image_identities[xref]
                    if identity and event.native_pixels == (identity['pixels_sha256'],identity['mask_sha256']):
                        record['image_identity'] = identity
                    else:
                        record['image_identity'] = None
                record['image_content_md5'] = info['digest'].hex()
                matrix = info['transform']
                wpt,hpt = math.hypot(matrix[0],matrix[1]),math.hypot(matrix[2],matrix[3])
                record['native_ppi_xy'] = [width*72/wpt,height*72/hpt] if min(wpt,hpt)>0 else None
            else:
                record['native_dimensions'] = None
                record['native_ppi_xy'] = None
            images.append(record)
            if visible:
                issues.append({"code": role, "bbox": list(region), "event": event.index})
            continue
        extent = (pdf.Rect(event.bbox) | pdf.Rect(pair.bbox) if pair else pdf.Rect(event.bbox)) & page.rect
        suppressed = None
        if not extent.is_empty:
            event_box = pixel_box((extent.x0-1,extent.y0-1,extent.x1+1,extent.y1+1))
            suppressed,_ = render(page,event_box,[e.index for e in group],deadline=deadline,expected_events=len(events))
        continuations = {}
        for n, glyph in enumerate(event.glyphs):
            char = chr(glyph.codepoint) if 0 <= glyph.codepoint <= 0x10ffff else '\ufffd'
            record = {"event": event.index, "glyph": n, "text": char, "bbox": list(glyph.bbox),
                      "origin": list(glyph.origin), "size": glyph.size, "font": glyph.font,
                      "glyph_id": glyph.glyph_id, "matrix":list(glyph.matrix),
                      "opacity": event.opacity, "paint_kind": event.kind, "reasons": []}
            reasons = record["reasons"]
            if n in continuations:
                leader = continuations[n]
                record.update(ligature_leader=leader['glyph'], status=leader['status'],
                              reasons=list(leader['reasons']))
                observations.append(record)
                continue
            if glyph.glyph_id < 0:
                reasons.append("glyph_attribution_unsupported")
                record["status"] = "needs_inspection"
                observations.append(record)
                issues.append({"code":"visibility_analysis_incomplete","reason_code":reasons[0],
                               "event":event.index,"glyph":n,"bbox":record["bbox"]})
                continue
            if char.isspace():
                record["status"] = "spacing_only"
                observations.append(record)
                continue
            if char in {'\u00ad', '\u200b', '\ufeff'}:
                reasons.append("format_character_requires_inspection")
            if event.kind == "ignore_text" or event.opacity == 0:
                reasons.append("non_displaying_text")
            elif event.opacity <= POLICY['low_opacity']:
                reasons.append("low_opacity_text")
            if glyph.size < POLICY['small_text_pt']:
                reasons.append("small_text")
            gr = pdf.Rect(glyph.bbox)
            if pair:
                gr |= pdf.Rect(pair.glyphs[n].bbox)
            if gr.is_empty or gr.is_infinite or not all(math.isfinite(x) for x in glyph.bbox):
                reasons.append("visibility_analysis_incomplete")
            elif not page.rect.contains(gr):
                reasons.append("text_outside_page_bounds")
            else:
                box = pixel_box((gr.x0-1, gr.y0-1, gr.x1+1, gr.y1+1))
                fill_core = reference_core(glyph, box)
                core = fill_core.copy()
                if pair:
                    stroke_core = reference_core(pair.glyphs[n],box)
                    core = stroke_core.copy() if event.light_gray else core | stroke_core
                count = int(core.sum())
                if count == 0 or suppressed is None:
                    reasons.append("visibility_analysis_incomplete")
                else:
                    candidates = {}
                    for cell in cells(glyph.bbox):
                        for other_event,other_index,other in spatial.get(cell,[]):
                            candidates[(other_event,other_index)] = other
                    group_ids = {e.index for e in group}
                    borrowed = np.zeros_like(core)
                    for (other_event,other_index),other in candidates.items():
                        if other_event in group_ids and other_index==n:
                            continue
                        if other.glyph_id < 0 or (0 <= other.codepoint <= 0x10ffff and chr(other.codepoint).isspace()) or not gr.intersects(pdf.Rect(other.bbox)):
                            continue
                        # Independently rendered cores distinguish actual overprinting from bbox kerning.
                        overlap = core & reference_core(other,box)
                        if other_event in group_ids:
                            borrowed |= overlap
                        if np.count_nonzero(overlap)/count > POLICY['ambiguous_core_overlap']:
                            if "ambiguous_overlapping_text" not in reasons:
                                reasons.append("ambiguous_overlapping_text")
                    actual = crop_pixels(actual_page,pbox,box)
                    backdrop = crop_pixels(suppressed,event_box,box)
                    delta = np.abs(actual.astype(np.int16)-backdrop.astype(np.int16)).max(axis=2)
                    visible = float(np.count_nonzero((delta >= POLICY['pixel_delta']) & core & ~borrowed) / count)
                    la, lb = luminance(actual[core]), luminance(backdrop[core])
                    contrast = (np.maximum(la, lb)+.05)/(np.minimum(la, lb)+.05)
                    contrast_share = float(np.count_nonzero((contrast >= POLICY['contrast']) & ~borrowed[core]) / count)
                    record.update(core_pixels=count, core_mask_sha256=hashlib.sha256(core.tobytes()).hexdigest(),
                                  visible_fraction=visible, contrast_fraction=contrast_share)
                    if pair and not event.light_gray and fill_core.any():
                        fill_a,fill_b = luminance(actual[fill_core]),luminance(backdrop[fill_core])
                        ratio = (np.maximum(fill_a,fill_b)+.05)/(np.minimum(fill_a,fill_b)+.05)
                        if np.mean(ratio >= POLICY['contrast']) < POLICY['contrast_fraction']:
                            reasons.append("fill_stroke_core_unresolved")
                    if visible < POLICY['visible_fraction']:
                        reasons.append("partially_occluded_text")
                    if contrast_share < POLICY['contrast_fraction']:
                        reasons.append("low_contrast_text")
            if len(group) > 1:
                record["duplicate_overprint"] = [e.index for e in group]
                record["paint_members"] = [
                    {"event":e.index,"kind":e.kind,"opacity":e.opacity,
                     "glyph_id":e.glyphs[n].glyph_id,"bbox":list(e.glyphs[n].bbox)}
                    for e in group]
            record["status"] = "needs_inspection" if reasons else "visible"
            verified = ligatures.get((event.index,n))
            if verified is not None:
                end, evidence = verified
                record['verified_ligature'] = evidence
                continuations.update((i,record) for i in range(n+1,end))
            observations.append(record)
            issues.extend({"code": code, "event": event.index, "glyph": n,
                           "bbox": list(glyph.bbox)} for code in reasons)
    if page.first_annot is not None:
        issues.append({"code":"annotation_analysis_incomplete", "reason":"Annotation content lacks verified native/extractor attribution."})
    return {"observations": observations, "image_regions": images, "issues": issues,
            "seconds": time.monotonic()-started, "paint_events": len(events)}
