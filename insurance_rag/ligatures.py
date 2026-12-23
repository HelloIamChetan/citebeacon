"""Bounded, read-only attribution of Latin ligature shapes."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import time
import unicodedata

import numpy as np
import pymupdf as pdf

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m = pdf.mupdf
LATIN_SEQUENCES = tuple(
    ''.join(chr(int(part, 16)) for part in unicodedata.decomposition(chr(codepoint)).split()[1:])
    for codepoint in range(0xFB00, 0xFB07)
)
LEGACY_SEQUENCES = ('ff', 'fi', 'fl', 'ffi')
COMPONENT_CODEPOINTS = set(map(ord, ''.join(LATIN_SEQUENCES)))
LIGATURE_POLICY = {
    'sequences': list(LATIN_SEQUENCES),
    'component_outline_sequences': list(LEGACY_SEQUENCES),
    'minimum_overlap_without_shaping': .95,
    'minimum_overlap_with_shaping': .70,
    'max_embedded_font_bytes': 2 * 1024 * 1024,
    'mask_dpi': 300,
    'font_size_pt': 24,
    'advance_ratio': [.9, 1.1],
    'max_document_pages': 128,
    'max_inventory_items': 250_000,
    'max_shape_checks_per_page': 128,
}


def span_items(span):
    wrapped = m.FzTextSpan(span)
    return wrapped, [wrapped.items(i) for i in range(span.len)]


def item_groups(glyph_ids):
    start = 0
    while start < len(glyph_ids):
        end = start + 1
        if glyph_ids[start] >= 0:
            while end < len(glyph_ids) and glyph_ids[end] < 0:
                end += 1
        yield start, end
        start = end


class ComponentInventory(m.FzDevice2):
    """Observe single-codepoint components in exact, retained font objects."""

    def __init__(self, wanted, deadline):
        super().__init__()
        self.use_virtual_fill_text()
        self.wanted = wanted
        self.deadline = deadline
        self.count = 0
        self.complete = True
        self.components = defaultdict(lambda: defaultdict(set))
        self.mappings = defaultdict(lambda: defaultdict(set))

    def fill_text(self, ctx, text, ctm, colorspace, color, alpha, params):
        span = text.head
        while span and self.complete:
            self.count += span.len
            if (self.count > LIGATURE_POLICY['max_inventory_items']
                    or time.monotonic() > self.deadline):
                self.complete = False
                return
            token = int(span.font.this)
            if token in self.wanted:
                _, items = span_items(span)
                for start, end in item_groups([item.gid for item in items]):
                    item = items[start]
                    if item.gid < 0:
                        continue
                    sequence = tuple(part.ucs for part in items[start:end])
                    self.mappings[token][item.gid].add(sequence)
                    if end == start+1 and item.ucs in COMPONENT_CODEPOINTS:
                        self.components[token][item.ucs].add(item.gid)
            span = span.next


def reference_mask(font, glyph_ids):
    text = m.fz_new_text()
    size = LIGATURE_POLICY['font_size_pt']
    scale = LIGATURE_POLICY['mask_dpi'] / 72
    origin = 20.0
    for gid in glyph_ids:
        m.fz_show_glyph(text, font, m.FzMatrix(size, 0, 0, -size, origin, 40),
                       gid, 32, 0, 0, 0, 0)
        origin += size * m.fz_advance_glyph(font, gid, 0)
    transform = m.FzMatrix(scale, 0, 0, scale, 0, 0)
    bounds = m._mupdf.ll_fz_bound_text(text.m_internal,None,transform.internal())
    width,height = 667,313
    if not (0 < bounds.x0 < bounds.x1 < width and 0 < bounds.y0 < bounds.y1 < height):
        return None
    rgb = m.FzColorspace(m.FzColorspace.Fixed_RGB)
    pix = m.fz_new_pixmap_with_bbox(rgb,m.FzIrect(0,0,width,height),m.FzSeparations(),0)
    pix.fz_clear_pixmap_with_value(255)
    draw = m.fz_new_draw_device(m.FzMatrix(), pix)
    m.fz_fill_text(draw, text, transform,
                   rgb, (0, 0, 0), 1, m.FzColorParams())
    m.fz_close_device(draw)
    return np.frombuffer(pix.fz_pixmap_samples_memoryview(), dtype=np.uint8).reshape(
        pix.h(), pix.w(), 3).min(axis=2) <= 127


def font_bytes(raw_font):
    buffer = raw_font.buffer
    if (raw_font.subfont != 0 or raw_font.flags.ft_substitute
            or not buffer or buffer.len > LIGATURE_POLICY['max_embedded_font_bytes']):
        return None
    data = m.ll_fz_buffer_storage_memoryview(buffer, False)
    if data[:4] not in (b'\x00\x01\x00\x00', b'OTTO'):
        return None
    return data


class ShapedGlyphs(m.FzDevice2):
    """Capture layout output only when it uses the exact supplied font face."""

    def __init__(self, source):
        super().__init__()
        self.use_virtual_fill_text()
        self.source = source
        self.spans = []

    def fill_text(self, ctx, text, ctm, colorspace, color, alpha, params):
        span = text.head
        while span:
            same_font = font_bytes(span.font) == self.source
            _, items = span_items(span)
            self.spans.append((same_font, span.wmode, [(item.gid, item.ucs) for item in items]))
            span = span.next


def matches_shaped_glyph(font, glyph_id, sequence, components):
    data = font_bytes(font.m_internal)
    if data is None or any(m.fz_encode_character(font, ord(char)) != component
                           for char, component in zip(sequence, components)):
        return False
    # The sequence comes from LATIN_SEQUENCES and can be inserted as HTML text.
    source = bytes(data)
    try:
        story = pdf.Story(
            f'<p>{sequence}</p>',
            user_css='@font-face {font-family: embedded; src: url(probe.ttf);}'
                     ' body {font-family: embedded; font-size: 24pt;} p {margin: 0;}',
            archive=pdf.Archive((source, 'probe.ttf')),
        )
        more, _ = story.place(pdf.Rect(0, 0, 300, 120))
        if more:
            return False
        shaped = ShapedGlyphs(source)
        m.fz_draw_story(story.this, shaped, m.FzMatrix())
    except (ValueError, RuntimeError):
        return False
    expected = [(glyph_id, ord(sequence[0]))]
    expected.extend((-1, ord(char)) for char in sequence[1:])
    return shaped.spans == [(True, 0, expected)]


def check_shape(inventory, glyph, sequence, deadline):
    token, gid = glyph.font_token, glyph.glyph_id
    letters = tuple(map(ord, sequence))
    if inventory.mappings[token].get(gid) != {letters}:
        return None
    font = m.FzTextSpan(glyph.text.m_internal.head).font()
    label = m.ll_fz_get_glyph_name2(font.m_internal, gid)
    names = ['longs' if char == 'ſ' else char for char in sequence]
    if label not in {sequence, '_'.join(names)}:
        return None
    components = []
    for char, name in zip(sequence, names):
        options = inventory.components[token][ord(char)]
        if len(options) != 1:
            return None
        component = next(iter(options))
        if (inventory.mappings[token][component] != {(ord(char),)}
                or m.ll_fz_get_glyph_name2(font.m_internal, component) != name):
            return None
        components.append(component)
    advances = [m.fz_advance_glyph(font, k, 0) for k in [gid,*components]]
    if not all(0 < width <= 1.5 for width in advances):
        return None
    ratio = advances[0] / sum(advances[1:])
    lower, upper = LIGATURE_POLICY['advance_ratio']
    if not lower <= ratio <= upper:
        return None
    actual, expected = reference_mask(font, [gid]), reference_mask(font, components)
    if actual is None or expected is None:
        return None
    union = np.count_nonzero(actual | expected)
    overlap = np.count_nonzero(actual & expected) / union if union else 0
    if sequence in LEGACY_SEQUENCES and overlap >= LIGATURE_POLICY['minimum_overlap_without_shaping']:
        method = 'component_outline'
    elif (overlap >= LIGATURE_POLICY['minimum_overlap_with_shaping']
          and time.monotonic() < deadline
          and matches_shaped_glyph(font, gid, sequence, components)
          and time.monotonic() < deadline):
        method = 'embedded_font_shaping'
    else:
        return None
    return {'sequence':sequence,'overlap':float(overlap),'advance_ratio':ratio,
            'component_glyph_ids':components,'method':method}


def verify_ligatures(page, events, deadline):
    candidates = []
    for event in events:
        if event.kind != 'fill_text':
            continue
        for start,end in item_groups([g.glyph_id for g in event.glyphs]):
            if end-start not in (2,3):
                continue
            glyph, *continuations = event.glyphs[start:end]
            if (glyph.glyph_id < 0 or glyph.writing_mode != 0 or any(
                    item.glyph_id != -1 or item.span_index != glyph.span_index
                    or item.matrix != glyph.matrix for item in continuations)):
                continue
            sequence = ''.join(chr(item.codepoint) if 0 <= item.codepoint <= 0x10ffff else '\ufffd'
                               for item in [glyph,*continuations])
            if sequence in LIGATURE_POLICY['sequences']:
                candidates.append((event.index,start,end,glyph,sequence))
    if not candidates or len(page.parent) > LIGATURE_POLICY['max_document_pages']:
        return {}
    # The candidates keep their native fonts alive while the document is inventoried.
    inventory = ComponentInventory({g.font_token for _,_,_,g,_ in candidates}, deadline)
    for source_page in page.parent:
        m.fz_run_page(source_page.this, inventory, m.FzMatrix(), m.FzCookie())
        if not inventory.complete:
            return {}
    verified, cache = {}, {}
    for event,start,end,glyph,sequence in candidates:
        if time.monotonic() > deadline:
            break
        key = (glyph.font_token,glyph.glyph_id,sequence)
        if key not in cache:
            if len(cache) >= LIGATURE_POLICY['max_shape_checks_per_page']:
                break
            cache[key] = check_shape(inventory,glyph,sequence,deadline)
        if cache[key] is not None:
            verified[event,start] = (end,cache[key])
    return verified
