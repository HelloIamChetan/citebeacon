"""Lossless, local text chunking; no evidence admission or model dependencies."""
from __future__ import annotations

from dataclasses import dataclass
import re

CHUNKER = 'product-text-1.1'
COUNTING_METHOD = 'unicode-word-punctuation-1'
TOKEN = re.compile(r'\w+|[^\w\s]')
LINE = re.compile(r'[^\r\n]*(?:\r\n|\r|\n|$)')
HEADING = re.compile(r'[ \t]*(?:#{1,6}[ \t]+|\d+(?:\.\d+)*\.[ \t]+)\S[^\r\n]*')


class ChunkingError(ValueError):
    """Text could not be partitioned safely; correct input/settings and retry."""


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    oversized_heading: bool = False
    section: str | None = None


def token_count(text: str) -> int:
    return sum(1 for _ in TOKEN.finditer(text))


def verify_coverage(text: str, chunks: list[Chunk]) -> None:
    cursor = 0
    for chunk in chunks:
        if chunk.start != cursor or not cursor < chunk.end <= len(text):
            raise ChunkingError('Invalid chunk ranges; no report emitted. Check the chunker implementation.')
        if 0 < chunk.end < len(text) and text[chunk.end - 1:chunk.end + 1] == '\r\n':
            raise ChunkingError('Chunk boundary divides CRLF; check the chunker implementation.')
        cursor = chunk.end
    if cursor != len(text) or ''.join(text[c.start:c.end] for c in chunks) != text:
        raise ChunkingError('Chunk reconstruction failed; no report emitted. Check the chunker implementation.')


def _paragraph_ends(text: str, start: int, end: int) -> list[int]:
    ends = []
    blank = False
    for line in LINE.finditer(text, start, end):
        if line.start() == line.end():
            continue
        content = line.group().rstrip('\r\n')
        if content.strip(' \t') == '':
            blank = True
        elif blank:
            if line.start() > start:
                ends.append(line.start())
            blank = False
    return ends + [end]


def _small_units(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Refine an oversized paragraph into sentences, then counting-token runs."""
    units = []
    boundaries = [start + m.end() for m in re.finditer(r'[.!?](?:\s+|$)', text[start:end])]
    if not boundaries or boundaries[-1] != end:
        boundaries.append(end)
    for stop in boundaries:
        refs = list(TOKEN.finditer(text, start, stop))
        if len(refs) > limit:
            for offset in range(limit, len(refs), limit):
                cut = refs[offset].start()
                units.append((start, cut))
                start = cut
        if start < stop:
            units.append((start, stop))
        start = stop
    return units


def chunk_text(text: str, max_tokens: int = 256) -> list[Chunk]:
    """Partition decoded text; preserve sections and flag indivisible large headings."""
    if not isinstance(text, str):
        raise ChunkingError('Expected decoded text; decode the source before chunking.')
    if type(max_tokens) is not int or max_tokens < 1:
        raise ChunkingError('max_tokens must be a positive integer; choose 1 or greater.')
    headings = []
    for line in LINE.finditer(text):
        content = line.group().rstrip('\r\n')
        if line.start() == 0:
            content = content.removeprefix('\ufeff')
        if HEADING.fullmatch(content):
            headings.append((line.start(), line.end(), content.strip(' \t')))
    sections = []
    cursor = 0
    for index, (start, heading_end, label) in enumerate(headings):
        if index == 0 and text[:start].strip():
            sections.append((0, start, None, None))
            cursor = start
        end = headings[index + 1][0] if index + 1 < len(headings) else len(text)
        sections.append((cursor, end, heading_end, label))
        cursor = end
    if not headings and text:
        sections.append((0, len(text), None, None))
    chunks = []
    for start, end, heading_end, label in sections:
        if token_count(text[start:end]) <= max_tokens:
            chunks.append(Chunk(start, end, section=label))
            continue
        units = []
        if heading_end is not None:
            # Blank separators after a heading belong to the heading unit.
            heading_end += len(text[heading_end:end]) - len(text[heading_end:end].lstrip())
            units.append((start, heading_end))
            start = heading_end
        for stop in _paragraph_ends(text, start, end):
            if start < stop:
                if token_count(text[start:stop]) > max_tokens:
                    units.extend(_small_units(text, start, stop, max_tokens))
                else:
                    units.append((start, stop))
            start = stop
        pending = None
        count = 0
        for begin, stop in units:
            size = token_count(text[begin:stop])
            if pending is not None and count + size > max_tokens:
                chunks.append(Chunk(pending, begin, section=label))
                pending, count = None, 0
            if size > max_tokens:
                chunks.append(Chunk(begin, stop, oversized_heading=True, section=label))
            else:
                if pending is None:
                    pending = begin
                count += size
        if pending is not None:
            chunks.append(Chunk(pending, end, section=label))
    verify_coverage(text, chunks)
    return chunks
