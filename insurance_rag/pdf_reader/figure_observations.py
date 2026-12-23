"""Private worker observations for structured figures, never plain text."""

import re

import pymupdf as pdf


NUMBER = re.compile(r"[+−–↑↓()₹$`%.,0-9/ -]{1,32}")
HEADER = re.compile(r"(?:[A-Za-z]{1,16}(?:/[A-Za-z]+)?|\([₹`%$]|cr\)|[A-Za-z]+\d{2,4})")


def interior(rect, box):
    return (
        rect.contains(box)
        and not box.is_empty
        and 0.05 * rect.height <= box.y0 < box.y1 <= 0.95 * rect.height
    )


def native(rect, primary):
    components = []
    for row in primary:
        if not row.horizontal:
            continue
        for word, coords in row.words:
            box = pdf.Rect(coords)
            if not interior(rect, box):
                continue
            number = bool(NUMBER.fullmatch(word))
            if not number and not (box.height <= 13 and HEADER.fullmatch(word)):
                continue
            components.append(dict(text=word, box=list(box), numeric=number))
    return components
