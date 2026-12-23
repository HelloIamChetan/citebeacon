"""Offline checks with fictional passages and small vectors."""
import sqlite3
import unittest
from unittest.mock import Mock

import numpy as np

from insurance_rag.pdf_reader.magazine_index import ContextError, prepare, ranks, store


class MagazineIndexTests(unittest.TestCase):
    def test_context_and_overflow(self):
        c = dict(text="Row with [sign?]", section=None, inferred_article={"id": "guess"}, article=None)
        encoder = Mock()
        encoder.encode.return_value = ([1, 2, 3], [])
        self.assertEqual(prepare(c, encoder), (c["text"], 3, ""))
        c.update(inferred_article=None, article=dict(fields={
            k: dict(value=k) for k in ("title", "subtitle", "category")}))
        encoder.encode.side_effect = [ContextError(520, 512), ([1, 2], [])]
        self.assertEqual(prepare(c, encoder), (c["text"], 2, ""))
        encoder.encode.side_effect = ContextError(600, 512)
        self.assertEqual(prepare(c, encoder), (None, 600, ""))

    def test_both_legs_and_keyword_only(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        vector = np.array([1, 0], dtype="<f4")
        rows = [(1, "a", "{}", "null", "x", 5, vector.tobytes(), "orchard harvest", ""),
                (2, "b", "{}", "null", None, 600, None, "orchard stock", "")]
        store(db, rows)
        self.assertEqual(ranks(db, "orchard", vector), [(1, 1, 1), (2, None, 2)])
        self.assertEqual(ranks(db, "fruit", vector), [(1, 1, None)])

    def test_group_shared_context_and_backfill(self):
        from insurance_rag.pdf_reader.magazine_index import display_groups

        records = {n: dict(ordinal=n, chunk_id=str(n), pdf_page=7, article={"id": "a"},
                           inferred_article=None, section=None, type="prose", text=f"Body {n}",
                           role="passage", method="native", quality_flags=[],
                           previous_chunk_id=str(n-1), next_chunk_id=str(n+1))
                   for n in range(1, 10)}
        records[4]["section"] = {"id": "other"}
        records[5]["article"] = {"id": "b"}
        records[6].update(article=None, inferred_article={"id": "b"})
        records[7]["text"] = "Body 1"
        records[8]["pdf_page"] = 8
        ranked = [(n, n, None) for n in records]
        groups = list(display_groups(records, ranked))
        self.assertEqual(groups[0], [("Match", 1, False), ("After", 2, False)])
        self.assertEqual(groups[1], [("Match", 3, False), ("Before", 2, True)])
        self.assertEqual(groups[2:], [[("Match", n, False)] for n in (4, 5, 6)])
        self.assertEqual(list(display_groups(records, ranked, 6))[-1], [("Match", 8, False)])
        self.assertEqual(list(display_groups(records, ranked[1:], 1)),
                         [[("Match", 2, False), ("Before", 1, False), ("After", 3, False)]])

    def test_complete_grid_with_warnings(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from insurance_rag.pdf_reader.magazine_index import show_chunk

        body = "Metric | FY26\n" + "Cost | [unread]\n" * 30 + "Margin | 5 [sign?]"
        grid = dict(ordinal=4, pdf_page=8, type="table", role="review_only", method="openai_vision",
                    grid={"ref": "figures/0"}, quality_flags=["review_only"], article=None,
                    section=None, text=body)
        with redirect_stdout(StringIO()) as output:
            show_chunk(grid, dict(sentences=0, cells=1, label=False), "issue.pdf", "Match", (1, None))
        for expected in (body, "unverified", "Check grid alignment", "1 cells", "issue.pdf#page=8"):
            self.assertIn(expected, output.getvalue())
