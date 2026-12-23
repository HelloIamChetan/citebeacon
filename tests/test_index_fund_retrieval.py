"""Regression for category evidence lost below the hybrid cutoffs."""
import json
import sqlite3
import unittest

import numpy as np

from insurance_rag.pdf_reader import indexing


class FundRetrieval(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.vector = np.array([1, 0], dtype="<f4")
        texts = ["Large Cap, 4"] * 22 + [
            "Large & Mid Cap Fund, 49",
            "Which mutual fund is best in the large cap category? Small Cap Fund",
            "Ranked by ending balance for large-cap funds after withdrawals.",
            "Fund | Category | Annual growth\nOrchard Large Cap | Large Cap | 11",
            "Fund | Category | Annual growth\nValley Large Cap | Large Cap | 12",
            "Fund | Category | Annual growth\nVale Small Cap | Small Cap | 15",
        ]
        rows = []
        for n, text in enumerate(texts, 1):
            c = dict(text=text, pdf_page=7 if n >= 25 else 1,
                     type="table" if "|" in text else "prose", method="native", role="passage")
            rows.append((n, str(n), json.dumps(c), "null", "x", 5, self.vector.tobytes(), text, ""))
        indexing.index.store(self.db, rows)

    def test_category_peers_and_method(self):
        q = "which mutual fund is best in large cap category"
        ranked = indexing.index.ranks(self.db, q, self.vector)
        hits = indexing.fund_matches(self.db, q, ranked)
        self.assertEqual(set(hits[:2]), {26, 27})
        self.assertIn(25, hits[:5])
        self.assertNotIn(23, hits[:5])
        self.assertEqual(indexing.fund_matches(self.db, "best small-cap funds", ranked)[0], 28)

    def test_other_queries_keep_hybrid_order(self):
        ranked = [(2, 1, None), (1, None, 1)]
        for q in ("pear harvest", "large cap stocks", "compare large and mid-cap funds"):
            self.assertEqual(indexing.fund_matches(self.db, q, ranked), [2, 1])

    def test_allocation_headers_do_not_qualify_focused_funds(self):
        def add(n, title, columns, values):
            def cells(fields):
                return [dict(text=x, status="read") for x in fields]
            text = "\n".join([title, " | ".join(columns), " | ".join(values)])
            record = dict(type="table", pdf_page=2, text=text,
                          grid=dict(title=title, columns=cells(columns), rows=[cells(values)]))
            self.db.execute("INSERT INTO chunks(ordinal,record) VALUES (?,?)", (n, json.dumps(record)))
            self.db.execute("INSERT INTO terms(rowid,body) VALUES (?,?)", (n, text))

        add(31, "Portfolio", ["Fund Name", "Large Cap", "Mid Cap"], ["Fern Focused", "61", "20"])
        add(32, "Large Cap", ["Fund Name", "Fund rating"], ["Birch Large Cap", "★★★★★"])
        add(33, "Portfolio", ["Fund Name", "Category", "Large Cap"], ["Cedar Large Cap", "Focused", "60"])
        add(34, "Portfolio", ["Fund Name", "Large Cap"], ["Oak Large Cap", "80"])
        add(35, "Large Cap", ["Fund Name", "Fund rating"], ["Rose Large Cap", "★★★★"])
        add(36, "Large Cap", ["Fund Name", "Fund rating"], ["Valley Focused", "★★★★★"])
        query = "which mutual fund is best in large cap category"
        hits = indexing.fund_matches(self.db, query, [(31, 1, 1), (33, 2, 2)])
        self.assertEqual(hits[:2], [32, 35])
        self.assertNotIn(36, hits)
        self.assertNotIn(31, hits)
        self.assertNotIn(33, hits)
        self.assertTrue({26, 27, 32, 34}.issubset(hits[:5]))
        self.assertEqual(indexing.fund_matches(self.db, "best mid cap funds", [(31, 1, 1)]), [])

    def test_category_comparison_carries_every_row_across_pdfs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from insurance_rag.pdf_reader import chunks, indexed_answers as qa

        query = "which mutual fund is best in large cap category"
        groups = []
        expected = set()

        def cells(*values):
            return [dict(text=v, status="read") for v in values]

        for issue in ("A", "B", "C"):
            folder = Path(self.enterContext(TemporaryDirectory(dir="outputs"))).resolve()
            with sqlite3.connect(folder / indexing.index.DB) as db:
                records = []
                for n in range(1, 10):
                    name = f"Orchard {issue} Index {n}"
                    expected.add(name)
                    grid = dict(columns=cells("Fund name", "Fund rating"), title="Large Cap",
                                notes=[], rows=[cells(name, "★★★★")])
                    text = next(chunks.row_groups(grid))[2]
                    record = dict(text=text, pdf_page=n, type="table", grid=grid,
                                  method="native", role="review_only")
                    records.append((n, str(n), json.dumps(record), "null", "x", 5,
                                    self.vector.tobytes(), text, ""))
                indexing.index.store(db, records)
            db.close()
            hits = indexing.lookup(folder, query, self.vector, answering=True)
            groups.append(dict(name=issue, filename=issue+".pdf", id=issue, hits=hits))
        items, refs, omitted = qa.packet(query, groups)
        self.assertEqual({item["subject"] for item in items.values()}, expected)
        self.assertEqual(len(refs), 27)
        self.assertEqual(qa.named.top_rating_keys(items), list(items))
        instructions = json.loads(qa.render(query, items))["instructions"]
        self.assertIn(", ".join(items), instructions)
        subset = dict(items)
        subset["1"] = dict(items["1"], text=items["1"]["text"].replace("★★★★", "★★★☆"))
        self.assertEqual(qa.named.top_rating_keys(subset), list(items)[1:])
        self.assertFalse(omitted)
        with patch.object(qa.answers, "MAX_REQUEST", len(qa.render(query, items)) - 1):
            with self.assertRaisesRegex(qa.Problem, "comparison"):
                qa.packet(query, groups)

    def test_midcap_comparison_preserves_conflicts_under_request_limit(self):
        from unittest.mock import patch
        from insurance_rag.pdf_reader import chunks, indexed_answers as qa

        def hit(name, rating, notes=""):
            def cells(*values):
                return [dict(text=x, status="read") for x in values]
            grid = dict(title="Equity", columns=cells("Fund", "Fund rating", "1Y Rank"),
                        notes=[], rows=[cells(name, rating, notes)])
            return dict(text=next(chunks.row_groups(grid))[2], grid=grid, page=2, review=True)

        hits = [hit("123 Birch Midcap", "★★★★★", "a"*2500), hit("Birch Midcap Fund", "★★★★★"),
                hit("Birch Midcap", "★★★★"), hit("Oak Mid Cap", "★★★★★"),
                hit("Valley Large Mid Cap 250", "★★★★★"), hit("Equity: Mid Cap", "★★★★★"),
                hit("BSE 150 MidCap TRI", "★★★★★")]
        duplicate = hit("Birch Midcap fund", "★★★★★")
        duplicate["grid"]["columns"][1]["text"] = "VR rating"
        duplicate["text"] = duplicate["text"].replace("Fund rating", "VR rating")
        hits.append(duplicate)
        question = "which mutual fund is best in mid cap category"
        with patch.object(qa.answers, "MAX_REQUEST", len(qa.render(question, {}))+1800):
            items, _, _ = qa.packet(question, [dict(name="A", filename="A.pdf", id="A", hits=hits)])
        self.assertCountEqual([item["subject"] for item in items.values()],
                              ["Birch Midcap Fund", "Birch Midcap", "Oak Mid Cap"])

    def test_numbered_rating_duplicate_below_request_limit(self):
        from insurance_rag.pdf_reader import chunks, indexed_answers as qa

        def hit(name, rating):
            def cells(*values):
                return [dict(text=x, status="read") for x in values]
            grid = dict(title="Multi Cap", columns=cells("Fund", "Fund rating", "1Y Rank"),
                        notes=[], rows=[cells(name, rating, "-")])
            return dict(text=next(chunks.row_groups(grid))[2], grid=grid, page=2, review=True)

        hits = [hit("101 Lake Multicap", "★★★★★"), hit("Lake Multicap", "★★★★★"),
                hit("Oak Multi Cap", "★★★★"), dict(text="Fund ratings explained.", page=3, review=False)]
        items, _, _ = qa.packet("which mutual fund is best in multi cap category",
                                [dict(name="A", filename="A.pdf", id="A", hits=hits)])
        self.assertCountEqual([item.get("subject") for item in items.values()], ["Lake Multicap", "Oak Multi Cap", None])
