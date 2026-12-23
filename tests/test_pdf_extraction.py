import sqlite3
import unittest
from unittest.mock import patch

from pdf_fiction import disclosure_pages, magazine
from insurance_rag.pdf_reader import isolation
from insurance_rag.pdf_reader.isolation import inspect, preview


class PrintChecks(unittest.TestCase):
    def test_print_issue(self):
        raw = magazine()
        first, disputed, clipped, ad = inspect(raw)["pages"]
        self.assertEqual(first["text"], "North garden\nGates close at six.\nLast entry at four.\n"
                                        "South garden\nGates close at five.\nFridays only.")
        self.assertEqual(first["regions"], [[0, 52], [53, 100]])
        self.assertEqual([kind for kind, _ in first["excluded"]], ["outside"] * 8)
        self.assertEqual(disputed["skip"], "Ambiguous column order")
        self.assertEqual(clipped["skip"], "Text crosses the crop edge")
        self.assertEqual(ad["text"], "Garden journal")
        self.assertEqual(ad["regions"], [[0, 14]])
        self.assertIn(["advertisement", [30, 180, 410, 280]], ad["excluded"])
        self.assertEqual(ad["excluded"][0][0], "image")
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(text)")
        db.executemany("INSERT INTO pages(rowid,text) VALUES(?,?)",
                       [(p["page"], p["text"]) for p in (first, disputed, clipped, ad) if "text" in p])
        self.assertEqual(db.execute("SELECT rowid FROM pages('Fridays')").fetchall(), [(1,)])
        self.assertEqual(db.execute("SELECT rowid FROM pages('PRESS OR Winter OR tours OR Advertisement OR Bluebird OR seeds')").fetchall(), [])
        self.assertEqual(preview(raw, 1)[:2], (752, 518))

    def test_disclosure_boundaries(self):
        full, mixed, editorial, sidebar = inspect(disclosure_pages())["pages"]
        self.assertEqual(full["skip"], "Advertisement only")
        self.assertEqual(mixed["skip"], "Advertisement without a clear boundary")
        self.assertEqual(editorial["text"].splitlines(), [
            "Advertisement in the 1950s", "Promotion: how to ask your boss",
            "The council approved a", "promotion.", "A public festival",
            "sponsored by the council", "Presented by the City Orchestra", "Summer concerts"])
        self.assertEqual(sidebar["text"], "New garden trail")
        self.assertEqual(sidebar["excluded"], [["advertisement", [215, 25, 410, 150]]])

    def test_hidden_overlay_skips_only_that_page(self):
        pages = inspect(magazine(hidden=True))["pages"]
        self.assertIn("North garden", pages[0]["text"])
        self.assertEqual(pages[3], {"page": 4, "excluded": [],
                                    "skip": "Hidden text or visibility could not be verified"})

    def test_policy_change_rechecks_the_entire_issue(self):
        raw = b"fictional input"
        manifest = dict(source=isolation.digest(raw), count=148, policy=isolation.POLICY)

        def run(raw, page=0, **kwargs):
            result = isolation.skipped(page, "No supported text") if page else manifest
            return isolation.canonical(result), "worker"

        previous = dict(manifest, worker="worker", policy="print-columns-4",
                        pages=[isolation.skipped(n, "Former page limit" if n > 128 else "Old verdict")
                               for n in range(1, 149)])
        with patch.object(isolation, "run", side_effect=run) as worker:
            report = inspect(raw, previous)
        self.assertEqual([c.args[1] for c in worker.call_args_list[1:]], list(range(1, 149)))
        self.assertEqual(report["pages"], [isolation.skipped(n, "No supported text")
                                           for n in range(1, 149)])

        report["pages"][142] = isolation.skipped(143, isolation.TIMEOUT)
        with patch.object(isolation, "run", side_effect=run) as worker:
            recovered = inspect(raw, report)
        self.assertEqual([c.args[1] for c in worker.call_args_list[1:]], [143])
        self.assertEqual(recovered["pages"][142]["skip"], "No supported text")
