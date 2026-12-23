"""Uneven print columns and independent citations through the local reader."""
import json
from pathlib import Path
import tempfile
import unittest

import pymupdf as pdf

from insurance_rag.inspection_artifacts import ROOT
from insurance_rag.pdf_reader.chat import Reader, uid
from insurance_rag.pdf_reader.magazine import make_line, runs
from test_pdf_chat import FictionalProvider, request


def journal():
    with pdf.open() as doc:
        for n in range(3):
            page = doc.new_page(width=540, height=600)
            left = ["The riverside ferry closes at six on Friday.",
                    "Visitors can board near the old stone bridge.",
                    "Tickets are sold at both main entrances."]
            if n == 1:
                left[0] = "Except on holidays the riverside ferry closes early."
            right = ["The lighthouse is open in the mornings.",
                     "The west trail begins at the old mill.",
                     "Walk along the wall to the upper gate."]
            for i in range(3):
                page.insert_text((30, 60+16*i), left[i], fontsize=10)
                page.insert_text((290, 65+16*i), right[i], fontsize=10)
            page.insert_text((35, 390), "Subscribe now", fontsize=22)
            page.insert_text((35, 418), "Get a Bluebird bonus today.")
            page.insert_text((35, 590), "Private footer")
            if n == 2:
                page.insert_text((35, 325), "Secret overlay", render_mode=3)
        return doc.tobytes()


class Magazine(unittest.TestCase):
    def test_unmatched_line_breaks_the_quote(self):
        def line(n, value):
            y = n*12
            return make_line(0, n, [(token, (10+i*32, y, 39+i*32, y+12))
                                    for i, token in enumerate(value.split())])
        rows = [line(0, "The ferry is"), line(1, "not"), line(2, "suspended in winter")]
        excluded = []
        text, spans = runs(rows, [rows[0], rows[2]], pdf.Rect(0, 0, 320, 200), excluded)
        self.assertEqual([text[a:b] for a, b in spans], ["The ferry is", "suspended in winter"])
        self.assertEqual(excluded, [["line", [10, 12, 39, 24]]])

    def test_issue_search_and_citation(self):
        scratch = ROOT / "test-results/pdf-reader"
        scratch.mkdir(parents=True, exist_ok=True)
        reader = Reader(Path(tempfile.mkdtemp(dir=scratch)))
        self.addCleanup(reader.close)
        reader.provider = FictionalProvider()
        state = reader.state()
        cid, doc = state["cid"], uid()
        with reader.lock, reader.db:
            reader.configure(cid, state["settings"]["revision"], True, 1_000_000_000)
            reader.register(cid, uid(), [[doc, "River magazine.pdf"]])
            reader.upload(cid, doc, journal())
        reader.pool.submit(lambda: None).result()
        state = reader.state()
        issue, = state["docs"]
        self.assertEqual(issue["usable"], 2, issue)
        self.assertEqual(issue["ads"], [1, 2])
        self.assertEqual(issue["incomplete"], [1, 2])
        report, spans = reader.checked(reader.item(cid, doc))
        self.assertTrue(all(page["magazine"] for page in report["pages"][:2]))
        self.assertTrue(all("next" not in s and "prev" not in s for s in spans))
        self.assertNotRegex(json.dumps(spans), "Secret|Bluebird|Subscribe|Private footer")
        reader.ask(request(state, "When does the riverside ferry close on Friday?"))
        turn, = reader.state()["turns"]
        self.assertEqual(turn["status"], "Partial", turn)
        self.assertEqual({r["page"] for p in turn["parts"] for r in p["refs"]}, {1, 2})
        self.assertNotRegex(json.dumps(reader.provider.sent), "Secret|Bluebird|Subscribe|Private footer")
        meta, _ = reader.page(cid, state["tid"], doc, None, turn["id"], 0, 0)
        self.assertIn("riverside ferry", meta["citation"]["text"])

    def test_camera_pages(self):
        from insurance_rag.pdf_reader.isolation import inspect
        with pdf.open() as images, pdf.open() as doc:
            for title in ("A Friday at the river", "Subscribe now"):
                page = images.new_page(width=480, height=580)
                page.insert_text((30, 50), title, fontsize=22)
                for n in range(10):
                    page.insert_text((30, 100+n*30), "The riverside ferry departs from the old stone bridge.", fontsize=14)
                photo = page.get_pixmap(matrix=pdf.Matrix(2, 2))
                doc.new_page(width=480, height=580).insert_image(page.rect, pixmap=photo)
            article, ad = inspect(doc.tobytes())["pages"]
        self.assertTrue(article.get("ocr"), article)
        self.assertIn("riverside ferry", article["text"])
        self.assertIn("Advertisement", ad["skip"])
        self.assertNotIn("text", ad)

    def test_ocr_exclusions(self):
        import numpy as np
        from insurance_rag.pdf_reader.recognition import commercial, readable
        for line in ["Visit the old town", "Risk factors for altitude sickness",
                     "www.example.org", "To know more about the region"]:
            self.assertFalse(commercial([line]))
        self.assertTrue(commercial(["Mutual fund investments", "are subject to market risks"]))
        gray = np.full((36, 160, 3), 255, dtype=np.uint8)
        gray[:, ::2] = 245
        self.assertFalse(readable(gray, (0, 0, 160, 36), 3))
        gray[:, ::2] = 0
        self.assertFalse(readable(gray, (0, 0, 160, 8), 3))
        self.assertTrue(readable(gray, (0, 0, 160, 36), 3))

    def test_corroboration_requires_an_independent_story(self):
        from insurance_rag.pdf_reader.isolation import corroborate, skipped
        pages = [
            dict(page=1, title=[[0, 0, 10, 10]], text="Timeless watches crafted carefully"),
            dict(page=2, title=[[0, 0, 10, 10], [0, 11, 10, 21]], text="Journal\nGrowing better orchard fruit",
                 magazine=True, ocr=True, excluded=[]),
            dict(page=3, text="Cover story\nGrowing better orchard fruit"),
        ]
        corroborate(pages)
        self.assertNotIn("text", pages[0])
        self.assertEqual(pages[1]["text"], "Growing better orchard fruit")
        pages[2] = skipped(3, "Unsupported text for indexing")
        corroborate(pages, preflight=True)
        self.assertNotIn("text", pages[1])

    def test_ad_copy_and_editorial_idiom(self):
        from insurance_rag.pdf_reader.magazine import remove_pitches
        from insurance_rag.pdf_reader.recognition import commercial
        for line in ["Give us a missed call", "Investor education and awareness",
                     "Introducing a premium range of garden tools"]:
            self.assertTrue(commercial([line]))
        self.assertFalse(commercial(["Introducing the new editor"]))
        def row(n, text):
            return make_line(n, 0, [(text, (10, n*14, 110, n*14+12))])
        rows = [row(0, "Growers subscribe to the view that soil matters."),
                row(1, "To learn more, subscribe to"), row(2, "The garden journal."),
                row(3, "Orchard updates")]
        excluded = []
        self.assertEqual(remove_pitches(rows, rows, excluded), [rows[0], rows[-1]])
        self.assertEqual(len(excluded), 2)
