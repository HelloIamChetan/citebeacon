"""Focused phase-one checks with fictional input, independent of the reader DB."""

import json
from pathlib import Path
import tempfile
import unittest

import pymupdf as pdf

from insurance_rag.pdf_reader import parse
from insurance_rag.pdf_reader.editorial import classify
from insurance_rag.pdf_reader.layout import TIMEOUT
from insurance_rag.inspection_artifacts import ROOT, file_digest


def garden():
    with pdf.open() as doc:
        page = doc.new_page(width=450, height=550)
        page.insert_text((30, 45), "Summer borders", fontsize=24)
        page.insert_text((30, 78), "Words: Mira Sen | Photos: Hari Das")
        page.insert_text((30, 110), "North beds need shade after noon.")
        page.insert_text((30, 141), "Continued on page 3")
        page = doc.new_page(width=450, height=550)
        page.draw_rect((20, 30, 420, 500), fill=(0.9, 0.9, 0.9))
        page.insert_text((45, 70), "Advertisement")
        page.insert_text((45, 95), "Buy Bluebird seeds.")
        page = doc.new_page(width=450, height=550)
        page.insert_text((30, 50), "Continued from page 1")
        page.insert_text((30, 88), "Water the herbs in the evening.")
        page.draw_rect((20, 260, 420, 510), fill=(0.9, 0.9, 0.9))
        page.insert_text((45, 300), "Shop now")
        page.insert_text((45, 345), "Bluebird seeds for sale.")
        for text in ("Call 1800 555 1234", "Photo: example.org"):
            page = doc.new_page(width=450, height=550)
            page.draw_rect((5, 130, 445, 540), fill=(0.1, 0.2, 0.3))
            page.insert_text((30, 45), "Gardens at night")
            page.insert_text((30, 85), text)
        return doc.tobytes()


class ExportTests(unittest.TestCase):
    def test_isolated_parse_to_files(self):
        raw = garden()
        report = parse.inspect(raw)
        self.assertEqual(
            [classify(r)["label"] for r in report["pages"]],
            ["editorial", "advertisement", "mixed", "suspect", "editorial"],
        )
        root = ROOT / "test-results/pdf-reader"
        root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(dir=root))
        dest, manifest, receipt = parse.publish(raw, "fiction.pdf", report, directory)
        self.assertEqual(file_digest(dest / "manifest.json"), receipt["manifest"])
        for name, sha in manifest["artifacts"].items():
            self.assertEqual(file_digest(dest / name), sha)
            self.assertNotIn("Bluebird", (dest / name).read_text())
        doc = json.loads((dest / "document.json").read_text())
        self.assertEqual(doc["articles"][0]["pages"], [1, 3])
        self.assertEqual(doc["articles"][0]["fields"]["authors"]["value"], ["Mira Sen"])
        self.assertIn("Water the herbs", (dest / "document.md").read_text())
        self.assertEqual(doc["pages"][3]["classification"]["action"], "withhold")
        self.assertEqual(doc["pages"][4]["status"], "ready")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            parse.publish(raw + b"x", "fiction.pdf", report, directory)
        self.assertEqual(json.loads((directory / (doc["version"] + ".json")).read_bytes()), receipt)
        report["pages"][0] = dict(skip=TIMEOUT, vision=False, page=1)
        retry = parse.make_document(report, doc["collection"])
        self.assertEqual(retry["pages"][0]["status"], "failed")
        self.assertIsNone(retry["pages"][2]["blocks"][0]["article"])
        self.assertIn("Water the herbs", retry["pages"][2]["text"])
        self.assertNotEqual(doc["parse_id"], retry["parse_id"])

    def test_unrelated_articles_and_conflicting_months(self):
        def page(n, month):
            lines = [
                ("Issue: " + month + " 2026", 11),
                ("Summer gardens", 30),
                ("By Mira Sen", 11),
                ("Water early in the morning.", 11),
                ("Winter flowers", 30),
                ("These bulbs bloom in winter.", 11),
            ]
            return dict(
                page=n,
                width=440,
                height=550,
                method="native",
                vision=False,
                excluded=[],
                visual=dict(ink=0.03, image=0),
                lines=[
                    dict(box=[30, 15 + i * 55, 260, 15 + i * 55 + h], start_run=True, text=t)
                    for i, (t, h) in enumerate(lines)
                ],
            )

        report = dict(
            pages=[page(1, "May"), page(2, "June")],
            count=2,
            source="fiction",
            worker="fixture",
            policy="fixture",
        )
        doc = parse.make_document(report, "fiction")
        self.assertEqual(doc["fields"]["issue_date"]["status"], "ambiguous")
        self.assertEqual(doc["articles"][0]["fields"]["authors"]["value"], ["Mira Sen"])
        self.assertIsNone(doc["articles"][1]["fields"]["authors"]["value"])
        report["pages"][1]["lines"][0]["box"][0] = -500
        doc = parse.make_document(report, "fiction")
        self.assertEqual(doc["fields"]["issue_date"]["value"], "2026-05")
        self.assertEqual(doc["pages"][1]["status"], "failed")
        self.assertEqual(len(doc["articles"]), 2)

    def test_closing_writer_stops_before_next_feature(self):
        def page(n, lines):
            return dict(
                page=n,
                width=450,
                height=620,
                method="native",
                vision=False,
                excluded=[],
                visual=dict(ink=0.03, image=0),
                lines=[dict(box=[35, y, 253, y + h], start_run=True, text=t) for y, h, t in lines],
            )

        opening = page(
            1,
            [
                (50, 30, "Growing sunflowers"),
                (105, 12, "Summer garden borders require patient watering"),
                (145, 12, "Garden borders need deep roots and shelter"),
            ],
        )
        closing = page(
            2,
            [
                (45, 12, "and patient watering throughout the summer."),
                (88, 12, "Garden borders can shelter other plants too."),
                (122, 12, "By Mira Sen"),
                (350, 30, "Spring bulbs"),
                (410, 12, "By Sam Lee"),
            ],
        )
        report = dict(pages=[opening, closing], count=2, source="fiction", worker="fixture", policy="fixture")
        doc = parse.make_document(report, "fiction")
        first, second = doc["articles"]
        self.assertEqual(first["reading_pages"], [1, 2])
        self.assertEqual(first["suggested_authors"]["value"], ["Mira Sen"])
        self.assertIsNone(first["fields"]["authors"]["value"])
        self.assertEqual(second["fields"]["authors"]["value"], ["Sam Lee"])
        self.assertFalse(set(doc["continuations"][0]["target_blocks"]) & set(second["blocks"]))
        closing["page"] = 3
        report.update(pages=[opening, dict(page=2, skip=TIMEOUT), closing], count=3)
        self.assertFalse(parse.make_document(report, "fiction")["continuations"])

    def test_sparse_table_and_chart_evidence(self):
        f = parse.figures

        def item(x, y, text):
            return dict(box=[x - 12, y - 4, x + 12, y + 4], text=text, numeric=True)

        page = dict(method="native", page=2)
        labels = [item(60, 70, "Plant"), item(220, 57, "Growth (%)")]
        labels.extend(item(x, 70, t) for x, t in zip((140, 220, 300), ("May ‘21", "May ‘22", "May ‘23")))
        labels.extend(item(60, y, t) for y, t in zip((86, 102, 118), ("Fern", "Tulip", "Rose")))
        numbers = [
            item(x, y, str(x + y)) for x in (140, 220, 300) for y in (86, 102, 118) if (x, y) != (220, 102)
        ]
        grid = f.dated(page, numbers, labels)
        self.assertEqual([c["text"] for c in grid["rows"][1]], ["Tulip", "242", None, "402"])
        self.assertEqual(grid["rows"][1][2]["status"], "unread")
        page["method"] = "ocr"
        headings = [item(70, 50, "Growth <5%"), item(210, 50, "Growth >5%")]
        periods = [item(140, 80 + 20 * i, "FY2%d-2%d" % (i, i + 1)) for i in range(3)]
        numbers = [item(x, y, t) for x, t in ((70, "-2.1"), (210, "4.5")) for y in (80, 100, 120)]
        self.assertIsNone(f.paired_chart(page, numbers, periods))
        chart = f.paired_chart(page, numbers, periods + headings)
        self.assertTrue(chart["rows"][0][1]["sign_unverified"])
        self.assertIn("-2.1 † | 4.5 †", "\n".join(parse.render_figure(chart)))
        numbers.append(item(70, 80, "2.1"))
        self.assertIsNone(f.paired_chart(page, numbers, periods + headings)["rows"][0][1]["text"])


class VisionExportTests(unittest.TestCase):
    def report(self):
        import base64

        return dict(
            count=2,
            source="fiction",
            policy="fixture",
            worker="fixture",
            pages=[
                dict(
                    page=i,
                    vision=False,
                    width=450,
                    height=620,
                    route="native_mismatch",
                    cover=False,
                    image=base64.b64encode(b"masked").decode(),
                    visual=dict(image=0.5, ink=0.2),
                    excluded=[],
                )
                for i in (1, 2)
            ],
        )

    def response(self, caption="Weekly growth"):
        transcript = dict(
            classification="editorial",
            partial=False,
            continuation=False,
            blocks=[
                dict(role="title", text="Summer borders"),
                dict(role="credit", text="By Mira Sen"),
                dict(role="paragraph", text="Give seedlings water before noon."),
            ],
            figures=[
                dict(
                    title=caption,
                    kind="chart",
                    columns=["Plant", "Growth (%)"],
                    rows=[["Ivy", "-2.5"], ["Mint", ""]],
                )
            ],
        )
        msg = dict(
            type="message",
            status="completed",
            role="assistant",
            content=[dict(type="output_text", text=json.dumps(transcript))],
        )
        return dict(
            status="completed",
            model="gpt-6-luna",
            usage=dict(
                input_tokens=300,
                output_tokens=100,
                input_tokens_details=dict(cached_tokens=100, cache_write_tokens=120),
            ),
            output=[msg],
        )

    def run_fake(self, report, send, budget=900_000_000):
        import os
        from unittest.mock import patch

        root = ROOT / "test-results/pdf-reader"
        root.mkdir(parents=True, exist_ok=True)
        with patch.dict(os.environ, OPENAI_API_KEY="fixture"), tempfile.TemporaryFile(dir=root) as ledger:
            run = parse.vision_parse.Run("fiction", 2, budget, ledger)
            run.process(report, send)
            ledger.seek(0)
            self.assertEqual(len(ledger.readlines()), 2 * len(run.calls))
        return parse.make_document(report, "fiction")

    def test_transcription_cost_provenance_and_promotion(self):
        report = self.report()

        def send(body):
            request = json.loads(body)
            self.assertFalse(request["store"])
            self.assertEqual(request["tools"], [])
            self.assertEqual(len(request["input"][0]["content"]), 1)
            self.assertNotIn("fiction", str(body))
            return self.response("Advertisement" if report["pages"][1]["vision"] else "Weekly growth")

        doc = self.run_fake(report, send)
        self.assertEqual(doc["api"]["cost_nano_usd"], 148000)
        self.assertEqual(doc["articles"][0]["fields"]["authors"]["status"], "review_only")
        self.assertEqual(doc["pages"][0]["figures"][0]["rows"][1][1]["status"], "unread")
        self.assertIsNone(doc["pages"][0]["blocks"][0]["box"])
        self.assertFalse(doc["pages"][1]["blocks"])
        self.assertIn("| Ivy | -2.5 † |", parse.markdown(doc).decode())
        self.assertNotIn("base64", json.dumps(doc))

    def test_unknown_charge_and_no_retry(self):
        def fail(body):
            raise TimeoutError

        doc = self.run_fake(self.report(), fail, 300_000_000)
        self.assertEqual(len(doc["api"]["calls"]), 1)
        self.assertEqual(doc["api"]["unknown"], 1)
        self.assertEqual(doc["api"]["ceiling_nano_usd"], 300_000_000)
        self.assertIn("limit", doc["pages"][1]["reason"])

    def test_incomplete_reply_is_not_retried(self):
        def incomplete(body):
            return dict(self.response(), status="incomplete")

        doc = self.run_fake(self.report(), incomplete)
        self.assertEqual(len(doc["api"]["calls"]), 2)
        self.assertTrue(all(p["status"] == "failed" for p in doc["pages"]))
        self.assertFalse(doc["articles"])
        self.assertEqual(doc["api"]["unknown"], 0)

    def test_hidden_page_and_unresolved_ad_never_offered(self):
        with pdf.open() as source:
            page = source.new_page()
            page.insert_text((40, 65), "Hidden fictional words", render_mode=3)
            page = source.new_page()
            page.insert_text((40, 65), "Advertisement")
            page.insert_text((40, 110), "Fictional invitation")
            report = parse.inspect(source.tobytes(), plan=True)
        self.assertTrue(all(p.get("skip") and "image" not in p for p in report["pages"]))

    def test_masks_cover_edges_and_interior(self):
        import base64
        from insurance_rag.pdf_reader.parse_worker import raster

        with pdf.open() as source:
            page = source.new_page(width=400, height=400)
            page.draw_rect(page.rect, fill=(0, 0, 0))
            pixels = pdf.Pixmap(base64.b64decode(raster(page, [[120, 100, 270, 290]])))
        for x, y in [(12, 800), (1870, 600), (900, 30), (480, 1880), (1000, 950)]:
            self.assertTrue(min(pixels.pixel(x, y)) > 245)
        self.assertLess(max(pixels.pixel(400, 400)), 10)

    def test_bad_grid_withholds_grid_only_and_keeps_screening(self):
        report = self.report()

        def malformed(body):
            result = self.response("Shop now" if report["pages"][1]["vision"] else "Growth")
            part = result["output"][0]["content"][0]
            data = json.loads(part["text"])
            data["figures"][0]["rows"][0].pop()
            part["text"] = json.dumps(data)
            return result

        doc = self.run_fake(report, malformed)
        first, second = doc["pages"]
        self.assertIn("Give seedlings", first["text"])
        self.assertEqual(first["figures"], [])
        self.assertIn("figure_unresolved", first["flags"])
        self.assertFalse(second["blocks"])

    def test_chart_title_on_continuation_is_not_a_new_article(self):
        report = self.report()

        def send(body):
            result = self.response()
            if report["pages"][1]["vision"]:
                part = result["output"][0]["content"][0]
                data = json.loads(part["text"])
                data.update(
                    continuation=True,
                    blocks=[
                        dict(role="paragraph", text="and give seedlings water before noon."),
                        dict(role="title", text="Weekly growth"),
                    ],
                )
                part["text"] = json.dumps(data)
            return result

        doc = self.run_fake(report, send)
        self.assertEqual(len(doc["articles"]), 1)
        self.assertEqual(doc["articles"][0]["reading_pages"], [1, 2])
        self.assertNotIn("Apple Vision", parse.markdown(doc).decode())
