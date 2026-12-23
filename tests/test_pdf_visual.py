"""Visual questions with a fictional PDF and local indexing and a simulated image provider."""
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag.inspection_artifacts import ROOT
from insurance_rag.pdf_reader import answers, visual
from insurance_rag.pdf_reader.chat import Reader, uid
from insurance_rag.pdf_reader.library import Problem
from pdf_fiction import site
from test_pdf_chat import request


class ImageProvider:
    def __init__(self):
        self.sent = []

    def send(self, body):
        self.sent.append(json.loads(body))

    def receive(self, pending):
        return {"answer": "Friday hours are shown."}, dict(input_tokens=900, output_tokens=50)


class VisualJourney(unittest.TestCase):
    def test_distinct_topics(self):
        pages = [dict(text="Rainfall totals") for _ in range(8)] + [dict(text="Sunshine hours")]
        ranked = list(range(1, 10))
        order, missing, limit = visual.candidates("Compare rainfall totals and sunshine hours",
                                                  pages, ranked)
        self.assertEqual((order[:limit], missing), ([1, 9], []))

    def test_automatic_chat(self):
        scratch = ROOT / "test-results/pdf-reader"
        scratch.mkdir(parents=True, exist_ok=True)
        reader = Reader(Path(tempfile.mkdtemp(dir=scratch)))
        self.addCleanup(reader.close)
        reader.provider = ImageProvider()
        state, doc = reader.state(), uid()
        cid = state["cid"]
        with reader.lock, reader.db:
            reader.register(cid, uid(), [[doc, "Hours.pdf"]])
            reader.upload(cid, doc, site(False))
        reader.pool.shutdown()
        question = "Compare Friday and Saturday closing times."
        def ask(q):
            return dict(request(reader.state(), q), magazine="auto-4-v1")

        with self.assertRaises(Problem):
            reader.ask(ask(question), magazine=True)
        with reader.lock, reader.db:
            reader.configure(cid, state["settings"]["revision"], True, 600_000_000)
        reply = dict(findings=[dict(text="Saturday closing is earlier.", pages=[2, 3])], incomplete=False)
        with patch.object(visual, "rank", return_value=([1, 2, 3], [])), patch.object(
                reader.provider, "receive", return_value=(reply, dict(input_tokens=3000, output_tokens=50))):
            first = ask(question)
            reader.ask(first, magazine=True)
            reader.ask(first, magazine=True)
            reader.ask(ask("What is the difference between those times?"), magazine=True)
        first_request, followup = reader.provider.sent
        self.assertFalse(first_request["store"])
        content = followup["input"][0]["content"]
        self.assertEqual(json.loads(content[0]["text"])["previous_question"], question)
        self.assertEqual([p["text"] for p in content[1::2]], ["PDF page 2", "PDF page 3"])
        turn = reader.state()["turns"][-1]
        refs = turn["parts"][0]["refs"]
        self.assertEqual([r["page"] for r in refs], [2, 3])
        self.assertTrue(turn["magazine"]["followup"])
        with self.assertRaises(Problem):
            answers.magazine_parts(dict(findings=[dict(text="Unsent", pages=[1])], incomplete=False), refs)

    def test_similar_charts(self):
        pages = [dict(text="Weather report\nOther news"), dict(text="Weather report"),
                 dict(text="Rainfall totals\nNorth coast")]
        question = "In the weather report, what are the rainfall totals for the north coast?"
        self.assertEqual(visual.prefer_labels(question, pages, [2, 1, 3]), [3, 2, 1])
        self.assertEqual(visual.prefer_labels("Show the chart", pages, [2, 1, 3]), [2, 1, 3])

    def test_page_and_receipt(self):
        scratch = ROOT / "test-results/pdf-reader"
        scratch.mkdir(parents=True, exist_ok=True)
        reader = Reader(Path(tempfile.mkdtemp(dir=scratch)))
        self.addCleanup(reader.close)
        reader.provider = ImageProvider()
        state = reader.state()
        cid, doc = state["cid"], uid()
        with reader.lock, reader.db:
            reader.register(cid, uid(), [[doc, "North.pdf"]])
            reader.upload(cid, doc, site(False))
            reader.configure(cid, state["settings"]["revision"], True, 300_000_000)
        reader.pool.shutdown()
        state = reader.state()
        data = request(state, "What does the page show about Friday?")
        with patch.object(visual, "rank", return_value=([2, 1, 3], [])):
            preview = reader.find_visual(data)
        self.assertEqual(reader.provider.sent, [])
        data.update({k: preview[k] for k in ("visual", "proof", "imageFailures")})
        reader.ask(data, image=True)
        reader.ask(data, image=True)
        payload, = reader.provider.sent
        self.assertFalse(payload["store"])
        content, = payload["input"]
        question, image = content["content"]
        self.assertEqual(question["text"], data["question"])
        expected = visual.png((preview["width"], preview["height"], base64.b64decode(preview["rgb"])))
        self.assertEqual(base64.b64decode(image["image_url"].split(",")[1]), expected)
        state = reader.state()
        self.assertEqual(state["settings"]["spent"], 115000)
        turn = state["turns"][-1]
        self.assertEqual(turn["parts"][0]["refs"], [data["visual"]])
        meta, _ = reader.page(cid, state["tid"], doc, None, turn["id"], 0, 0)
        self.assertEqual(meta["page"], 2)
        with patch.object(visual, "MASK", "changed"):
            self.assertFalse(reader.state()["turns"][-1]["parts"])

    def test_mask(self):
        page = dict(page=1, text="Fiction", excluded=[["advertisement", [10, 5, 20, 15]]])
        with patch.object(visual.isolation, "preview", return_value=(100, 100, bytes(30000))):
            _, _, rgb = visual.masked(b"", page)
        self.assertEqual(rgb[:3], bytes(3))
        self.assertEqual(rgb[3*(10*100+20):3*(10*100+40)], b"\xff"*60)
        self.assertEqual(rgb[-1500:], b"\xff"*1500)
        with self.assertRaises(Problem):
            visual.masked(b"", dict(page=1, skip="excluded"))
