"""Whole-issue chat with fictional pages. No API calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag.inspection_artifacts import ROOT
from insurance_rag.pdf_reader import issue_summary as summary
from insurance_rag.pdf_reader.chat import Reader, uid
from insurance_rag.pdf_reader.library import Problem
from pdf_fiction import site
from test_pdf_chat import request


class DigestProvider:
    def __init__(self):
        self.batches = []

    def send(self, body):
        data = json.loads(body)
        assert not data["store"] and not data["tools"]
        content = data["input"][0]["content"]
        assert all(c["image_url"].startswith("data:image/jpeg;base64,") for c in content[2::2])
        pages = [int(c["text"].split()[-1]) for c in content[1::2]]
        self.batches.append(pages)
        return pages

    def receive(self, pages):
        section = dict(heading="Opening hours", text="The guide gives visiting hours.", pages=pages)
        return dict(incomplete=False, findings=[section]), dict(input_tokens=500, output_tokens=100)


class Summary(unittest.TestCase):
    def test_summary(self):
        scratch = ROOT / "test-results/pdf-reader"
        scratch.mkdir(parents=True, exist_ok=True)
        reader = Reader(Path(tempfile.mkdtemp(dir=scratch)))
        self.addCleanup(reader.close)
        reader.provider = DigestProvider()
        state, doc = reader.state(), uid()
        cid = state["cid"]
        with reader.lock, reader.db:
            reader.register(cid, uid(), [[doc, "Garden.pdf"]])
            reader.upload(cid, doc, site(True))
            reader.configure(cid, state["settings"]["revision"], True, 600_000_000)
        reader.pool.shutdown()
        with patch.object(summary, "WINDOW", 3):
            state = reader.state()
            plan = state["docs"][0]["summaryPlan"]
            data = dict(request(state, "Summarize this issue."), summary=plan)
            with self.assertRaises(Problem):
                reader.ask(dict(data, summary=dict(plan, pages=1)), summary=True)
            self.assertFalse(reader.provider.batches)
            reader.ask(data, summary=True)
            reader.ask(data, summary=True)
        self.assertEqual(reader.provider.batches, [[1,2,3],[4,5,6]])
        turn = reader.state()["turns"][-1]
        self.assertEqual(turn["summary"]["uncited"], [])
        self.assertEqual(turn["parts"][-1]["window"], [4, 6])
        self.assertEqual(reader.state()["settings"]["spent"], 200_000)
        meta, _ = reader.page(cid, state["tid"], doc, None, turn["id"], 1, 2)
        self.assertEqual(meta["page"], 6)

    def test_invalid_reference(self):
        reply = dict(findings=[dict(heading="Weather", text="Sunny", pages=[9])], incomplete=False)
        with self.assertRaises(Problem):
            summary.sections(reply, [dict(page=3)])
