"""Page-level admission and rechecks through the reader, using fictional issues."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag.inspection_artifacts import ROOT
from insurance_rag.pdf_reader import isolation
from insurance_rag.pdf_reader.chat import Reader, uid
from pdf_fiction import page_issue, whole_issue
from test_pdf_chat import FictionalProvider, request


class PageJourney(unittest.TestCase):
    def test_last_page(self):
        scratch = ROOT / "test-results/pdf-reader"
        scratch.mkdir(parents=True, exist_ok=True)
        reader = Reader(Path(tempfile.mkdtemp(dir=scratch)))
        self.addCleanup(reader.close)
        reader.provider = FictionalProvider()
        state = reader.state()
        cid, doc = state["cid"], uid()
        with reader.lock, reader.db:
            reader.configure(cid, state["settings"]["revision"], True, 1000000000)
            reader.register(cid, uid(), [[doc, "Garden journal.pdf"]])
            reader.upload(cid, doc, whole_issue())
        reader.pool.submit(lambda: None).result()
        state = reader.state()
        issue, = state["docs"]
        self.assertEqual((issue["count"], issue["usable"]), (130, 129), issue)
        self.assertEqual(issue["skipped"], ["p. 129 · Hidden text or visibility could not be verified"])
        _, spans = reader.checked(reader.item(cid, doc))
        self.assertEqual([s["page"] for s in spans], [*range(1, 129), 130])
        self.assertNotIn("prev", spans[-1])
        reader.ask(request(state, "When does the Moonflower conservatory close?"))
        turn, = reader.state()["turns"]
        self.assertEqual(turn["status"], "Partial", turn)
        self.assertNotIn("closes early", json.dumps(reader.provider.sent))
        metadata, _ = reader.page(cid, state["tid"], doc, None, turn["id"], 0, 0)
        self.assertEqual((metadata["page"], metadata["count"]), (130, 130))
        self.assertEqual(metadata["citation"]["text"],
                         "The Moonflower conservatory closes at 19:45 on Friday.")

    def test_mixed_and_retry(self):
        scratch = ROOT / "test-results/pdf-reader"
        scratch.mkdir(parents=True, exist_ok=True)
        reader = Reader(Path(tempfile.mkdtemp(dir=scratch)))
        self.addCleanup(reader.close)
        reader.provider = FictionalProvider()
        state = reader.state()
        cid = state["cid"]
        doc, timed, hidden = uid(), uid(), uid()

        def upload(ident, raw):
            with reader.lock, reader.db:
                reader.register(cid, uid(), [[ident, "Issue.pdf"]])
                reader.upload(cid, ident, raw)
            reader.pool.submit(lambda: None).result()

        upload(doc, page_issue({2}))
        state = reader.state()
        self.assertEqual(state["docs"][0]["usable"], 2, state["docs"])
        self.assertEqual(len(state["docs"][0]["skipped"]), 1)
        _, spans = reader.checked(reader.item(cid, doc))
        self.assertEqual([s["page"] for s in spans], [1, 3])
        self.assertFalse(any("next" in s or "prev" in s for s in spans))
        with reader.lock, reader.db:
            reader.configure(cid, state["settings"]["revision"], True, 1000000000)
        reader.ask(request(reader.state(), "Friday closing hours"))
        turn = reader.state()["turns"][0]
        self.assertEqual(turn["status"], "Partial", turn)
        self.assertEqual({r["page"] for p in turn["parts"] for r in p["refs"]}, {1, 3})
        self.assertNotIn("Bluebird", json.dumps(reader.provider.sent))
        self.assertNotIn("Secret", json.dumps(reader.provider.sent))
        upload(hidden, page_issue({1, 2, 3}))
        excluded = reader.state()["docs"][1]
        self.assertEqual(excluded["status"], "no_pages")
        self.assertEqual(len(excluded["skipped"]), 3)

        real_run = isolation.run

        def timeout(raw, page=0, **kwargs):
            if page:
                raise isolation.PageFailure(isolation.TIMEOUT)
            return real_run(raw, page, **kwargs)

        with patch.object(isolation, "run", side_effect=timeout):
            upload(timed, page_issue({1, 2}))
        failed = reader.state()["docs"][2]
        self.assertEqual(failed["status"], "no_pages")
        self.assertEqual(failed["failures"][isolation.TIMEOUT], [1, 2, 3])

        def retry():
            with reader.lock, reader.db:
                reader.retry(reader.item(cid, timed))
            reader.pool.submit(lambda: None).result()

        def one_timeout(raw, page=0, **kwargs):
            if page == 2:
                raise isolation.PageFailure(isolation.TIMEOUT)
            return real_run(raw, page, **kwargs)

        with patch.object(isolation, "run", side_effect=one_timeout):
            retry()
        partial = reader.state()["docs"][2]
        self.assertEqual(partial["usable"], 1)
        self.assertEqual(partial["first"], 3)
        with patch.object(isolation, "run", wraps=real_run) as worker:
            retry()
        self.assertEqual([c.args[1] for c in worker.call_args_list if len(c.args) > 1], [2])
        recovered = reader.state()["docs"][2]
        self.assertEqual(recovered["failures"], {})
        self.assertEqual(recovered["status"], "ready")
        self.assertNotEqual(recovered["gen"], partial["gen"])
        self.assertEqual(reader.state()["turns"], [turn])
        self.assertEqual(len(reader.provider.sent), 1)
