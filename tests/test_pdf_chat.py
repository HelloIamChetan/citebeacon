"""A1-A3. Only the outbound provider is replaced. No external requests."""
import json
from pathlib import Path
import tempfile
import unittest

from insurance_rag.inspection_artifacts import ROOT
from insurance_rag.pdf_reader.chat import Reader, uid
from insurance_rag.pdf_reader.answers import validate, Problem
from pdf_fiction import site


class FictionalProvider:
    def __init__(self):
        self.sent = []

    def send(self, body):
        data = json.loads(json.loads(body)["input"])
        self.sent.append(data)
        return data

    def receive(self, data):
        followup = "Saturday" in data["question"]
        findings = []
        for quote in data["quotes"]:
            text = quote["text"]
            if ("separate timetable" in text if followup else "Friday" in text or "holidays" in text):
                findings.append(dict(kind="gap" if followup else "fact", text=text,
                                     support=[dict(id=quote["id"], quote=text)], requires=[]))
        return {"findings": findings}, dict(input_tokens=500, output_tokens=100)


def request(state, question, hosted=True):
    return dict(cid=state["cid"], tid=state["tid"], id=uid(), question=question,
                hosted=hosted, revision=state["settings"]["revision"], selection=state["selection"],
                last=state["turns"][-1]["id"] if state["turns"] else None,
                snapshot=[[d["id"], d["status"], d["gen"]] for d in state["docs"]])


class Journey(unittest.TestCase):
    def test_read(self):
        scratch = ROOT / "test-results/pdf-reader"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=scratch))
        reader = Reader(folder)
        provider = FictionalProvider()
        self.addCleanup(lambda: reader.close())
        reader.provider = provider
        state = reader.state()
        cid, tid = state["cid"], state["tid"]
        north, south, duplicate = uid(), uid(), uid()
        first, second = site(False), site(True)
        with reader.lock, reader.db:
            reader.register(cid, uid(), [[north,"North.pdf"], [south,"South.pdf"], [duplicate,"North.pdf"]])
            reader.upload(cid, north, first)
            reader.upload(cid, south, second)
            self.assertEqual(reader.upload(cid, duplicate, first), north)
            reader.configure(cid, state["settings"]["revision"], True, 1_000_000_000)
        reader.pool.shutdown()
        s = reader.state()
        self.assertEqual([d["status"] for d in s["docs"]], ["ready","ready"], s["docs"])
        ask = request(s, "When do both sites close on Friday?")
        reader.ask(ask)
        reader.ask(ask)
        turn = reader.state()["turns"][-1]
        self.assertEqual(turn["status"], "Answered", turn)
        self.assertEqual(len(provider.sent), 1)
        self.assertEqual([p["refs"][0]["page"] for p in turn["parts"]], [2,4,5])
        with reader.lock, reader.db:
            # A stopped job with durable bytes should be rechecked on reopen.
            reader.db.execute("UPDATE items SET status='indexing' WHERE id=?", (south,))
        reader.close()
        reader = Reader(folder)
        reader.pool.submit(lambda: None).result()
        reader.provider = provider
        state = reader.state()
        self.assertTrue(state["settings"]["hosted"])
        self.assertEqual(state["turns"], [turn])
        meta, _ = reader.page(cid, tid, south, None, turn["id"], 2, 0)
        self.assertEqual(meta["page"], 5)
        reader.ask(request(state, "And on Saturday at the second site?"))
        follow = reader.state()["turns"][-1]
        self.assertEqual(follow["status"], "Insufficient evidence", follow)
        self.assertEqual(follow["searched"], [south])
        self.assertEqual(follow["parts"][0]["refs"][0]["page"], 6)
        self.assertNotIn("North", json.dumps(provider.sent[-1]))
        self.assertEqual(provider.sent[-1]["context"], "South site")
        self.assertEqual([q["text"] for q in provider.sent[-1]["quotes"]],
                         ["For Saturday hours at South see the separate timetable."])
        with reader.lock, reader.db:
            reader.select(cid, tid, [north])
        reader.ask(request(reader.state(), "And there?"))
        self.assertIn("Which site", reader.state()["turns"][-1]["status"])
        self.assertEqual(len(provider.sent), 2)
        with reader.lock, reader.db:
            reader.configure(cid, reader.settings(cid)["revision"], False, None)
        reader.ask(request(reader.state(), "Friday"))
        self.assertEqual(len(provider.sent), 2)
        reader.ask(request(reader.state(), "Friday", False))
        self.assertEqual(reader.state()["turns"][-1]["status"], "Local matches")
        with reader.lock, reader.db:
            reader.configure(cid, reader.settings(cid)["revision"], True, 5_000_000)
            revision = reader.settings(cid)["revision"]
            reader.reserve(cid, uid(), revision, b"x" * 30000)
            with self.assertRaisesRegex(Problem, "limit reached"):
                reader.reserve(cid, uid(), revision, b"x" * 30000)
        with (folder / south).open("ab") as f:
            f.write(b"changed")
        history = reader.state()["turns"]
        self.assertFalse(history[0]["parts"])
        self.assertFalse(history[1]["parts"])
        self.assertTrue(history[-1]["parts"])

    def test_bad_citation(self):
        with self.assertRaises(Problem):
            validate({"findings": [dict(kind="fact", text="Claim", requires=[],
                                       support=[dict(id="99",quote="fake")])]}, [])
