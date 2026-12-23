"""Focused offline PDF import checks. Use a private fictional output tree."""
from datetime import date
import http.client
import json
from pathlib import Path
import re
import threading
import time
from insurance_rag.pdf_reader.__main__ import make_server
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag.pdf_reader import indexing as app


def fictional():
    import pymupdf
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 65), "The orchard cooperative", fontsize=20)
        for n in range(7):
            page.insert_textbox((50, 90 + n*95, 530, 180 + n*95),
                                "The cooperative grows pears in the valley. Orchard Fund supports it. "
                                "Harvest begins in September when the first pears turn yellow. "
                                "The volunteers inspect the fruit before packing it into wooden crates. "
                                "Each village receives a share of the harvest for the local market.")
        return pdf.tobytes()


class FictionalProvider:
    def send(self, body):
        data = json.loads(body)
        assert not data["store"] and not data["tools"] and len(body) <= 32768
        assert b"Orchard.pdf" not in body
        passages = json.loads(data["input"])["passages"]
        return next(key for part in passages for key, text in part["text"].items() if "pears" in text)

    def receive(self, key):
        return (dict(claims=[dict(text="The cooperative grows pears.", evidence=[key])]),
                dict(input_tokens=800, output_tokens=40))


class IndexHome(unittest.TestCase):
    def setUp(self):
        clock = self.enterContext(patch.object(app.qa, "date", wraps=date))
        clock.today.return_value = date(2026, 12, 20)
        self.home = Path(tempfile.mkdtemp(dir=app.parse.HOME, prefix="index-home-"))
        for module, key, path in [(app.parse, "HOME", self.home),
                                  (app.parse, "ROOT", self.home / "parses"),
                                  (app.index, "HOME", self.home / "embeddings")]:
            self.enterContext(patch.object(module, key, path))

    def test_import_restart_search(self):
        home = app.Indexes(provider=FictionalProvider())
        with make_server(None, 0, indexes=home) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
                client.request("GET", "/")
                html = client.getresponse().read().decode()
                self.assertIn("Upload and index PDF", html)
                session, csrf = re.findall(r'content="([a-f0-9]{64})"', html)
                headers = {"X-Reader": session, "X-CSRF": csrf,
                           "Origin": f"http://127.0.0.1:{server.server_port}"}

                def post(path, data=b"{}"):
                    mime = "application/pdf" if path == "/upload" else "application/json"
                    client.request("POST", path, data, dict(headers, **{
                        "Content-Type": mime, "X-Filename": "Orchard.pdf"}))
                    response = client.getresponse()
                    body = json.loads(response.read())
                    self.assertEqual(response.status, 200, body)
                    return body

                self.assertTrue(post("/upload", fictional())["busy"])
                deadline = time.monotonic() + 90
                while (job := post("/status"))["busy"] and time.monotonic() < deadline:
                    time.sleep(.25)
                self.assertEqual(job["stage"], "Indexed", job)
                state = post("/indexes")
                self.assertEqual(state["unavailable"], 0)
                self.assertEqual(state["items"][0]["name"], "Orchard.pdf")
                hits = post("/search", b'{"query":"pears","selected":""}')["results"][0]["hits"]
                self.assertEqual(hits[0]["page"], 1)
                self.assertIn("pears", hits[0]["text"])
                self.assertTrue(any(t["name"] == "Orchard Fund" for h in hits for t in h["entities"]))
                prefs = post("/settings")
                self.assertFalse(prefs["enabled"])
                enabled = post("/configure", json.dumps(dict(
                    enabled=True, revision=prefs["revision"], cap=1)))
                answer = post("/ask", json.dumps(dict(query="What fruit does the orchard grow?",
                              selected="", ids=[job["id"]], revision=enabled["revision"])))
                citation = answer["claims"][0]["citations"][0]
                self.assertEqual(citation["page"], 1)
                self.assertIn("pears", citation["excerpt"])
                self.assertEqual(citation["id"], job["id"])
                preview = post("/page", json.dumps(dict(page=1, id=job["id"])))
                self.assertGreater(preview["width"], 0)
                self.assertEqual(post("/settings")["spent"], 100000)
                client.close()
            finally:
                server.shutdown()
        reopened = app.Indexes()
        self.assertEqual(reopened.refresh(), state)
        with patch.object(app, "ingest", side_effect=app.Problem("Unreadable PDF")):
            reopened._run(b"bad", "bad.pdf")
        self.assertEqual(reopened.status()["message"], "Unreadable PDF")
        self.assertEqual(reopened.refresh(), state)

    def test_busy_and_unpublished(self):
        app.index.HOME.mkdir()
        (app.index.HOME / ".building-partial").mkdir()
        (app.index.HOME / "broken").mkdir()
        home = app.Indexes()
        self.assertEqual(home.refresh(), dict(items=[], unavailable=1))
        home.job["busy"] = True
        with self.assertRaisesRegex(app.Problem, "running"):
            home.start(b"pdf", "next.pdf")

    def test_split_rating_keeps_both_citations(self):
        import sqlite3
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE chunks(ordinal INTEGER PRIMARY KEY, record TEXT)")
        for n, text in enumerate(["The Meadow Fund and", "Grove Fund earned five stars.",
                                  "A separate story", "starts here."]):
            record = dict(role="passage", pdf_page=1 if n < 3 else 2, text=text)
            db.execute("INSERT INTO chunks VALUES (?, ?)", (n, json.dumps(record)))
        ranks = [(n, None, n + 1) for n in range(4)]
        self.assertEqual(app.answer_order(db, [0, 2], ranks), [0, 1, 2])
        self.assertEqual(app.answer_order(db, [0], ranks[:1]), [0])
        hits = [json.loads(row[0]) | dict(page=1, review=False) for row in
                db.execute("SELECT record FROM chunks WHERE ordinal < 2 ORDER BY ordinal")]
        group = dict(id="a", name="Guide", filename="Guide.pdf", hits=hits)
        items, refs, _ = app.qa.packet("Which fund is best?", [group])
        reply = dict(claims=[dict(text="Meadow earned five stars, which does not prove it ranks first.",
                                  evidence=["1", "2"])])
        answer = app.qa.validate(reply, items, refs)
        self.assertEqual([c["excerpt"] for c in answer[0]["citations"]], [h["text"] for h in hits])
        self.assertEqual(app.qa.validate(dict(claims=[]), items, refs), [])

    def test_two_sources_and_bad_citations(self):
        groups = [dict(id=str(i), name=name, filename=name,
                       hits=[dict(text=fruit, page=i+1, review=True)])
                  for i, (name, fruit) in enumerate([("A", "pears"), ("B", "apples")])]
        items, refs, omitted = app.qa.packet("Compare fruit", groups)
        self.assertEqual(omitted, [])
        schema = json.loads(app.qa.render("Compare fruit", items))["text"]["format"]["schema"]
        fields = schema["properties"]["claims"]["items"]["properties"]
        self.assertEqual(fields["evidence"]["items"]["enum"], ["1", "2"])
        claims = app.qa.validate(dict(claims=[dict(text="Pears and apples", evidence=["1","2"])]),
                                 items, refs)
        self.assertEqual([c["page"] for c in claims[0]["citations"]], [1, 2])
        for text, evidence in [("Pears", []), ("Apples", ["99"]), ("500 pears", ["1"])]:
            with self.assertRaises(app.Problem):
                app.qa.validate(dict(claims=[dict(text=text, evidence=evidence)]), items, refs)

    def test_consent_and_reservation(self):
        home = app.Indexes()
        initial = home.prefs.settings()
        enabled = home.configure(dict(revision=initial["revision"], cap=1, enabled=True))
        home.current = ["a", "b"]
        home.entries = {k: (None, dict(source=k*64)) for k in home.current}
        revision = enabled["revision"]
        with self.assertRaises(app.Problem):
            home._scope(["b"], "", revision)
        marked = home.configure(dict(id="a", private=True, revision=revision))
        with self.assertRaises(app.Problem):
            home._scope(home.current, "", revision)
        current = marked["revision"]
        self.assertEqual(home._scope(home.current, "", current), [home.entries["b"]])
        self.assertEqual(app.qa.reserve(32768), 5376000)
        provider = FictionalProvider()
        with patch.object(provider, "send", side_effect=TimeoutError) as send:
            for _ in range(3):
                with self.assertRaises(app.Problem):
                    home.prefs.request(provider, b"x"*28000, current)
            self.assertEqual(send.call_count, 2)
        self.assertEqual(app.Indexes().prefs.settings()["pending"], 2)
