"""Collection membership, per-version jobs and atomic publication."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
import uuid

from ..inspection_artifacts import ROOT, canonical, digest
from . import isolation
from .search import Search, key

LIMIT = 8_000_000_000
PENDING = {"uploading", "checking", "indexing", "rechecking"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS collections(id PRIMARY KEY,name,provider,revision INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS threads(id PRIMARY KEY,cid,selection);
CREATE TABLE IF NOT EXISTS items(id PRIMARY KEY,cid,batch,name,status,reason,source,gen,duplicate,
 UNIQUE(cid,source));
CREATE TABLE IF NOT EXISTS generations(id PRIMARY KEY,doc,recipe,report,spans,seal);
CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(gen UNINDEXED,id UNINDEXED,text);
CREATE TABLE IF NOT EXISTS turns(id PRIMARY KEY,thread,stamp,request,question,scope,answer);
CREATE TABLE IF NOT EXISTS spending(id PRIMARY KEY,month,amount,settled);
CREATE TABLE IF NOT EXISTS settings(id PRIMARY KEY,cap,revision);
INSERT OR IGNORE INTO settings VALUES(1,NULL,0);
"""


def uid():
    return uuid.uuid4().hex


class Problem(ValueError):
    """Safe to display to the reader."""


def require(condition, message="The library changed. Refresh and try again."):
    if not condition:
        raise Problem(message)


class Library:
    def __init__(self, folder: Path):
        require(folder == folder.resolve() and folder.is_relative_to(ROOT),
                "Use a private reader directory inside the project.")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(not folder.stat().st_mode & 0o077, "The reader directory must be owner-only.")
        self.folder = folder
        self.lease = (folder / "reader.lock").open("a")
        fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.db = sqlite3.connect(folder / "reader.sqlite", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        with self.db:
            self.db.execute("UPDATE items SET status='interrupted',reason='Add the file again.' "
                            "WHERE status='uploading'")
            self.db.execute("UPDATE turns SET answer=? WHERE answer IS NULL",
                            (canonical({"status": "Interrupted. Outcome unknown. Ask again explicitly."}),))
        try:
            self.search = Search(folder)
        except Exception:
            self.search = None
        try:
            self.worker = isolation.bundle()[1]
        except isolation.WorkerError:
            self.worker = None
        with self.lock, self.db:
            for item in self.rows("SELECT * FROM items WHERE source IS NOT NULL"):
                if item["status"] in PENDING or item["status"] == "flagged":
                    self.schedule(item)
                elif item["status"] in {"ready", "no_pages"}:
                    try:
                        report, spans = self.inventory(item)
                        if spans and self.search:
                            self.search.verify(spans)
                    except (ValueError, KeyError, TypeError):
                        self.schedule(item)
                    except (OSError, RuntimeError):
                        if self.search:
                            self.search.close()
                        self.search = None

    def close(self):
        self.pool.shutdown()
        if self.search:
            self.search.close()
        self.db.close()
        self.lease.close()

    def rows(self, sql, *args):
        return [dict(r) for r in self.db.execute(sql, args)]

    def one(self, sql, *args):
        rows = self.rows(sql, *args)
        require(len(rows) == 1)
        return rows[0]

    def create(self, name):
        require(isinstance(name, str) and name.isprintable() and 0 < len(name.strip()) <= 100,
                "Enter a collection name.")
        cid = uid()
        self.db.execute("INSERT INTO collections(id,name) VALUES(?,?)", (cid, name.strip()))
        return self.thread(cid)

    def thread(self, cid):
        self.one("SELECT id FROM collections WHERE id=?", cid)
        tid = uid()
        self.db.execute("INSERT INTO threads VALUES(?,?,NULL)", (tid, cid))
        return {"cid": cid, "tid": tid}

    def items(self, cid):
        return self.rows("SELECT * FROM items WHERE cid=? AND duplicate IS NULL ORDER BY rowid", cid)

    def item(self, cid, doc):
        return self.one("SELECT * FROM items WHERE cid=? AND id=? AND duplicate IS NULL", cid, doc)

    def register(self, cid, batch, files):
        require(re.fullmatch("[0-9a-f]{32}", batch) and 0 < len(files) <= 100,
                "Choose 1 to 100 PDFs.")
        for doc, name in files:
            require(re.fullmatch("[0-9a-f]{32}", doc) and 0 < len(name) <= 240
                    and name.isprintable() and not re.search(r"[/\\:]", name)
                    and name.lower().endswith(".pdf"), "Choose PDFs with simple filenames.")
            self.db.execute("""INSERT OR IGNORE INTO items(id,cid,batch,name,status,reason)
                            VALUES(?,?,?,?,'uploading','')""", (doc, cid, batch, name))
            self.one("SELECT id FROM items WHERE cid=? AND id=? AND batch=? AND name=?",
                     cid, doc, batch, name)

    def space(self, size):
        total = 0
        for path in self.folder.rglob("*"):
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                continue
        require(total + size < LIMIT and shutil.disk_usage(self.folder).free > size + 100_000_000,
                "Local storage limit reached. Check available space.")

    def upload(self, cid, doc, raw):
        item = self.one("SELECT * FROM items WHERE id=? AND cid=?", doc, cid)
        sha = digest(raw)
        if item["source"]:
            require(sha == item["source"])
            if item["status"] == "missing":
                self.store(doc, raw)
                self.schedule(item)
            return doc
        if item["duplicate"]:
            require(self.item(cid, item["duplicate"])["source"] == sha)
            return item["duplicate"]
        same = self.rows("SELECT * FROM items WHERE cid=? AND source=?", cid, sha)
        if same:
            target = same[0]["id"]
            self.db.execute("UPDATE items SET duplicate=?, status='duplicate' WHERE id=?", (target, doc))
            if same[0]["status"] == "missing":
                self.upload(cid, target, raw)
            return target
        require(0 < len(raw) <= isolation.MAX_BYTES, "Choose a PDF up to 50 MB.")
        self.space(len(raw) + 20_000_000)
        self.store(doc, raw)
        self.db.execute("UPDATE items SET source=? WHERE id=?", (sha, doc))
        self.schedule(item)
        return doc

    def store(self, doc, raw):
        # Never overwrite an existing original, even on interrupted recovery.
        path = self.folder / doc
        if path.is_symlink() or path.exists():
            require(not path.is_symlink() and path.read_bytes() == raw, "Stored bytes differ. Add as a separate upload.")
        else:
            stage = self.folder / ("stage-" + uid())
            with stage.open("xb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            stage.rename(path)

    def original(self, item):
        path = self.folder / item["id"]
        if not path.is_symlink() and path.is_file() and path.stat().st_size <= isolation.MAX_BYTES:
            raw = path.read_bytes()
            if digest(raw) == item["source"]:
                return raw
        raise Problem("Original unavailable or changed. Restore the original bytes.")

    def retry(self, item):
        previous = None
        if item["status"] in {"ready", "no_pages"}:
            previous, _ = self.inventory(item)
            require(any(p.get("skip") in isolation.RETRYABLE for p in previous["pages"]),
                    "No temporary page failures to retry.")
        else:
            require(item["status"] in {"failed", "missing"}, "Choose a new readable copy.")
        self.schedule(item, previous)

    def schedule(self, item, previous=None):
        job = uid()
        state = "rechecking" if item["gen"] else "checking"
        self.db.execute("UPDATE items SET status=?,reason='',gen=? WHERE id=?",
                        (state, job, item["id"]))
        self.pool.submit(self.process, item["id"], job, previous)

    def process(self, doc, job, previous):
        def status(state, reason=""):
            with self.lock, self.db:
                self.db.execute("UPDATE items SET status=?,reason=? WHERE id=? AND gen=?",
                                (state, reason, doc, job))
        try:
            with self.lock:
                item = self.one("SELECT * FROM items WHERE id=? AND gen=?", doc, job)
                raw = self.original(item)
            report = isolation.inspect(raw, previous)
            if "error" in report:
                return status("unsupported", report["reason"])
            spans = []
            if any("text" in p for p in report["pages"]):
                status("indexing")
                if not self.search:
                    return status("failed", "Local search unavailable. Restart the reader and retry.")
                spans = self.search.stage(item["cid"], doc, job, report)
            with self.lock, self.db:
                self.one("SELECT id FROM items WHERE id=? AND gen=? AND cid=?", doc, job, item["cid"])
                require(report["worker"] == self.worker)
                self.original(item)
                self.space(len(canonical(spans))*3)
                recipe = self.search.recipe if spans else None
                self.db.execute("INSERT INTO generations VALUES(?,?,?,?,?,?)",
                                (job, doc, recipe, canonical(report), canonical(spans),
                                 key([job, doc, recipe, report, spans])))
                self.db.executemany("INSERT INTO passages VALUES(?,?,?)",
                                    [(job, s["id"], s["text"]) for s in spans])
                state, reason = "ready", ""
                if not spans:
                    state = "no_pages"
                    reason = ("No pages ready. Retry temporary failures."
                              if any(p.get("skip") in isolation.RETRYABLE for p in report["pages"])
                              else "No usable pages. Choose a readable copy.")
                self.db.execute("UPDATE items SET status=?,reason=? WHERE id=? AND gen=?",
                                (state, reason, doc, job))
                self.inventory(dict(item, status=state))
        except Problem as exc:
            status("missing" if "Original" in str(exc) else "failed", str(exc))
        except isolation.WorkerError as exc:
            status("failed", str(exc))
        except Exception:
            status("failed", "Could not verify the PDF or index. Check local tools and retry.")

    def inventory(self, item, *, check_index=True):
        self.original(item)
        gen, doc = item["gen"], item["id"]
        record = self.one("SELECT * FROM generations WHERE id=? AND doc=?", gen, doc)
        report, spans = json.loads(record["report"]), json.loads(record["spans"])
        require(record["seal"] == key([gen, doc, record["recipe"], report, spans])
                and report["source"] == item["source"] and report["worker"] == self.worker
                and report["policy"] == isolation.POLICY
                and report["count"] == len(report["pages"])
                and (spans[0]["cid"] == item["cid"] if spans else item["status"] == "no_pages"))
        if spans and check_index:
            require(not self.search or record["recipe"] == self.search.recipe)
            rows = self.db.execute("SELECT id,text FROM passages WHERE gen=? ORDER BY rowid", (gen,))
            require([tuple(r) for r in rows] == [(s["id"], s["text"]) for s in spans])
        return report, spans

    def checked(self, item, *, check_index=True):
        require(item["status"] in {"ready", "no_pages"}, "Source unavailable or rechecking.")
        try:
            return self.inventory(item, check_index=check_index)
        except (ValueError, KeyError, TypeError, OSError):
            with self.db:
                self.schedule(item)
            raise Problem("Rechecking changed evidence. Try again when ready.") from None
