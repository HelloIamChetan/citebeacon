"""Run with .venv/bin/python -B -m insurance_rag.pdf_reader."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from urllib.parse import unquote

from ..inspection_artifacts import canonical
from .build_worker import HOME
from .chat import Reader
from .library import Problem, require
from .isolation import MAX_BYTES

ASSETS = Path(__file__).parent
ROUTES = {"/": ("index.html", "text/html"), "/reader.css": ("reader.css", "text/css"),
          "/reader.js": ("reader.js", "text/javascript")}


def make_server(reader, port, *, indexes=None):
    routes = ROUTES if indexes is None else {
        "/": ("indexes.html", "text/html"), "/reader.css": ROUTES["/reader.css"],
        "/indexes.js": ("indexes.js", "text/javascript"), "/indexes.css": ("indexes.css", "text/css"),
        "/crimson-pro.woff2": ("fonts/crimson-pro.woff2", "font/woff2"),
        "/commissioner.woff2": ("fonts/commissioner.woff2", "font/woff2"),
    }
    session, csrf = secrets.token_hex(32), secrets.token_hex(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.request.settimeout(30)

        def send(self, value, status=200, mime="application/json"):
            data = value if isinstance(value, bytes) else canonical(value)
            self.send_response(status)
            for k, v in {
                "Cache-Control": "no-store", "Content-Type": mime + "; charset=utf-8",
                "Content-Length": str(len(data)), "X-Content-Type-Options": "nosniff",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Content-Security-Policy": "default-src 'self'; object-src 'none'; "
                                           "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
            }.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def host(self):
            return f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if self.headers.get("Host") != self.host() or self.path not in routes:
                return self.send({}, 404)
            name, mime = routes[self.path]
            raw = (ASSETS / name).read_bytes()
            if self.path == "/":
                raw = raw.replace(b"SESSION_ID", session.encode()).replace(b"CSRF_TOKEN", csrf.encode())
            self.send(raw, mime=mime)

        def do_POST(self):
            if (self.headers.get("Host") != self.host()
                    or self.headers.get("Origin") != "http://" + self.host()
                    or self.headers.get("X-Reader") != session or self.headers.get("X-CSRF") != csrf):
                return self.send({"error": "Refresh this page to reconnect."}, 403)
            try:
                upload = self.path == "/upload"
                size = int(self.headers.get("Content-Length", 0))
                require(0 < size <= (MAX_BYTES if upload else 500000), "Check the upload size.")
                require(self.headers.get_content_type() == ("application/pdf" if upload else "application/json"))
                if upload and indexes is None:
                    with reader.lock:
                        reader.one("SELECT id FROM items WHERE cid=? AND id=?",
                                   self.headers["X-Collection"], self.headers["X-Item"])
                        reader.space(size)
                raw = bytearray()
                while len(raw) < size:
                    block = self.rfile.read(min(65536, size-len(raw)))
                    require(block, "Interrupted upload. Choose the PDF again.")
                    raw.extend(block)
                raw = bytes(raw)
                if indexes is not None:
                    if upload:
                        result = indexes.start(raw, unquote(self.headers.get("X-Filename", "")),
                                               private=self.headers.get("X-Local-Only") == "true",
                                               revision=self.headers.get("X-Settings"))
                    elif self.path == "/settings":
                        result = indexes.prefs.settings()
                    elif self.path == "/configure":
                        result = indexes.configure(json.loads(raw))
                    elif self.path == "/ask":
                        result = indexes.ask(**json.loads(raw))
                    elif self.path == "/page":
                        result = indexes.page(**json.loads(raw))
                    elif self.path == "/indexes":
                        result = indexes.refresh()
                    elif self.path == "/status":
                        result = indexes.status()
                    elif self.path == "/search":
                        data = json.loads(raw)
                        result = indexes.search(data["query"], data["selected"])
                    else:
                        return self.send({}, 404)
                elif upload:
                    with reader.lock, reader.db:
                        result = reader.upload(self.headers["X-Collection"], self.headers["X-Item"], raw)
                else:
                    result = self.action(json.loads(raw))
                self.send(result)
            except Problem as error:
                self.send({"error": str(error)}, 409)
            except Exception:
                self.send({"error": "Could not finish this action. Refresh and check the file or settings."}, 400)

        def action(self, data):
            if self.path == "/state":
                return reader.state(**data)
            if self.path == "/ask":
                return reader.ask(data)
            if self.path == "/find-visual":
                return reader.find_visual(data)
            if self.path == "/ask-image":
                return reader.ask(data, image=True)
            if self.path == "/ask-magazine":
                return reader.ask(data, magazine=True)
            if self.path == "/summarize":
                return reader.ask(data, summary=True)
            if self.path == "/page":
                meta, rgb = reader.page(**data)
                return dict(meta, rgb=base64.b64encode(rgb).decode())
            with reader.lock, reader.db:
                if self.path == "/create":
                    return reader.create(**data)
                cid = data["cid"]
                reader.one("SELECT id FROM collections WHERE id=?", cid)
                if self.path == "/register":
                    require(data.pop("revision") == reader.settings(cid)["revision"],
                            "Privacy settings changed. Refresh before adding files.")
                    return reader.register(**data)
                if self.path == "/retry":
                    item = reader.item(cid, data["doc"])
                    return reader.retry(item)
                if self.path == "/interrupt":
                    reader.db.execute("UPDATE items SET status='interrupted',reason='Add the file again.' "
                                      "WHERE cid=? AND id=? AND status='uploading'", (cid, data["doc"]))
                    return
                methods = {"/select": reader.select, "/configure": reader.configure,
                           "/thread": reader.thread, "/move": reader.move}
                return methods[self.path](**data)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Local PDF library and chat")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--indexes", action="store_true", help="Search saved magazine indexes and add PDFs")
    args = parser.parse_args()
    indexes = None
    if args.indexes:
        from .indexing import Indexes
        indexes = Indexes()
    reader = None if indexes else Reader(HOME / "library")
    try:
        with make_server(reader, args.port, indexes=indexes) as server:
            print(f"Open http://127.0.0.1:{server.server_port}/  ·  Ctrl-C to stop", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if reader is not None:
            reader.close()


if __name__ == "__main__":
    main()
