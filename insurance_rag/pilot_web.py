"""Serve the local attachment pilot on the user's own computer."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

from . import learning_embeddings as le, public_policy
from .attached_answer_cli import pilot_adapter, pilot_attachments
from .attached_answers import ask_attached_documents


_ASSETS = Path(__file__).with_name('pilot_web_assets')
_ROUTES = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/app.css': ('app.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
}


def make_server(port, config, attachments, adapter):
    public = public_policy.select(attachments)
    documents = {item['document_id']: item for item in attachments}
    public_documents = [{'id': key, 'name': item['display_name']} for key, item in documents.items()]

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
            super().setup()

        def log_message(self, format, *args):
            # URLs, questions and answer text are omitted from the local server log.
            pass

        def send_content(self, status, content, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy',
                             "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, content):
            self.send_content(status, le.canonical(content), 'application/json')

        def local_host(self):
            return f'127.0.0.1:{self.server.server_port}'

        def do_GET(self):
            if self.headers.get('Host') != self.local_host():
                self.send_json(HTTPStatus.FORBIDDEN, {'error': 'Open the pilot at its local address.'})
            elif self.path == '/api/documents':
                listing = {'documents': public_documents}
                if public:
                    listing['transcript_warning'] = public_policy.NOTICE
                self.send_json(HTTPStatus.OK, listing)
            elif self.path in _ROUTES:
                name, content_type = _ROUTES[self.path]
                self.send_content(HTTPStatus.OK, (_ASSETS / name).read_bytes(), content_type)
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {'error': 'Page not found.'})

        def do_POST(self):
            host = self.local_host()
            if (self.headers.get('Host') != host or self.headers.get('Origin') != f'http://{host}'):
                self.send_json(HTTPStatus.FORBIDDEN, {'error': 'Submit from the local pilot page.'})
                return
            if self.path != '/api/ask':
                self.send_json(HTTPStatus.NOT_FOUND, {'error': 'Page not found.'})
                return
            if self.headers.get_content_type() != 'application/json':
                self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {'error': 'Use the question form.'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 8192:
                    raise ValueError
                payload = le.decode_json(self.rfile.read(size))
                le.keys(payload, {'question', 'documents'}, 'question')
                question = payload['question']
                ids = payload['documents']
                if not isinstance(question, str) or not 0 < len(question.strip()) <= 1000:
                    raise ValueError
                if (not isinstance(ids, list) or not ids
                        or any(not isinstance(key, str) or key not in documents for key in ids)
                        or len(ids) != len(set(ids))):
                    raise ValueError
            except (OSError, ValueError):
                self.send_json(HTTPStatus.BAD_REQUEST, {'error': 'Enter a question and select at least one listed document.'})
                return

            try:
                result = ask_attached_documents(config, question.strip(),
                                                attachments=[documents[key] for key in ids], adapter=adapter)
            except Exception:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': 'The question could not be processed.'})
                return
            self.send_json(HTTPStatus.OK, {
                'status': result['status'],
                'text': result['text'],
                'parts': result['parts'],
                'citations': result['citations'],
                'sealed_record': le.canonical(result).decode('ascii'),
            })

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def run(args):
    try:
        if not 1 <= args.port <= 65535:
            raise ValueError('Choose a port between 1 and 65535.')
        attachments = pilot_attachments(args.attachment)
        adapter = pilot_adapter(attachments)
        with make_server(args.port, args.config, attachments, adapter) as server:
            print(f'Insurance RAG pilot at http://127.0.0.1:{args.port}', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError) as exc:
        print(f'Pilot server stopped: {exc}', file=sys.stderr)
        return 2
    return 0
