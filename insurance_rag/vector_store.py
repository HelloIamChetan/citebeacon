"""Local-only Qdrant REST transport and pinned-runtime verification (no inference)."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from .learning_embeddings import (ROOT, LearningError, canonical, content_digest,
                                  decode_json, hash_value, keys, positive, seal)


class VectorError(LearningError):
    """Explicit storage failure; preserve data and retry the named recovery."""


class QueryFailure(VectorError):
    """An explicit query failure that remains in the evaluation denominator."""


class QueryContentError(QueryFailure):
    kind = 'query-content'


class QueryResultError(QueryFailure):
    kind = 'query-result'


def path(value, *, exists=True):
    p = Path(value)
    try:
        p = (ROOT / p).resolve(strict=exists)
    except OSError as exc:
        raise VectorError('Required project path unavailable; restore the named file or rerun explicit audit: '+str(p)) from exc
    if not p.is_relative_to(ROOT):
        raise VectorError('Database artifact path escapes project root.')
    if exists and not p.is_file():
        raise VectorError('Expected an existing project file: ' + str(p))
    return p


def digest(filename):
    h = hashlib.sha256()
    with path(filename).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(filename):
    p = path(filename)
    s = p.stat()
    return dict(path=str(p), device=s.st_dev, inode=s.st_ino, bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def read(filename, schema=None):
    obj = decode_json(path(filename).read_bytes())
    if not isinstance(obj, dict):
        raise VectorError('Expected a JSON object.')
    if schema and (obj.get('schema') != schema or obj.get('content_sha256') != content_digest(obj)):
        raise VectorError('Invalid sealed ' + schema + '; use a valid preserved artifact.')
    return obj


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(filename, obj):
    p = path(filename, exists=False)
    if not p.parent.is_dir() or p.exists() or p.is_symlink():
        raise VectorError('Output must be absent with existing project parent: ' + str(p))
    result = seal(obj)
    tmp = p.parent / ('.publish-' + uuid.uuid4().hex)
    with tmp.open('xb') as f:
        f.write(canonical(result) + b'\n')
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, p)  # Atomic exclusive publication. Preserve temp and partial files.
    sync_dir(p.parent)
    return result


def endpoint(value):
    u = urllib.parse.urlsplit(value)
    try:
        valid = (u.scheme == 'http' and u.hostname == '127.0.0.1' and u.port
                 and not u.username and not u.password and u.path in ('', '/')
                 and not u.query and not u.fragment)
    except ValueError as exc:
        raise VectorError('Invalid loopback endpoint.') from exc
    if not valid:
        raise VectorError('Only http://127.0.0.1:<port> is supported; no remote fallback.')
    return f'http://127.0.0.1:{u.port}'


def config(filename):
    obj = read(filename)
    keys(obj, {'schema', 'endpoint', 'root', 'runtime_lock', 'runtime_receipt',
               'batch_points', 'batch_bytes', 'timeout_seconds', 'max_response_bytes'}, 'DB configuration')
    if obj['schema'] != 'local-vector-db-config-1':
        raise VectorError('Unsupported DB configuration.')
    obj['endpoint'] = endpoint(obj['endpoint'])
    root = path(obj['root'], exists=False)
    if root == ROOT:
        raise VectorError('Use a dedicated DB subdirectory, not the project root.')
    for k in ('batch_points', 'batch_bytes', 'timeout_seconds', 'max_response_bytes'):
        positive(obj[k], k)
    obj['root'] = str(root)
    return obj


def native_state(lock):
    from .vector_native import inspect_process
    return inspect_process(lock)


def runtime(cfg):
    from .vector_native import verify
    return verify(cfg,native_state)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise VectorError('Redirect refused by local-only transport.')


class Store:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = endpoint(cfg['endpoint'])
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(self, method, route, data=None, *, read_only=False):
        if not route.startswith('/') or route.startswith('//') or any(x in route for x in ('..','://')):
            raise VectorError('Invalid DB route.')
        body = None if data is None else canonical(data)
        if body and len(body)>self.cfg['batch_bytes']:
            raise VectorError('Encoded request exceeds configured byte limit; reduce batch or explicitly raise limit.')
        for attempt in range(3 if read_only else 1):
            req=urllib.request.Request(self.base+route, data=body, method=method,
                                       headers={'Content-Type':'application/json'})
            try:
                with self.opener.open(req, timeout=self.cfg['timeout_seconds']) as response:
                    raw=response.read(self.cfg['max_response_bytes']+1)
                if len(raw)>self.cfg['max_response_bytes']:
                    raise VectorError('Response exceeds configured byte limit; reduce page size.')
                obj=decode_json(raw)
                if not isinstance(obj,dict) or ('status' in obj and obj['status']!='ok'):
                    raise VectorError('Qdrant reported a failed operation; preserve state and audit/resume explicitly.')
                # Root version responses omit result; writes may acknowledge with bool.
                # Queries require their own result object before interpreting predictions.
                if route.split('?',1)[0].endswith('/points/query') and not isinstance(obj.get('result'),dict):
                    raise VectorError('Malformed Qdrant query response: expected a result object; '
                                      'check the local service and re-run with a new output, re-auditing if needed.')
                result=obj.get('result',obj)
                if type(result) not in (dict,bool):
                    raise VectorError('Malformed Qdrant response result; expected object or write acknowledgement.')
                if not read_only and isinstance(result,dict) and result.get('status')=='acknowledged':
                    raise VectorError('Write not completed despite wait=true; explicit audit/resume required.')
                return result
            except urllib.error.HTTPError as exc:
                raise VectorError(f'Qdrant HTTP {exc.code}; no data removed. Check service and explicit audit/resume.') from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt == (2 if read_only else 0):
                    raise VectorError('Qdrant unavailable/timeout; write outcome may be unknown. Explicit audit/resume required.') from exc
                time.sleep(.05)
        raise AssertionError('unreachable')

    def version(self):
        return self.request('GET','/',read_only=True).get('version')

    def collections(self):
        return self.request('GET','/collections',read_only=True)['collections']

    def info(self, collection):
        return self.request('GET', f'/collections/{collection}', read_only=True)

    def count(self, collection, filt=None):
        data={'exact':True}
        if filt is not None: data['filter']=filt
        n=self.request('POST',f'/collections/{collection}/points/count',data,read_only=True)['count']
        if type(n) is not int or n<0: raise VectorError('Invalid server exact count.')
        return n

    def scroll(self, collection):
        offset=None
        while True:
            data={'limit':self.cfg['batch_points'],'with_payload':True,'with_vector':True}
            if offset is not None: data['offset']=offset
            page=self.request('POST', f'/collections/{collection}/points/scroll',data,read_only=True)
            yield from page['points']
            nxt=page['next_page_offset']
            if nxt is None: break
            if nxt==offset: raise VectorError('Non-progressing DB scroll.')
            offset=nxt

    def download(self, route, output):
        p=path(output,exists=False)
        req=urllib.request.Request(self.base+route)
        with self.opener.open(req,timeout=self.cfg['timeout_seconds']) as response, p.open('xb') as f:
            for chunk in iter(lambda:response.read(1024*1024),b''): f.write(chunk)
            f.flush();os.fsync(f.fileno())
        sync_dir(p.parent)

    def upload_snapshot(self, collection, snapshot):
        p=path(snapshot); boundary='ir'+uuid.uuid4().hex
        head=(f'--{boundary}\r\nContent-Disposition: form-data; name="snapshot"; filename="backup.snapshot"\r\n'
              'Content-Type: application/octet-stream\r\n\r\n').encode()
        tail=f'\r\n--{boundary}--\r\n'.encode()
        u=urllib.parse.urlsplit(self.base)
        conn=http.client.HTTPConnection(u.hostname,u.port,timeout=self.cfg['timeout_seconds'])
        try:
            conn.putrequest('POST',f'/collections/{collection}/snapshots/upload?wait=true&priority=snapshot')
            conn.putheader('Content-Type',f'multipart/form-data; boundary={boundary}')
            conn.putheader('Content-Length',str(len(head)+p.stat().st_size+len(tail)))
            conn.endheaders();conn.send(head)
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''): conn.send(block)
            conn.send(tail); r=conn.getresponse(); raw=r.read(self.cfg['max_response_bytes']+1)
            if r.status!=200 or len(raw)>self.cfg['max_response_bytes']:
                raise VectorError('Snapshot restore failed/unknown; preserve isolated instance and inspect it.')
            obj=decode_json(raw)
            if not isinstance(obj,dict):raise VectorError('Malformed snapshot recovery response.')
            if obj.get('status')!='ok': raise VectorError('Snapshot restore refused.')
            return obj.get('result')
        finally:
            conn.close()
