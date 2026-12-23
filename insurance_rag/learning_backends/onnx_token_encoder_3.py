"""ONNX token encoder v3: all declared unknown IDs excluded; frozen execution closure after implementation completion.

Only standard-library metadata inspection precedes ORT loading. No runtime onnx,
custom operators, downloads, Python plugins or model-ID allow-list.
Wire field numbers follow ONNX v1.23.2 onnx.proto (Apache-2.0 specification).
"""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath

BACKEND = 'onnx-token-encoder-3'
ROOT = Path(__file__).resolve().parents[2]


class ContextError(ValueError):
    def __init__(self, count: int, limit: int):
        self.count, self.limit = count, limit
        super().__init__(f'Model token count {count} exceeds context limit {limit} (or empty encoding).')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


LOADED_SOURCE_SHA256 = digest(__file__)


def local(path):
    result = Path(path).resolve(strict=True)
    if not result.is_relative_to(ROOT) or not result.is_file():
        raise ValueError('Expected an existing file inside the project root.')
    return result


def relative_file(folder, name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise ValueError('Invalid model-relative file path.')
    parts = PurePosixPath(name)
    if parts.is_absolute() or any(x in ('', '.', '..') for x in name.split('/')):
        raise ValueError('Model file traversal or ambiguous path refused.')
    path = local(Path(folder) / name)
    if not path.is_relative_to(Path(folder).resolve()):
        raise ValueError('Model file symlink escapes the model directory.')
    return path


def execution_identity() -> dict:
    if digest(__file__) != LOADED_SOURCE_SHA256:
        raise ValueError('Backend source changed after load; restart with the retained version or rebuild explicitly.')
    return {'backend': BACKEND, 'files': {Path(__file__).name: digest(__file__)},
            'runtime': {key: version(key) for key in ('numpy', 'tokenizers', 'onnxruntime')}}


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError('Truncated ONNX protobuf varint.')
        byte = data[offset]
        offset += 1
        if shift == 63 and byte > 1:
            raise ValueError('Overflowing ONNX protobuf varint.')
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError('Invalid ONNX protobuf varint.')


def _fields(data):
    """Yield wire values without copying potentially huge embedded weight data."""
    data = memoryview(data)
    offset = 0
    while offset < len(data):
        tag, offset = _varint(data, offset)
        number, wire = tag >> 3, tag & 7
        if not number:
            raise ValueError('Invalid zero ONNX field number.')
        if wire == 0:
            value, offset = _varint(data, offset)
        elif wire in (1, 2, 5):
            if wire == 2:
                size, offset = _varint(data, offset)
            else:
                size = 8 if wire == 1 else 4
            if offset + size > len(data):
                raise ValueError('Truncated ONNX protobuf field.')
            value = data[offset:offset + size]
            offset += size
        else:
            raise ValueError('Unsupported ONNX protobuf wire type.')
        yield number, wire, value


def _message(data, allowed, repeated=()):
    result = {}
    for key, wire, value in _fields(data):
        if key not in allowed or wire not in allowed[key]:
            raise ValueError(f'Unsupported ONNX metadata field/wire: {key}/{wire}.')
        if key in result and key not in repeated:
            raise ValueError(f'Duplicate singular ONNX field {key}.')
        result.setdefault(key, []).append(value)
    return result


def _text(value):
    return bytes(value).decode('utf-8', errors='strict')


def inspect_graph(data: bytes, folder: Path, files: dict, graph_name: str) -> list[str]:
    """Validate all possible tensor/graph containers before ORT can read a path."""
    references = set()
    graph_parent = PurePosixPath(graph_name).parent

    def tensor(raw):
        m = _message(raw, {1:(0,2), 2:(0,), 3:(2,), 4:(5,2), 5:(0,2),
                          6:(2,), 7:(0,2), 8:(2,), 9:(2,), 10:(1,2),
                          11:(0,2), 12:(2,), 13:(2,), 14:(0,), 16:(2,)},
                     (1,4,5,6,7,10,11,13,16))
        if 3 in m:
            raise ValueError('Segmented ONNX tensors are unsupported.')
        location = m.get(14, [0])[0]
        if location not in (0,1) or (13 in m) != (location == 1):
            raise ValueError('Inconsistent ONNX external tensor metadata.')
        if location == 0:
            return
        if any(k in m for k in (4,5,6,7,9,10,11)):
            raise ValueError('External tensor also contains embedded payload.')
        attrs = {}
        for entry in m[13]:
            pair = _message(entry, {1:(2,),2:(2,)})
            if set(pair) != {1,2}:
                raise ValueError('Incomplete ONNX external-data entry.')
            key, value = _text(pair[1][0]), _text(pair[2][0])
            if key in attrs or key not in ('location','offset','length','checksum'):
                raise ValueError('Ambiguous/unsupported ONNX external-data key.')
            attrs[key] = value
        name = attrs.get('location', '')
        # Check raw spelling before joining: PurePath would erase a/b/../c.
        if not name or any(p in ('', '.', '..') for p in name.split('/')) or '\\' in name or ':' in name or name.startswith('/'):
            raise ValueError('Unsafe external tensor location.')
        name = str(graph_parent / name)
        if name not in files:
            raise ValueError('Unlisted external tensor file: ' + name)
        path = relative_file(folder, name)
        references.add(name)
        values = {}
        for key, default in [('offset','0'),('length',str(path.stat().st_size))]:
            spelling = attrs.get(key, default)
            if not spelling.isascii() or not spelling.isdecimal():
                raise ValueError('External tensor offset/length must be unsigned decimal.')
            values[key] = int(spelling)
        size = path.stat().st_size
        offset = values['offset']
        length = values['length'] if 'length' in attrs else size - offset
        dims = []
        for raw_dim in m.get(1, []):
            if isinstance(raw_dim, int):
                dims.append(raw_dim)
            else:
                at = 0
                while at < len(raw_dim):
                    dim, at = _varint(raw_dim, at)
                    dims.append(dim)
        dtype = m.get(2, [0])[0]
        widths = {1:4,2:1,3:1,4:2,5:2,6:4,7:8,9:1,10:2,11:8,12:4,13:8,16:2}
        if dtype not in widths:
            raise ValueError('Unsupported external tensor data type.')
        required = widths[dtype]
        for dim in dims:
            if dim > (1 << 40):
                raise ValueError('Invalid external tensor dimension.')
            required *= dim
        if offset > size or length < required or offset + length > size:
            raise ValueError('External tensor offset/length lies outside listed file.')

    def graph(raw, depth):
        if depth > 32:
            raise ValueError('ONNX graph nesting exceeds supported depth.')
        m = _message(raw, {1:(2,),2:(2,),5:(2,),10:(2,),11:(2,),12:(2,),
                           13:(2,),16:(2,)}, (1,5,11,12,13,16))
        for t in m.get(5, []):
            tensor(t)
        for n in m.get(1, []):
            node = _message(n, {1:(2,),2:(2,),3:(2,),4:(2,),5:(2,),6:(2,),7:(2,),9:(2,)},
                            (1,2,5,9))
            if _text(node.get(7, [b''])[0]) not in ('','ai.onnx'):
                raise ValueError('Custom ONNX operator domain is unsupported.')
            for attr in node.get(5, []):
                am = _message(attr, {1:(2,),2:(5,),3:(0,),4:(2,),5:(2,),6:(2,),7:(5,2),
                                     8:(0,2),9:(2,),10:(2,),11:(2,),13:(2,),14:(2,),15:(2,),20:(0,)},
                              (7,8,9,10,11,15))
                for k in (5,10):
                    for t in am.get(k, []):
                        tensor(t)
                for k in (6,11):
                    for g in am.get(k, []):
                        graph(g, depth + 1)
    model = _message(data, {1:(0,),2:(2,),3:(2,),4:(2,),5:(0,),6:(2,),7:(2,),8:(2,),14:(2,)}, (8,14))
    if 7 not in model:
        raise ValueError('Missing ONNX graph.')
    for opset in model.get(8, []):
        op = _message(opset, {1:(2,),2:(0,)})
        if _text(op.get(1,[b''])[0]) not in ('','ai.onnx'):
            raise ValueError('Custom ONNX opset is unsupported.')
    graph(model[7][0], 0)
    return sorted(references)


def probe_fill_id(tokenizer, tokens: dict) -> int:
    """Select by ID, never vocabulary-map order; exclude unknown and added tokens."""
    excluded = {tokens['pad'], tokens['leading'], tokens['trailing']}
    excluded.update(tokenizer.get_added_tokens_decoder())
    model = json.loads(tokenizer.to_str()).get('model', {})
    vocabulary_ids = set(tokenizer.get_vocab().values())
    unknown = model.get('unk_token')
    if unknown is not None:
        excluded.add(tokenizer.token_to_id(unknown))
    unknown_id = model.get('unk_id')
    if unknown_id is not None:
        if type(unknown_id) is not int or unknown_id < 0 or unknown_id not in vocabulary_ids:
            raise ValueError('Invalid tokenizer model unk_id; expected an existing nonnegative vocabulary ID.')
        excluded.add(unknown_id)
    eligible = vocabulary_ids - excluded
    if not eligible:
        raise ValueError('No eligible non-added/non-special/non-unknown qualification probe token.')
    return min(eligible)


def probe_spec(profile: dict, processing: dict, tokenizer) -> tuple[int, list]:
    tokens = profile['tokens']
    fill = probe_fill_id(tokenizer, tokens)
    prefix = [] if tokens['leading'] is None else [tokens['leading']]
    suffix = [] if tokens['trailing'] is None else [tokens['trailing']]
    n = processing['context_limit'] - len(prefix) - len(suffix)
    if n < 1:
        raise ValueError('Context must fit special tokens and at least one content token.')
    full = prefix + [fill] * n + suffix
    short = prefix + [fill] + suffix
    return fill, [(full, [0] * len(full)), (short, [0] * len(short))]


def expected_probe(profile: dict, processing: dict) -> tuple[int, str]:
    """Validate a v2 qualification's probe against its hash-bound tokenizer, no ORT."""
    from tokenizers import Tokenizer
    path = relative_file(profile['model_dir'], profile['tokenizer'])
    metadata = profile['files'][profile['tokenizer']]
    if digest(path) != metadata['sha256'] or path.stat().st_size != metadata['bytes']:
        raise ValueError('Qualification probe tokenizer hash/size mismatch.')
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as exc:
        raise ValueError(f'Qualification probe tokenizer load failed: {exc}') from exc
    fill, pair = probe_spec(profile, processing, tokenizer)
    return fill, hashlib.sha256(json.dumps(pair, separators=(',', ':')).encode()).hexdigest()


class Encoder:
    """All text formatting, tokenizer and numerical behavior lives in this unit."""

    def __init__(self, profile: dict, processing: dict, runtime: dict):
        import numpy as np
        import onnxruntime as ort
        ort.disable_telemetry_events()
        from tokenizers import Tokenizer
        self.np = np
        self.profile, self.processing, self.runtime = profile, processing, runtime
        self.folder = Path(profile['model_dir'])
        self.files = profile['files']
        self.check_files()
        graph = relative_file(self.folder, profile['graph'])
        self.external_files = inspect_graph(graph.read_bytes(), self.folder, self.files, profile['graph'])
        try:
            self.tokenizer = Tokenizer.from_file(str(relative_file(self.folder, profile['tokenizer'])))
        except Exception as exc:
            raise ValueError(f'Local tokenizer load failed; check the hash-bound tokenizer JSON: {exc}') from exc
        config = json.loads(self.tokenizer.to_str())
        if config.get('padding') and config['padding'].get('direction') != 'Right':
            raise ValueError('Left-padding tokenizer is unsupported.')
        tokens = profile['tokens']
        for key in ('pad','leading','trailing'):
            value = tokens[key]
            if value is not None and self.tokenizer.id_to_token(value) is None:
                raise ValueError('Declared tokenizer special/PAD ID absent from vocabulary.')
        if (tokens['leading'] is not None or tokens['trailing'] is not None) and not config.get('post_processor'):
            raise ValueError('Declared special tokens require tokenizer post-processing.')
        if processing['pooling'] == 'cls' and tokens['leading'] is None:
            raise ValueError('CLS requires a declared leading special token.')
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = runtime['intra_op_threads']
        settings.inter_op_num_threads = runtime['inter_op_threads']
        self.check_files()
        try:
            self.session = ort.InferenceSession(str(graph), sess_options=settings, providers=['CPUExecutionProvider'])
        except Exception as exc:
            raise ValueError(f'Local ONNX session load failed; check graph/runtime compatibility: {exc}') from exc
        inputs = self.session.get_inputs()
        if set(x.name for x in inputs) != set(profile['inputs']):
            raise ValueError('Unsupported architecture: graph inputs differ from profile.')
        if set(profile['inputs']) not in ({'input_ids','attention_mask'}, {'input_ids','attention_mask','token_type_ids'}):
            raise ValueError('Unsupported architecture: extra or missing encoder input.')
        for entry in inputs:
            if entry.type != 'tensor(int64)' or len(entry.shape) != 2 or any(isinstance(d,int) for d in entry.shape):
                raise ValueError('Unsupported architecture: inputs must be dynamic rank-2 int64.')
        output = next((x for x in self.session.get_outputs() if x.name == profile['output']), None)
        if output is None or output.type != 'tensor(float)' or len(output.shape) != 3:
            raise ValueError('Unsupported architecture: expected rank-3 float32 token output.')
        if isinstance(output.shape[2],int) and output.shape[2] != profile['dimension']:
            raise ValueError('Profile dimension disagrees with ONNX output.')
        self.check_files()

    def check_files(self):
        seen = set()
        for name, metadata in self.files.items():
            path = relative_file(self.folder, name)
            if path in seen:
                raise ValueError('Duplicate resolved model file path.')
            seen.add(path)
            if path.stat().st_size != metadata['bytes'] or digest(path) != metadata['sha256']:
                raise ValueError('Model file hash/size mismatch: ' + name)

    def encode(self, text: str, kind: str = 'passage') -> tuple[list[int], list[int]]:
        p, tokens = self.processing, self.profile['tokens']
        formatted = p[kind + '_prefix'] + text + p[kind + '_suffix']
        try:
            encoding = self.tokenizer.encode(formatted, add_special_tokens=True)
        except Exception as exc:
            raise ValueError(f'Local tokenizer encoding failed: {exc}') from exc
        ids = encoding.ids
        if not ids or len(ids) > p['context_limit']:
            raise ContextError(len(ids), p['context_limit'])
        if tokens['pad'] in ids:
            raise ValueError('PAD occurs inside unpadded content.')
        for key, index in [('leading',0),('trailing',-1)]:
            actual_special = encoding.special_tokens_mask[index] == 1
            if tokens[key] is not None:
                if ids[index] != tokens[key] or not actual_special:
                    raise ValueError('Tokenizer ' + key + ' special-token mismatch.')
            elif actual_special:
                raise ValueError('Tokenizer inserts an undeclared ' + key + ' special token.')
        if len(encoding.type_ids) != len(ids) or encoding.attention_mask != [1] * len(ids):
            raise ValueError('Invalid unpadded tokenizer mask/type-ID lengths.')
        types = encoding.type_ids if tokens['type_ids'] == 'tokenizer_type_ids' else [0] * len(ids)
        return ids, types

    def infer(self, encodings):
        np = self.np
        width = max(len(e[0]) for e in encodings)
        ids = np.full((len(encodings), width), self.profile['tokens']['pad'], dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for i,(values,segments) in enumerate(encodings):
            ids[i,:len(values)] = values
            mask[i,:len(values)] = 1
            types[i,:len(values)] = segments
        tensors = {'input_ids':ids,'attention_mask':mask,'token_type_ids':types}
        try:
            hidden, = self.session.run([self.profile['output']], {k:tensors[k] for k in self.profile['inputs']})
        except Exception as exc:
            raise ValueError(f'Local ONNX inference failed; check the qualified graph/runtime: {exc}') from exc
        if hidden.dtype != np.float32 or hidden.shape != (len(encodings),width,self.profile['dimension']) or not np.isfinite(hidden).all():
            raise ValueError('ONNX hidden state shape/type/values failed validation.')
        if self.processing['pooling'] == 'cls':
            vectors = hidden[:,0,:]
        else:
            vectors = (hidden * mask[:,:,None]).sum(axis=1) / mask.sum(axis=1)[:,None]
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError('Nonfinite or zero-norm model vector.')
        if self.processing['normalization'] == 'l2':
            vectors = np.ascontiguousarray(vectors / norms, dtype=np.float32)
        self.validate_vectors(vectors)
        return vectors

    def validate_vectors(self, vectors):
        np = self.np
        if isinstance(vectors,list) and any(not isinstance(row,list) or any(type(x) not in (int,float) for x in row) for row in vectors):
            raise ValueError('Vector entries must be numeric, not strings or booleans.')
        a = np.asarray(vectors)
        if a.dtype.kind not in 'fiu':
            raise ValueError('Vector entries must have a numeric dtype.')
        a = a.astype(np.float64)
        if a.ndim != 2 or a.shape[1] != self.profile['dimension'] or not np.isfinite(a).all():
            raise ValueError('Malformed vectors or dimension mismatch.')
        with np.errstate(over='ignore',invalid='ignore'):
            norms = np.linalg.norm(a,axis=1)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError('Nonfinite/zero vector norm.')
        if self.processing['normalization'] == 'l2' and (np.abs(norms - 1) > 1e-5).any():
            raise ValueError('Normalized vector norm failed validation.')
        return a

    def embed(self, texts, kind='passage'):
        # Preflight ALL texts before the first inference; no successful partial build.
        encodings = [self.encode(t,kind) for t in texts]
        batch = self.runtime['batch_size']
        if not encodings:
            return self.np.empty((0,self.profile['dimension']),dtype=self.np.float32), []
        vectors = self.np.concatenate([self.infer(encodings[i:i+batch]) for i in range(0,len(encodings),batch)])
        return vectors, [len(e[0]) for e in encodings]

    def qualify(self) -> dict:
        np = self.np
        fill, pair = probe_spec(self.profile, self.processing, self.tokenizer)
        full = pair[0][0]
        # Per-encoding checks also exercised on both passage and query formatting.
        self.encode('a','passage')
        self.encode('a','query')
        both = self.infer(pair)
        singles = np.concatenate([self.infer([e]) for e in pair])
        repeated = self.infer(pair)
        if not np.allclose(both,singles,atol=1e-5,rtol=1e-5) or not np.allclose(both,repeated,atol=1e-5,rtol=1e-5):
            raise ValueError('Qualification batch/single or repeat tolerance failure.')
        self.check_files()
        return {'graph_signature':True,'dimension':self.profile['dimension'],
                'full_context_tokens':len(full),'special_tokens':True,'batch_single':True,
                'repeat':True,'finite_nonzero_norms':True,'atol':1e-5,'rtol':1e-5,'fill_id':fill,
                'probe_sha256':hashlib.sha256(json.dumps(pair,separators=(',',':')).encode()).hexdigest()}
