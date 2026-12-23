"""Isolated fictional-learning artifacts and explicit, data-only model recipes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
PROCESSING = {'pooling','normalization','passage_prefix','passage_suffix',
              'query_prefix','query_suffix','context_limit'}
RUNTIME = {'provider','precision','batch_size','intra_op_threads','inter_op_threads'}


class LearningError(ValueError):
    """Invalid learning input/artifact; preserve existing data and correct input."""


def canonical(value) -> bytes:
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('utf-8')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def content_digest(obj):
    return sha(canonical({k:v for k,v in obj.items() if k != 'content_sha256'}))


def seal(obj):
    obj = dict(obj)
    obj['content_sha256'] = content_digest(obj)
    return obj


def keys(value, expected, label):
    if not isinstance(value,dict) or set(value) != set(expected):
        raise LearningError(f'Invalid {label} fields; expected {sorted(expected)}.')


def positive(value,label):
    if type(value) is not int or value < 1:
        raise LearningError(f'{label} must be a positive integer, not a boolean.')


def integer(value,label):
    if type(value) is not int or value < 0:
        raise LearningError(f'{label} must be a nonnegative integer.')


def hash_value(value):
    if not isinstance(value,str) or not re.fullmatch(r'[0-9a-f]{64}',value):
        raise LearningError('Expected a lowercase SHA-256 digest.')


def file_path(path, base=ROOT):
    p = (Path(base) / path).resolve(strict=True)
    if not p.is_relative_to(ROOT) or not p.is_file():
        raise LearningError('Input must be an existing file inside the project root.')
    return p


def _pairs(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise LearningError('Duplicate JSON key: ' + k)
        result[k] = v
    return result


def decode_json(raw):
    def bad(value):
        raise LearningError('Nonfinite JSON value: ' + value)
    return json.loads(raw.decode('utf-8'),object_pairs_hook=_pairs,parse_constant=bad)


def read_json(path: str | Path):
    return decode_json(file_path(path).read_bytes())


def read_sealed(path,schema):
    obj = read_json(path)
    if not isinstance(obj,dict) or obj.get('schema') != schema or obj.get('content_sha256') != content_digest(obj):
        raise LearningError('Artifact schema/content hash mismatch; use the original complete artifact.')
    return obj


def save_new(path: str | Path, obj: dict) -> dict:
    path = Path(path)
    parent = path.parent.resolve(strict=True)
    if not parent.is_relative_to(ROOT) or path.name in ('','.','..'):
        raise LearningError('Output parent must exist inside the project root.')
    payload = canonical(seal(obj)) + b'\n'
    # Build and round-trip fully before exclusive creation. Failed writes remain invalid.
    if json.loads(payload)['content_sha256'] != content_digest(json.loads(payload)):
        raise LearningError('Serialization round-trip failed.')
    destination = parent / path.name
    try:
        with destination.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        raise LearningError(f'Output not published successfully: {exc}. Preserve any partial file; retry with a new output path.') from exc
    return seal(obj)


def backend_module(name):
    if name == 'onnx-token-encoder-1':
        from .learning_backends import onnx_token_encoder_1
        return onnx_token_encoder_1
    if name == 'onnx-token-encoder-2':
        from .learning_backends import onnx_token_encoder_2
        return onnx_token_encoder_2
    if name == 'onnx-token-encoder-3':
        from .learning_backends import onnx_token_encoder_3
        return onnx_token_encoder_3
    raise LearningError('Unsupported backend/architecture: '+str(name)+'. Use a supported backend; no fallback.')


def backend_class(name):
    return backend_module(name).Encoder


def backend_identity(name):
    return backend_module(name).execution_identity()


def provenance():
    from . import chunking
    from . import __main__
    return {'python':sys.version,'platform':platform.platform(),
            'files':{str(Path(p).relative_to(ROOT)):sha(Path(p).read_bytes())
                     for p in (__file__,chunking.__file__,__main__.__file__)}}


def load_recipe(path: str | Path) -> dict:
    path = file_path(path)
    return validate_recipe(read_json(path), path.parent)


def validate_recipe(raw: dict, base: Path, profile_json: str | None = None) -> dict:
    keys(raw,{'schema','backend','profile','profile_sha256','runtime','processing','chunking'},'recipe')
    if raw['schema'] != 'learning-embedding-recipe-1':
        raise LearningError('Unsupported recipe version.')
    backend_class(raw['backend'])
    hash_value(raw['profile_sha256'])
    if profile_json is None:
        profile_path = file_path(raw['profile'],base)
        profile_bytes = profile_path.read_bytes()
    else:
        if not isinstance(profile_json,str):
            raise LearningError('Retained profile must contain the original JSON text.')
        profile_path = (Path(base)/raw['profile']).resolve()
        if not profile_path.is_relative_to(ROOT):
            raise LearningError('Retained profile locator escapes the project root.')
        profile_bytes = profile_json.encode('utf-8')
    if sha(profile_bytes) != raw['profile_sha256']:
        raise LearningError('Profile hash mismatch; freeze the intended profile bytes and update the recipe.')
    profile = decode_json(profile_bytes)
    keys(profile,{'schema','model_id','revision','model_dir','graph','tokenizer','files',
                  'documentation','dimension','inputs','output','tokens','defaults'},'model profile')
    if profile['schema'] != 'learning-embedding-model-1':
        raise LearningError('Unsupported profile version.')
    for k in ('model_id','revision','graph','tokenizer','output'):
        if not isinstance(profile[k],str) or not profile[k].strip():
            raise LearningError('Expected nonempty profile '+k+'.')
    folder = (profile_path.parent / profile['model_dir']).resolve(strict=True)
    if not folder.is_relative_to(ROOT) or not folder.is_dir():
        raise LearningError('Model directory must exist inside the project root.')
    profile['model_dir'] = str(folder)
    positive(profile['dimension'],'dimension')
    if not isinstance(profile['files'],dict) or not profile['files']:
        raise LearningError('Expected model file manifest.')
    for name,meta in profile['files'].items():
        keys(meta,{'sha256','bytes'},'model file')
        hash_value(meta['sha256'])
        integer(meta['bytes'],'file bytes')
        from .learning_backends.onnx_token_encoder_1 import relative_file
        relative_file(folder,name)
    if profile['graph'] not in profile['files'] or profile['tokenizer'] not in profile['files']:
        raise LearningError('Graph and tokenizer must both appear in the file manifest.')
    if (not isinstance(profile['inputs'],list) or not all(isinstance(x,str) for x in profile['inputs'])
            or len(set(profile['inputs'])) != len(profile['inputs'])):
        raise LearningError('Expected unique graph input names.')
    keys(profile['documentation'],{'path','sha256','revision','max_context'},'model documentation')
    doc = profile['documentation']
    positive(doc['max_context'],'documented maximum context')
    hash_value(doc['sha256'])
    docpath = file_path(doc['path'],profile_path.parent)
    if sha(docpath.read_bytes()) != doc['sha256'] or doc['revision'] != profile['revision']:
        raise LearningError('Missing/mismatched revision-bound context documentation.')
    doc['path'] = str(docpath)
    keys(profile['tokens'],{'pad','leading','trailing','type_ids','padding_side'},'token contract')
    t = profile['tokens']
    integer(t['pad'],'PAD ID')
    for key in ('leading','trailing'):
        if t[key] is not None:
            integer(t[key],key+' token ID')
    if t['type_ids'] not in ('zeros','tokenizer_type_ids') or t['padding_side'] != 'right':
        raise LearningError('Unsupported type-ID or padding-side capability.')
    keys(profile['defaults'],PROCESSING,'profile processing defaults')
    if not isinstance(raw['processing'],dict) or not set(raw['processing']).issubset(PROCESSING):
        raise LearningError('Unsupported processing override.')
    processing = {**profile['defaults'],**raw['processing']}
    for mode in (profile['defaults'],processing):
        positive(mode['context_limit'],'context_limit')
        if mode['context_limit'] > doc['max_context']:
            raise LearningError('Effective context exceeds documented model maximum.')
        if mode['pooling'] not in ('cls','attention_mask_mean') or mode['normalization'] not in ('l2','none'):
            raise LearningError('Unsupported pooling/normalization capability.')
        for k in ('passage_prefix','passage_suffix','query_prefix','query_suffix'):
            if not isinstance(mode[k],str):
                raise LearningError('Formatting must be literal strings.')
    keys(raw['runtime'],RUNTIME,'runtime')
    r = raw['runtime']
    if r['provider'] != 'CPUExecutionProvider' or r['precision'] != 'float32':
        raise LearningError('Unsupported runtime/provider/precision; no automatic conversion.')
    for k in ('batch_size','intra_op_threads','inter_op_threads'):
        positive(r[k],k)
    keys(raw['chunking'],{'version','max_tokens'},'chunking settings')
    positive(raw['chunking']['max_tokens'],'chunk max_tokens')
    if raw['chunking']['version'] != 'product-text-1.1':
        raise LearningError('Unsupported chunker version; retain its original implementation.')
    effective = {'schema':raw['schema'],'backend':raw['backend'],'profile_sha256':raw['profile_sha256'],
                 'profile_path':str(profile_path),'profile_json':profile_bytes.decode('utf-8'),
                 'profile':profile,'runtime':r,'processing':processing,'chunking':raw['chunking']}
    return effective


def validate_effective(recipe: dict) -> None:
    keys(recipe,{'schema','backend','profile_sha256','profile_path','profile_json','profile','runtime','processing','chunking'},'effective recipe')
    raw={k:recipe[k] for k in ('schema','backend','profile_sha256','runtime','processing','chunking')}
    raw['profile']=recipe['profile_path']
    if validate_recipe(raw,ROOT,recipe['profile_json'])!=recipe:
        raise LearningError('Stored effective recipe differs from its hash-bound original profile.')


def encoder(recipe):
    validate_effective(recipe)
    return backend_class(recipe['backend'])(recipe['profile'],recipe['processing'],recipe['runtime'])


def recipe_hash(recipe):
    return sha(canonical(recipe))


def context(recipe):
    return {'recipe_sha256':recipe_hash(recipe),'profile_sha256':recipe['profile_sha256'],
            'execution':backend_identity(recipe['backend'])}


def qualify(recipe_path: str | Path, output: str | Path) -> dict:
    recipe = load_recipe(recipe_path)
    model = encoder(recipe)
    checks = model.qualify()
    record = {'schema':'learning-qualification-1','context':context(recipe),'passed':True,'checks':checks,
              'effective_recipe':recipe,'provenance':provenance()}
    model.check_files()
    return save_new(output,record)


def qualification(path: str | Path, recipe: dict) -> dict:
    q = read_sealed(path,'learning-qualification-1')
    keys(q,{'schema','context','passed','checks','effective_recipe','provenance','content_sha256'},'qualification')
    if q['passed'] is not True or q['context'] != context(recipe) or q['effective_recipe'] != recipe:
        raise LearningError('Qualification does not match this recipe/backend/runtime; requalify explicitly.')
    checks=q['checks']
    fields={'graph_signature','dimension','full_context_tokens','special_tokens','batch_single',
            'repeat','finite_nonzero_norms','atol','rtol','probe_sha256'}
    if recipe['backend'] in ('onnx-token-encoder-2','onnx-token-encoder-3'):
        fields.add('fill_id')
    keys(checks,fields,'qualification checks')
    if recipe['backend'] in ('onnx-token-encoder-2','onnx-token-encoder-3'):
        integer(checks['fill_id'],'probe fill_id')
        expected_fill, expected_digest = backend_module(recipe['backend']).expected_probe(recipe['profile'],recipe['processing'])
        if checks['fill_id'] != expected_fill or checks['probe_sha256'] != expected_digest:
            version = 'v2' if recipe['backend'] == 'onnx-token-encoder-2' else 'v3'
            raise LearningError(f'Qualification probe fill/digest mismatch; requalify {version} into a new record.')
    for key in ('graph_signature','special_tokens','batch_single','repeat','finite_nonzero_norms'):
        if checks[key] is not True:
            raise LearningError('Qualification check did not pass: '+key)
    if (type(checks['dimension']) is not int or checks['dimension'] != recipe['profile']['dimension']
            or type(checks['full_context_tokens']) is not int
            or checks['full_context_tokens'] != recipe['processing']['context_limit']
            or checks['atol'] != 1e-5 or checks['rtol'] != 1e-5):
        raise LearningError('Qualification probe dimensions/limit/tolerance mismatch.')
    hash_value(checks['probe_sha256'])
    return q


def fixture_source(path):
    path = file_path(path)
    raw = path.read_bytes()
    allowed = read_json(ROOT/'config/learning-embeddings/fixtures.json')
    keys(allowed,{'schema','source_sha256'},'fictional fixture identities')
    hashes=allowed['source_sha256']
    if not isinstance(hashes,list) or not hashes or len(hashes)!=len(set(hashes)):
        raise LearningError('Expected a nonempty unique list of approved fictional fixture hashes.')
    for value in hashes:
        hash_value(value)
    if allowed['schema'] != 'learning-fixtures-1' or sha(raw) not in hashes:
        raise LearningError('Source is not an approved fictional learning fixture; no private policies accepted.')
    return path,raw,raw.decode('utf-8',errors='strict')


def inventory_hash(report):
    return sha(canonical({'source_sha256':report['source_sha256'],'chunking':report['recipe']['chunking'],
                         'counting_method':report['counting_method'],'unicode_version':report['unicode_version'],
                         'chunks':[{k:c[k] for k in ('ordinal','start','end','text','section','oversized_heading','token_count')}
                                   for c in report['chunks']]}))


def embed(source: str | Path, recipe_path: str | Path, qualification_path: str | Path, output: str | Path, *, public_transcript=False) -> dict:
    from . import public_policy
    from .chunking import CHUNKER,COUNTING_METHOD,chunk_text,token_count,verify_coverage
    recipe = load_recipe(recipe_path)
    q = qualification(qualification_path,recipe)
    read = public_policy.source if public_transcript else fixture_source
    path,raw,text = read(source)
    model = encoder(recipe)
    if public_transcript:
        if recipe != load_recipe(public_policy.RECIPE):
            raise LearningError('Use the approved public pilot encoder.')
        ranges = public_policy.partition(model)
    else:
        ranges = chunk_text(text,recipe['chunking']['max_tokens'])
    verify_coverage(text,ranges)
    bodies = [text[c.start:c.end] for c in ranges]
    try:
        vectors,counts = model.embed(bodies)
    except ValueError as exc:
        # Provide the source range even when preflight was the failing operation.
        for i,c in enumerate(ranges):
            try: model.encode(text[c.start:c.end])
            except ValueError as token_error:
                raise LearningError(f'Chunk {i} [{c.start}:{c.end}] cannot be embedded: {token_error}. Choose an explicit smaller chunk limit and requalify; no artifact emitted.') from token_error
        raise exc
    records = [{'ordinal':i,'start':c.start,'end':c.end,'text':bodies[i],'section':c.section,
                'oversized_heading':c.oversized_heading,'token_count':token_count(bodies[i]),
                'model_token_count':counts[i],'vector':vectors[i].tolist()} for i,c in enumerate(ranges)]
    report = {'schema':'learning-embeddings-1','purpose':public_policy.PURPOSE if public_transcript else 'fictional-learning-only','source':str(path),
              'source_sha256':sha(raw),'source_bytes':len(raw),'decoded_chars':len(text),'encoding':'utf-8',
              'chunker':public_policy.CHUNKER if public_transcript else CHUNKER,'counting_method':COUNTING_METHOD,'unicode_version':unicodedata.unidata_version,
              'recipe':recipe,'context':context(recipe),'qualification_sha256':q['content_sha256'],
              'qualification':q,'provenance':provenance(),'chunks':records}
    if public_transcript:
        public_policy.verify_passages(records)
    report['inventory_sha256'] = inventory_hash(report)
    model.check_files()
    return save_new(output,report)


def load_artifact(path: str | Path, qualification_path: str | Path, *, allow_public=False) -> tuple[dict, object]:
    from . import public_policy
    from .chunking import token_count
    report=read_sealed(path,'learning-embeddings-1')
    keys(report,{'schema','purpose','source','source_sha256','source_bytes','decoded_chars','encoding','chunker',
                 'counting_method','unicode_version','recipe','context','qualification_sha256','qualification',
                 'provenance','chunks','inventory_sha256','content_sha256'},'embedding artifact')
    public = allow_public and report['purpose'] == public_policy.PURPOSE
    if (not public and report['purpose'] != 'fictional-learning-only') or report['encoding'] != 'utf-8':
        raise LearningError('Unsupported artifact purpose/encoding.')
    recipe=report['recipe']
    validate_effective(recipe)
    if report['context'] != context(recipe):
        raise LearningError('Backend execution identity changed; retain original backend/environment or rebuild explicitly.')
    q=qualification(qualification_path,recipe)
    if report['qualification_sha256'] != q['content_sha256'] or report['qualification'] != q:
        raise LearningError('Embedding qualification binding mismatch.')
    if public:
        if recipe != load_recipe(public_policy.RECIPE) or report['chunker'] != public_policy.CHUNKER:
            raise LearningError('Invalid public encoder or page partition.')
        path,raw,text=public_policy.source(report['source'])
        public_policy.verify_passages(report['chunks'])
    else:
        path,raw,text=fixture_source(report['source'])
    if (report['source_sha256'] != sha(raw) or report['source_bytes'] != len(raw)
            or report['decoded_chars'] != len(text) or report['inventory_sha256'] != inventory_hash(report)):
        raise LearningError('Artifact source/inventory identity mismatch.')
    model=encoder(recipe)
    cursor=0
    if not isinstance(report['chunks'],list) or not report['chunks']:
        raise LearningError('Expected complete ordered chunk inventory.')
    for i,c in enumerate(report['chunks']):
        keys(c,{'ordinal','start','end','text','section','oversized_heading','token_count','model_token_count','vector'},'chunk')
        for field in ('ordinal','start','end','token_count','model_token_count'):
            integer(c[field],field)
        if (c['ordinal']!=i or c['start']!=cursor or not cursor<c['end']<=len(text)
                or c['text']!=text[cursor:c['end']] or c['token_count']!=token_count(c['text'])
                or type(c['oversized_heading']) is not bool
                or (c['section'] is not None and not isinstance(c['section'],str))):
            raise LearningError('Malformed chunk ranges/text/count/labels.')
        if text[c['end']-1:c['end']+1]=='\r\n':
            raise LearningError('Chunk boundary splits CRLF.')
        ids,_=model.encode(c['text'])
        if len(ids)!=c['model_token_count']:
            raise LearningError('Artifact model token count mismatch.')
        cursor=c['end']
    if cursor!=len(text):
        raise LearningError('Incomplete source coverage.')
    model.validate_vectors([c['vector'] for c in report['chunks']])
    model.check_files()
    return report,model
