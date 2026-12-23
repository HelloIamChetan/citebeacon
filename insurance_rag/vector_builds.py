"""Immutable, source-linked Qdrant builds, audit receipts and non-destructive recovery."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import shutil
import sqlite3
import time
import uuid

from . import learning_embeddings as le
from .vector_store import (Store, VectorError, config, digest, identity, path,
                           publish, read, runtime, sync_dir)

from . import public_policy

PURPOSE='fictional-learning-only'
PAYLOAD={'schema','build_uuid','space_sha256','corpus_sha256','chunk_key','source_sha256',
         'inventory_sha256','ordinal','start','end','text','text_sha256','section','oversized_heading'}
PREP={'schema','state','build_uuid','collection','purpose','space_sha256','corpus_sha256',
      'recipe','context','dimension','sources','inputs','spool','index','count','producers',
      'runtime_lock_sha256','lineage','content_sha256'}
READY={'schema','state','prepared_path','prepared_sha256','prepared_content_sha256',
       'collection_settings_sha256','count','completed_ns','content_sha256'}
AUDIT={'schema','ready_sha256','prepared_sha256','build_uuid','space_sha256','corpus_sha256',
       'runtime','settings','expected_count','observed_count','files','audited_ns',
       'seconds','content_sha256'}


def fingerprint():
    return {p.name:digest(p) for p in Path(__file__).parent.glob('vector_*.py')}


def new_folder(cfg, kind):
    base=path(Path(cfg['root'])/kind,exists=False)
    base.mkdir(parents=True,exist_ok=True)
    folder=base/str(uuid.uuid4());folder.mkdir();sync_dir(base)
    return folder


@contextmanager
def locked(folder):
    with (folder/'build.lock').open('a+b') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise VectorError('Build is busy; retry after its active operation finishes.') from exc
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)



@contextmanager
def instance_locked(cfg, *, exclusive=False):
    # Use the inspected native cwd, not a caller-selected output root or lock-file
    # directory: cloned config locators must still serialize the same instance.
    native=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
    work=path(native['cwd'],exists=False)
    if not work.is_dir():raise VectorError('Native instance cwd unavailable; repeat explicit setup.')
    with (work/'instance-operations.lock').open('a+b') as f:
        mode=fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:fcntl.flock(f,mode|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise VectorError('Instance is busy with restore/import; retry after the active operation finishes.') from exc
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def event(folder, name, **data):
    return publish(folder/f'event-{time.time_ns()}-{uuid.uuid4().hex}.json',
                   {'schema':'vector-event-1','event':name,**data})


@contextmanager
def connect(prep):
    p=path(prep['index']['path'])
    db=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
    try: yield db
    finally: db.close()


def normalized(vector):
    if not isinstance(vector,list) or not vector or any(type(x) not in (int,float) or not math.isfinite(x) for x in vector):
        raise VectorError('Expected finite nonempty vector.')
    norm=math.sqrt(math.fsum(float(x)*float(x) for x in vector))
    if norm==0 or not math.isfinite(norm): raise VectorError('Zero/nonfinite vector norm.')
    return [float(x)/norm for x in vector]


def record_at(prep, row):
    with path(prep['spool']['path']).open('rb') as f:
        f.seek(row[0]);raw=f.read(row[1])
    if le.sha(raw)!=row[2]: raise VectorError('Spool row changed; preserve build and run db-audit.')
    item=le.decode_json(raw)
    le.keys(item,{'id','payload','vector'},'spool record')
    le.keys(item['payload'],PAYLOAD,'point payload')
    if len(item['vector'])!=prep['dimension']: raise VectorError('Spool dimension mismatch.')
    normalized(item['vector'])
    return item


def record(prep, db, point_id):
    row=db.execute('select offset,length,row_sha from records where id=?',(point_id,)).fetchone()
    if row is None: raise VectorError('Unknown server point ID; full audit/recovery required.')
    item=record_at(prep,row)
    if item['id']!=point_id: raise VectorError('Derived index/record binding mismatch.')
    return item


def validate_point(prep, db, observed):
    if not isinstance(observed,dict) or not isinstance(observed.get('id'),str):
        raise VectorError('Malformed point ID.')
    expected=record(prep,db,observed['id'])
    if observed.get('payload')!=expected['payload']:
        raise VectorError('Returned point payload/source identity changed; run db-audit.')
    a=normalized(expected['vector']); b=observed.get('vector')
    if (not isinstance(b,list) or len(b)!=len(a)
        or any(type(x) not in (int,float) or not math.isfinite(x) for x in b)
        or any(abs(x-y)>1e-5+1e-5*abs(x) for x,y in zip(a,b))):
        raise VectorError('Stored vector differs from normalized original; restore/rebuild explicitly.')
    return expected


def build_purpose(sources):
    if any(s['source_sha256'] == public_policy.TEXT_SHA for s in sources):
        if len(sources) != 1 or sources[0]['chunker'] != public_policy.CHUNKER:
            raise VectorError('Use the pinned public transcript in its own collection.')
        public_policy.source(sources[0]['source'])
        return public_policy.PURPOSE
    return PURPOSE


def sources_check(prep):
    if prep['purpose'] != build_purpose(prep['sources']):
        raise VectorError('Source and database purpose disagree.')
    for source in prep['sources']:
        if digest(source['source'])!=source['source_sha256']:
            raise VectorError('Source changed/unavailable; select preserved source or rebuild explicitly.')


def load_build(filename):
    obj=read(filename,'vector-build-1')
    if obj.get('state')=='ready':
        le.keys(obj,READY,'ready manifest')
        prep=read(obj['prepared_path'],'vector-build-1')
        if digest(obj['prepared_path'])!=obj['prepared_sha256'] or prep['content_sha256']!=obj['prepared_content_sha256']:
            raise VectorError('Ready/prepared binding mismatch.')
        folder=path(obj['prepared_path']).parent
        ready=obj
    else:
        prep=obj;folder=path(filename).parent;ready=None
    le.keys(prep,PREP,'prepared manifest')
    if prep['state']!='prepared' or prep['purpose']!=build_purpose(prep['sources']):
        raise VectorError('Unsupported build state/purpose.')
    bid=uuid.UUID(prep['build_uuid'])
    if prep['collection']!='ir_db1_'+bid.hex:
        raise VectorError('Invalid physical collection binding.')
    for k in ('space_sha256','corpus_sha256'): le.hash_value(prep[k])
    for k in ('dimension','count'): le.positive(prep[k],k)
    for k in ('spool','index'):
        le.keys(prep[k],{'path','sha256','bytes'},k)
        p=path(prep[k]['path'])
        if p.parent!=folder: raise VectorError('Build file escapes build directory.')
    if ready and ready['count']!=prep['count']: raise VectorError('Ready count mismatch.')
    return prep,ready,folder


def prepare(cfg, embeddings, qualifications, *, lineage=None):
    if not embeddings or len(embeddings)!=len(qualifications):
        raise VectorError('Provide equal nonempty paired embedding/qualification inputs.')
    folder=new_folder(cfg,'builds');bid=folder.name
    artifacts=[]
    # Validate only one complete legacy artifact in memory at a time.
    space=None;common=None;sources=[];inputs=[]
    for a,q in zip(embeddings,qualifications):
        item,model=le.load_artifact(a,q,allow_public=True)
        model.check_files()
        ident={'schema':'vector-space-1','recipe':item['recipe'],'context':item['context'],
               'dimension':item['recipe']['profile']['dimension'],'metric':'Cosine',
               'db_vector_transform':'cosine-unit-f32-1'}
        current=le.sha(le.canonical(ident))
        if space and current!=space: raise VectorError('Input model/recipe spaces differ; create separate builds.')
        if any(s['source_sha256']==item['source_sha256'] for s in sources):
            raise VectorError('Duplicate source inventory; provide one version per source SHA.')
        space=current;common=(item['recipe'],item['context'])
        sources.append({k:item[k] for k in ('source','source_sha256','inventory_sha256','encoding','decoded_chars','chunker','counting_method','unicode_version')}
                       | {'count':len(item['chunks'])})
        inputs.append({'artifact':str(path(a)),'artifact_sha256':digest(a),
                       'qualification':str(path(q)),'qualification_sha256':digest(q)})
        artifacts.append((item['source_sha256'],str(path(a))))
        del item,model
    purpose=build_purpose(sources)
    sources.sort(key=lambda s:s['source_sha256'])
    corpus=le.sha(le.canonical({'schema':'vector-corpus-1','sources':[
        {k:s[k] for k in ('source_sha256','inventory_sha256','count','chunker','counting_method','unicode_version')} for s in sources]}))
    spool=folder/'records.jsonl';index=folder/'index.sqlite'
    db=sqlite3.connect(index)
    db.executescript('''pragma journal_mode=DELETE; create table records(id text primary key,
       chunk_key text unique,source text,section text,ordinal integer,offset integer,length integer,row_sha text);
       create index predicates on records(source,section);
       create table counts(source text,section_key text,n integer,primary key(source,section_key));''')
    count=0
    try:
        with spool.open('xb') as f:
            for _,a in sorted(artifacts):
                artifact=le.read_sealed(a,'learning-embeddings-1')
                for c in artifact['chunks']:
                    ck=le.sha(le.canonical({'schema':'vector-chunk-1','source_sha256':artifact['source_sha256'],
                        'inventory_sha256':artifact['inventory_sha256'],'ordinal':c['ordinal'],
                        'start':c['start'],'end':c['end'],'text_sha256':le.sha(c['text'].encode('utf-8'))}))
                    payload={k:c[k] for k in ('ordinal','start','end','text','section','oversized_heading')}
                    payload.update(schema='vector-point-1',build_uuid=bid,space_sha256=space,corpus_sha256=corpus,
                        chunk_key=ck,source_sha256=artifact['source_sha256'],inventory_sha256=artifact['inventory_sha256'],
                        text_sha256=le.sha(c['text'].encode('utf-8')))
                    point={'id':str(uuid.uuid5(uuid.NAMESPACE_URL,f'insurance-rag:db1:{bid}:{ck}')),
                           'payload':payload,'vector':c['vector']}
                    raw=le.canonical(point)+b'\n'
                    if len(le.canonical({'points':[point]}))>cfg['batch_bytes']:
                        raise VectorError('Single point exceeds configured request limit; new config/output required.')
                    offset=f.tell();f.write(raw)
                    db.execute('insert into records values(?,?,?,?,?,?,?,?)',
                        (point['id'],ck,payload['source_sha256'],payload['section'],c['ordinal'],offset,len(raw),le.sha(raw)))
                    section_key=le.canonical(c['section']).decode()
                    db.execute('insert into counts values(?,?,1) on conflict(source,section_key) do update set n=n+1',
                               (payload['source_sha256'],section_key))
                    count+=1
                    if count%cfg['batch_points']==0: db.commit()
                del artifact
            f.flush();os.fsync(f.fileno())
        db.commit()
        if db.execute('pragma integrity_check').fetchone()!=('ok',): raise VectorError('Spool index invalid.')
    finally: db.close()
    with index.open('rb') as f: os.fsync(f.fileno())
    prep={'schema':'vector-build-1','state':'prepared','build_uuid':bid,'collection':'ir_db1_'+uuid.UUID(bid).hex,
          'purpose':purpose,'space_sha256':space,'corpus_sha256':corpus,'recipe':common[0],'context':common[1],
          'dimension':common[0]['profile']['dimension'],'sources':sources,'inputs':inputs,'count':count,
          'producers':fingerprint(),'runtime_lock_sha256':digest(cfg['runtime_lock']),'lineage':lineage,
          'spool':{'path':str(spool),'sha256':digest(spool),'bytes':spool.stat().st_size},
          'index':{'path':str(index),'sha256':digest(index),'bytes':index.stat().st_size}}
    publish(folder/'prepared.json',prep)
    return folder/'prepared.json'


def full_local(prep):
    for k in ('spool','index'):
        if digest(prep[k]['path'])!=prep[k]['sha256']:
            raise VectorError(k+' integrity mismatch; use a valid preserved build/spool.')
    for item in prep['inputs']:
        if digest(item['artifact'])!=item['artifact_sha256'] or digest(item['qualification'])!=item['qualification_sha256']:
            raise VectorError('Original artifact/qualification changed; preserve and recover explicitly.')
    sources_check(prep)
    with connect(prep) as db:
        if db.execute('pragma integrity_check').fetchone()!=('ok',) or db.execute('select count(*) from records').fetchone()[0]!=prep['count']:
            raise VectorError('Derived index incomplete/corrupt; rebuild into new output.')


def live(cfg, prep, *, restoring=False):
    state=runtime(cfg)
    if not restoring and state['lock_sha256']!=prep['runtime_lock_sha256']:
        raise VectorError('Build runtime lock differs; use explicit isolated restore/rebuild.')
    store=Store(cfg)
    if store.version()!=state['version']: raise VectorError('Server version differs from pinned runtime.')
    return store,state


def settings(store, prep):
    info=store.info(prep['collection'])
    if not isinstance(info,dict):raise VectorError('Malformed collection info response; inspect service and retry audit.')
    if info.get('status') not in ('green','yellow'):
        raise VectorError('Collection unhealthy; inspect service and retry audit.')
    result=info.get('config')
    if not isinstance(result,dict) or not isinstance(result.get('params'),dict):
        raise VectorError('Malformed collection configuration response; inspect service and retry audit.')
    v=result['params'].get('vectors');h=result.get('hnsw_config')
    if not isinstance(v,dict) or not isinstance(h,dict):
        raise VectorError('Malformed vector/index configuration response.')
    if (v.get('size')!=prep['dimension'] or v.get('distance')!='Cosine' or v.get('on_disk') is not True
        or v.get('datatype') not in (None,'float32','Float32') or h.get('m')!=16 or h.get('ef_construct')!=100
        or h.get('on_disk') is not True or result['params'].get('on_disk_payload') is not True
        or result['params'].get('shard_number')!=1 or result['params'].get('replication_factor')!=1
        or result.get('quantization_config') is not None):
        raise VectorError('Collection vector/index configuration incompatible with prepared build.')
    indexes=info.get('payload_schema',{})
    if not isinstance(indexes,dict) or any(not isinstance(indexes.get(k,{}),dict) for k in ('source_sha256','section')):
        raise VectorError('Malformed payload index response.')
    if any(indexes.get(k,{}).get('data_type')!='keyword' for k in ('source_sha256','section')):
        raise VectorError('Required source/section keyword index absent.')
    return result


def scan(store,prep,folder, *, complete):
    expected=read(folder/'collection.json','vector-collection-1')['settings']
    actual=settings(store,prep)
    if actual!=expected: raise VectorError('Collection settings changed; use a new build.')
    count=0;previous=None
    with connect(prep) as db:
        for item in store.scroll(prep['collection']):
            current=uuid.UUID(item['id']).int
            if previous is not None and current<=previous: raise VectorError('Duplicate/unordered scroll; audit refused.')
            previous=current;validate_point(prep,db,item);count+=1
    if store.count(prep['collection'])!=count or (complete and count!=prep['count']):
        raise VectorError('Collection point count incomplete/changed; explicit resume/recovery required.')
    return actual,count


def _audit(cfg, filename, *, restoring=False):
    begin=time.monotonic();prep,ready,folder=load_build(filename)
    full_local(prep);store,state=live(cfg,prep,restoring=restoring)
    st,n=scan(store,prep,folder,complete=True)
    sources_check(prep)
    if runtime(cfg)!=state: raise VectorError('Runtime changed during audit; repeat audit.')
    files={str(path(prep[k]['path'])):identity(prep[k]['path']) for k in ('spool','index')}
    for item in prep['inputs']:
        for k in ('artifact','qualification'): files[str(path(item[k]))]=identity(item[k])
    if ready is None:
        return {'schema':'vector-prepared-audit-1','observed_count':n,'runtime':state}
    return {'schema':'vector-audit-1','ready_sha256':digest(folder/'ready.json'),
            'prepared_sha256':digest(folder/'prepared.json'),'build_uuid':prep['build_uuid'],
            'space_sha256':prep['space_sha256'],'corpus_sha256':prep['corpus_sha256'],
            'runtime':state,'settings':st,'expected_count':prep['count'],'observed_count':n,
            'files':files,'audited_ns':time.time_ns(),'seconds':time.monotonic()-begin}


def check_recovery(cfg, filename, recovery_path):
    recovered=read(recovery_path,'vector-recovery-1')
    le.keys(recovered,{'schema','ready_sha256','backup_sha256','runtime','audit_sha256','content_sha256'},'recovery receipt')
    if recovered['ready_sha256']!=digest(filename): raise VectorError('Recovery/ready binding changed.')
    current=runtime(cfg)
    if {k:v for k,v in current.items() if k!='started_at'}!={k:v for k,v in recovered['runtime'].items() if k!='started_at'}:
        raise VectorError('Recovery runtime identity differs; restore into approved isolated instance.')
    return recovered


def audit(cfg, filename, *, restoring=False, recovery_path=None):
    if recovery_path is not None:
        check_recovery(cfg,filename,recovery_path);restoring=True
    _,_,folder=load_build(filename)
    with locked(folder):
        result=_audit(cfg,filename,restoring=restoring)
        output=folder/f'audit-{uuid.uuid4()}.json'
        publish(output,result)
    return output


def target(cfg, ready, receipt, *, recovery=None):
    return {'schema':'vector-target-1','ready':str(path(ready)),'ready_sha256':digest(ready),
            'audit':str(path(receipt)),'audit_sha256':digest(receipt),
            'top_k':3,'exact':True,'hnsw_ef':128,'recovery':recovery}


def resume(cfg, filename):
    with instance_locked(cfg):
        return _resume(cfg,filename)


def _resume(cfg, filename):
    prep,ready,folder=load_build(filename)
    with locked(folder):
        full_local(prep);store,state=live(cfg,prep)
        if ready:
            result=_audit(cfg,folder/'ready.json')
            receipt=folder/f'audit-{uuid.uuid4()}.json';publish(receipt,result)
        else:
            exists=any(x['name']==prep['collection'] for x in store.collections())
            meta=folder/'collection.json'
            if not exists:
                if meta.exists(): raise VectorError('Previously acknowledged collection missing; restore/rebuild, do not recreate.')
                event(folder,'create-attempt',collection=prep['collection'])
                store.request('PUT',f'/collections/{prep["collection"]}',{
                    'vectors':{'size':prep['dimension'],'distance':'Cosine','on_disk':True,'datatype':'float32'},
                    'on_disk_payload':True,'hnsw_config':{'m':16,'ef_construct':100,'on_disk':True},
                    'shard_number':1,'replication_factor':1})
                # Record acknowledgement before separate index requests, allowing explicit recovery.
                event(folder,'create-acknowledged',collection=prep['collection'])
                for field in ('source_sha256','section'):
                    store.request('PUT',f'/collections/{prep["collection"]}/index?wait=true',{'field_name':field,'field_schema':'keyword'})
                publish(meta,{'schema':'vector-collection-1','settings':settings(store,prep),
                              'build_uuid':prep['build_uuid'],'prepared_sha256':digest(folder/'prepared.json')})
            elif not meta.exists():
                # Known acknowledged empty create may have failed during index creation.
                acks=[read(p,'vector-event-1') for p in folder.glob('event-*.json')]
                if store.count(prep['collection'])!=0 or not any(e.get('event')=='create-acknowledged' for e in acks):
                    raise VectorError('Existing collection identity/creation uncertain; preserve it and use fresh UUID.')
                for field in ('source_sha256','section'):
                    store.request('PUT',f'/collections/{prep["collection"]}/index?wait=true',{'field_name':field,'field_schema':'keyword'})
                publish(meta,{'schema':'vector-collection-1','settings':settings(store,prep),
                              'build_uuid':prep['build_uuid'],'prepared_sha256':digest(folder/'prepared.json')})
            binding=read(meta,'vector-collection-1')
            if binding['build_uuid']!=prep['build_uuid'] or binding['prepared_sha256']!=digest(folder/'prepared.json'):
                raise VectorError('Collection creation binding changed.')
            scan(store,prep,folder,complete=False)
            with path(prep['spool']['path']).open('rb') as f:
                batch=[]
                for raw in f:
                    point=le.decode_json(raw)
                    candidate=batch+[point]
                    if batch and (len(candidate)>cfg['batch_points'] or len(le.canonical({'points':candidate}))>cfg['batch_bytes']):
                        store.request('PUT',f'/collections/{prep["collection"]}/points?wait=true',{'points':batch})
                        batch=[]
                    batch.append(point)
                if batch: store.request('PUT',f'/collections/{prep["collection"]}/points?wait=true',{'points':batch})
            _audit(cfg,folder/'prepared.json')
            publish(folder/'ready.json',{'schema':'vector-build-1','state':'ready',
                'prepared_path':str(folder/'prepared.json'),'prepared_sha256':digest(folder/'prepared.json'),
                'prepared_content_sha256':prep['content_sha256'],'collection_settings_sha256':digest(meta),
                'count':prep['count'],'completed_ns':time.time_ns()})
            receipt=folder/f'audit-{uuid.uuid4()}.json'
            publish(receipt,_audit(cfg,folder/'ready.json'))
        output=folder/f'target-{uuid.uuid4()}.json'
        publish(output,target(cfg,folder/'ready.json',receipt))
        return output


def import_build(cfg, embeddings, qualifications):
    prepared=prepare(cfg,embeddings,qualifications)
    try: return resume(cfg,prepared)
    except Exception as exc:
        raise VectorError(f'Import incomplete; preserve {prepared}. Explicit db-resume after correcting: {exc}') from exc


def backup(cfg, filename, *, recovery_path=None):
    prep,ready,folder=load_build(filename)
    if ready is None: raise VectorError('Backup requires ready build.')
    receipt=audit(cfg,filename,recovery_path=recovery_path)
    with locked(folder):
        store,state=live(cfg,prep,restoring=recovery_path is not None)
        audited=read(receipt,'vector-audit-1')['runtime']
        if state!=audited:raise VectorError('Runtime changed after backup audit; create a fresh audited backup.')
        snap=store.request('POST',f'/collections/{prep["collection"]}/snapshots?wait=true',{})
        name=snap['name']
        if Path(name).name!=name: raise VectorError('Invalid snapshot name.')
        out=new_folder(cfg,'backups')
        store.download(f'/collections/{prep["collection"]}/snapshots/{name}',out/'collection.snapshot')
        if type(snap.get('size')) is not int or (out/'collection.snapshot').stat().st_size!=snap['size']:
            raise VectorError('Snapshot byte count incomplete; preserve invalid backup and retry to a new output.')
        if snap.get('checksum') is not None:
            le.hash_value(snap['checksum'])
            if digest(out/'collection.snapshot')!=snap['checksum']:raise VectorError('Snapshot server checksum mismatch.')
        for src,name in ((folder/'prepared.json','prepared.json'),(folder/'ready.json','ready.json'),
                         (folder/'collection.json','collection.json'),(path(prep['spool']['path']),'records.jsonl'),
                         (path(prep['index']['path']),'index.sqlite'),(path(receipt),'audit.json'),
                         (path(cfg['runtime_lock']),'runtime-lock.json')):
            with src.open('rb') as a, (out/name).open('xb') as b:
                shutil.copyfileobj(a,b,1024*1024);b.flush();os.fsync(b.fileno())
        files={p.name:digest(p) for p in out.iterdir() if p.is_file()}
        lock=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
        dependencies=[{'kind':'source','path':s['source'],'sha256':s['source_sha256'],'included':False} for s in prep['sources']]
        dependencies += [{'kind':k,'path':i[k],'sha256':i[k+'_sha256'],'included':False}
                         for i in prep['inputs'] for k in ('artifact','qualification')]
        dependencies += [{'kind':'model','path':str(path(Path(prep['recipe']['profile']['model_dir'])/name)),
                          'sha256':info['sha256'],'included':False} for name,info in prep['recipe']['profile']['files'].items()]
        if runtime(cfg)!=audited:raise VectorError('Runtime changed after backup audit; partial backup preserved, retry a fresh backup.')
        publish(out/'backup.json',{'schema':'vector-backup-2','files':files,'collection':prep['collection'],
            'ready_sha256':digest(filename),'runtime':read(receipt,'vector-audit-1')['runtime'],
            'executable':{'path':lock['binary'],'sha256':lock['binary_sha256'],'included':False,'availability':'external-pinned-executable-required'},
            'dependencies':dependencies,'self_contained':False,'recovery_verified':False})
        return out/'backup.json'


def restore(cfg, backup_path):
    with instance_locked(cfg,exclusive=True):
        return _restore(cfg,backup_path)


def _restore(cfg, backup_path):
    bundle=read(backup_path,'vector-backup-2');base=path(backup_path).parent
    le.keys(bundle,{'schema','files','collection','ready_sha256','runtime','executable','dependencies',
                    'self_contained','recovery_verified','content_sha256'},'backup')
    for name,h in bundle['files'].items():
        if Path(name).name!=name or digest(base/name)!=h: raise VectorError('Backup checksum/path invalid.')
    required={'prepared.json','ready.json','collection.json','records.jsonl','index.sqlite','audit.json','runtime-lock.json','collection.snapshot'}
    if set(bundle['files'])!=required: raise VectorError('Backup file inventory incomplete.')
    state=runtime(cfg);store=Store(cfg)
    if state['executable_sha256']!=bundle['runtime']['executable_sha256'] or state['version']!=bundle['runtime']['version'] or store.version()!=state['version']:
        raise VectorError('Restore requires exact recorded executable/version; no automatic download.')
    if state['id']==bundle['runtime']['id'] or store.collections():
        raise VectorError('Restore requires a separately provisioned empty instance; existing data preserved.')
    original=read(base/'ready.json','vector-build-1')
    if digest(base/'ready.json')!=bundle['ready_sha256']: raise VectorError('Backup ready binding invalid.')
    prep=read(base/'prepared.json','vector-build-1')
    # Kept references deliberately require the retained original build directory/layout.
    folder=path(original['prepared_path'],exists=False).parent
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('prepared.json','ready.json','collection.json','records.jsonl','index.sqlite'):
        destination=folder/name
        if destination.exists():
            if digest(destination)!=bundle['files'][name]:
                raise VectorError('Retained build differs from backup; no overwrite permitted.')
        else:
            with (base/name).open('rb') as src, destination.open('xb') as dst:
                shutil.copyfileobj(src,dst,1024*1024);dst.flush();os.fsync(dst.fileno())
    sync_dir(folder)
    if digest(folder/'prepared.json')!=original['prepared_sha256']:
        raise VectorError('Retained original build metadata unavailable/changed.')
    # Restore snapshot only after all local data needed to audit is verified.
    full_local(prep)
    store.upload_snapshot(bundle['collection'],base/'collection.snapshot')
    receipt=audit(cfg,folder/'ready.json',restoring=True)
    recovery=folder/f'recovery-{uuid.uuid4()}.json'
    publish(recovery,{'schema':'vector-recovery-1','ready_sha256':digest(folder/'ready.json'),
        'backup_sha256':digest(backup_path),'runtime':state,'audit_sha256':digest(receipt)})
    out=folder/f'target-{uuid.uuid4()}.json'
    publish(out,target(cfg,folder/'ready.json',receipt,recovery={'path':str(recovery),'sha256':digest(recovery)}))
    return out


def rebuild(cfg, filename=None, *, backup_path=None):
    """Rebuild from preserved original vectors without model inference."""
    if (filename is None)==(backup_path is None):raise VectorError('Choose exactly one original build or backup bundle.')
    if backup_path is not None:
        bundle=read(backup_path,'vector-backup-2');old_folder=path(backup_path).parent
        required={'prepared.json','ready.json','collection.json','records.jsonl','index.sqlite','audit.json','runtime-lock.json','collection.snapshot'}
        if set(bundle['files'])!=required:raise VectorError('Backup inventory incomplete.')
        for name,h in bundle['files'].items():
            if Path(name).name!=name:raise VectorError('Backup path invalid.')
            if name!='collection.snapshot' and digest(old_folder/name)!=h:
                raise VectorError('Backup rebuild metadata/spool integrity mismatch.')
        if digest(old_folder/'ready.json')!=bundle['ready_sha256']:raise VectorError('Backup ready binding mismatch.')
        old=read(old_folder/'prepared.json','vector-build-1');le.keys(old,PREP,'backup prepared')
        old['spool']=dict(old['spool'],path=str(old_folder/'records.jsonl'))
        old['index']=dict(old['index'],path=str(old_folder/'index.sqlite'))
    else:
        old,_,old_folder=load_build(filename)
    full_local(old)
    folder=new_folder(cfg,'builds');bid=folder.name
    prep={k:v for k,v in old.items() if k!='content_sha256'}
    prep.update(build_uuid=bid,collection='ir_db1_'+uuid.UUID(bid).hex,
                runtime_lock_sha256=digest(cfg['runtime_lock']),producers=fingerprint(),
                lineage={'prepared_sha256':digest(old_folder/'prepared.json'),'method':'spool-rebuild',
                         'source_producers':old['producers']})
    index=folder/'index.sqlite';spool=folder/'records.jsonl'
    db=sqlite3.connect(index)
    db.executescript('''create table records(id text primary key,chunk_key text unique,source text,section text,
      ordinal integer,offset integer,length integer,row_sha text);create index predicates on records(source,section);
      create table counts(source text,section_key text,n integer,primary key(source,section_key));''')
    try:
        with path(old['spool']['path']).open('rb') as src, spool.open('xb') as dst:
            for raw in src:
                item=le.decode_json(raw);p=item['payload'];p['build_uuid']=bid
                item['id']=str(uuid.uuid5(uuid.NAMESPACE_URL,f'insurance-rag:db1:{bid}:{p["chunk_key"]}'))
                raw=le.canonical(item)+b'\n';offset=dst.tell();dst.write(raw)
                db.execute('insert into records values(?,?,?,?,?,?,?,?)',(item['id'],p['chunk_key'],p['source_sha256'],
                    p['section'],p['ordinal'],offset,len(raw),le.sha(raw)))
                db.execute('insert into counts values(?,?,1) on conflict(source,section_key) do update set n=n+1',
                           (p['source_sha256'],le.canonical(p['section']).decode()))
            dst.flush();os.fsync(dst.fileno())
        db.commit()
    finally: db.close()
    with index.open('rb') as f: os.fsync(f.fileno())
    prep['spool']={'path':str(spool),'sha256':digest(spool),'bytes':spool.stat().st_size}
    prep['index']={'path':str(index),'sha256':digest(index),'bytes':index.stat().st_size}
    publish(folder/'prepared.json',prep)
    return resume(cfg,folder/'prepared.json')
