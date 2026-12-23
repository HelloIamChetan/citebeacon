"""Qualified local questions against one explicitly selected immutable DB build."""
from __future__ import annotations

import math
from pathlib import Path
import time
import uuid

from . import learning_embeddings as le
from . import vector_builds as vb
from .vector_store import (QueryContentError, QueryResultError, VectorError,
                           digest, identity, path, publish, read, runtime)

TARGET={'schema','ready','ready_sha256','audit','audit_sha256','top_k','exact','hnsw_ef','recovery','content_sha256'}


def load_target(filename):
    obj=read(filename,'vector-target-1');le.keys(obj,TARGET,'query target')
    for k in ('ready','audit'):
        if digest(obj[k])!=obj[k+'_sha256']: raise VectorError('Target '+k+' binding changed.')
    le.positive(obj['top_k'],'top_k');le.positive(obj['hnsw_ef'],'hnsw_ef')
    if obj['top_k']>100 or type(obj['exact']) is not bool: raise VectorError('top_k must be 1..100 and exact must be boolean.')
    return obj


def opened(cfg, selected, *, full_audit=False):
    obj=dict(selected);prep,ready,folder=vb.load_build(obj['ready'])
    if ready is None: raise VectorError('Queries require a published ready build.')
    recovery=obj['recovery']
    if recovery is not None:
        le.keys(recovery,{'path','sha256'},'recovery locator')
        if digest(recovery['path'])!=recovery['sha256']: raise VectorError('Recovery receipt changed.')
        vb.check_recovery(cfg,obj['ready'],recovery['path'])
    if full_audit:
        receipt=vb.audit(cfg,obj['ready'],restoring=recovery is not None)
        obj['audit']=str(receipt);obj['audit_sha256']=digest(receipt)
    audit=read(obj['audit'],'vector-audit-1');le.keys(audit,vb.AUDIT,'audit receipt')
    if digest(obj['audit'])!=obj['audit_sha256'] or digest(obj['ready'])!=obj['ready_sha256']:
        raise VectorError('Target receipt hash mismatch.')
    store,state=vb.live(cfg,prep,restoring=recovery is not None)
    if (audit['ready_sha256']!=digest(obj['ready']) or audit['prepared_sha256']!=digest(folder/'prepared.json')
        or audit['build_uuid']!=prep['build_uuid'] or audit['space_sha256']!=prep['space_sha256']
        or audit['corpus_sha256']!=prep['corpus_sha256'] or audit['runtime']!=state
        or audit['expected_count']!=prep['count'] or audit['observed_count']!=prep['count']):
        raise VectorError('Audit receipt stale/mismatched; run explicit db-audit and select its new receipt.')
    expected_files={str(path(prep[k]['path'])) for k in ('spool','index')}
    for i in prep['inputs']: expected_files.update(str(path(i[k])) for k in ('artifact','qualification'))
    if set(audit['files'])!=expected_files or any(identity(p)!=value for p,value in audit['files'].items()):
        raise VectorError('Build files changed since audit; run explicit db-audit.')
    collection=read(folder/'collection.json','vector-collection-1')
    if digest(folder/'collection.json')!=ready['collection_settings_sha256']:
        raise VectorError('Ready/settings binding mismatch.')
    actual=vb.settings(store,prep)
    if actual!=audit['settings'] or actual!=collection['settings'] or store.count(prep['collection'])!=prep['count']:
        raise VectorError('Server settings/count changed; full audit/recovery required.')
    vb.sources_check(prep)
    le.validate_effective(prep['recipe'])
    if prep['context']!=le.context(prep['recipe']): raise VectorError('Retained encoder identity unavailable/changed.')
    le.qualification(prep['inputs'][0]['qualification'],prep['recipe'])
    model=le.encoder(prep['recipe']);model.check_files()
    return obj,prep,store,state,model


def predicate(prep, db, sources, section):
    sources=[] if sources is None else list(sources)
    known={s['source_sha256'] for s in prep['sources']}
    if any(s not in known for s in sources) or len(set(sources))!=len(sources):
        raise VectorError('Unknown/duplicate source filter; select source hashes from this build.')
    if section is not None and not isinstance(section,str): raise VectorError('Section filter must be exact non-null text.')
    clauses=[];args=[];must=[]
    if sources:
        clauses.append('source in ('+','.join('?' for _ in sources)+')');args.extend(sources)
        must.append({'key':'source_sha256','match':{'any':sources}})
    count_clauses=list(clauses);count_args=list(args)
    if section is not None:
        clauses.append('section=?');args.append(section)
        count_clauses.append('section_key=?');count_args.append(le.canonical(section).decode())
        must.append({'key':'section','match':{'value':section}})
    where=(' where '+' and '.join(clauses)) if clauses else ''
    count_where=(' where '+' and '.join(count_clauses)) if count_clauses else ''
    n=db.execute('select coalesce(sum(n),0) from counts'+count_where,count_args).fetchone()[0]
    filt={'must':must} if must else None
    return where,args,n,filt


def query(cfg, target_path, question, *, output=None, sources=None, section=None,
          full_audit=False, top_k=None):
    begin=time.monotonic();producer=vb.fingerprint()
    if not isinstance(question,str) or not question.strip(): raise VectorError('Question must be nonempty text.')
    selected=load_target(target_path)
    if top_k is not None:
        le.positive(top_k,'top_k')
        if top_k>100: raise VectorError('top_k exceeds 100.')
        selected['top_k']=top_k
    selected,prep,store,state,model=opened(cfg,selected,full_audit=full_audit)
    check_seconds=time.monotonic()-begin
    enc_begin=time.monotonic()
    try:
        vectors,counts=model.embed([question],kind='query')
    except le.backend_module(prep['recipe']['backend']).ContextError as exc:
        raise QueryContentError('Query cannot fit the selected encoder context; shorten the question: '+str(exc)) from exc
    q=vb.normalized(vectors[0].tolist());encode_seconds=time.monotonic()-enc_begin
    search_begin=time.monotonic()
    with vb.connect(prep) as db:
        where,args,n,filt=predicate(prep,db,sources,section)
        observed_n=store.count(prep['collection'],filt)
        if observed_n!=n: raise VectorError('Filtered server count differs from independent spool count; full audit required.')
        small=selected['exact'] and n<=1000
        limit=n if small else min(selected['top_k'],n)
        points=[]
        if limit:
            data={'query':q,'limit':limit,'with_payload':True,'with_vector':True,
                  'params':{'exact':selected['exact'],'hnsw_ef':selected['hnsw_ef']}}
            if filt: data['filter']=filt
            points=store.request('POST',f'/collections/{prep["collection"]}/points/query',data,read_only=True).get('points')
        if not isinstance(points,list) or len(points)!=limit:
            raise QueryResultError('Missing/malformed query hits; retry the query after checking the server response.')
        if any(not isinstance(p,dict) for p in points):
            raise QueryResultError('Malformed query point; retry after checking the server response.')
        ids=[p.get('id') for p in points]
        if any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
            raise QueryResultError('Duplicate/malformed hit IDs; retry after checking the server response.')
        try:
            for point_id in ids: uuid.UUID(point_id)
        except ValueError as exc:
            raise QueryResultError('Malformed hit UUID; retry after checking the server response.') from exc
        if small:
            expected={r[0] for r in db.execute('select id from records'+where,args)}
            if set(ids)!=expected: raise VectorError('Exact candidate set differs from independent spool set.')
        hits=[]
        for p in points:
            item=vb.validate_point(prep,db,p);payload=item['payload']
            if (sources and payload['source_sha256'] not in sources) or (section is not None and payload['section']!=section):
                raise VectorError('Server returned point outside source/section filter.')
            vector=vb.normalized(item['vector'])
            score=math.fsum(x*y for x,y in zip(q,vector))
            if type(p.get('score')) not in (int,float) or not math.isfinite(p['score']):
                raise QueryResultError('Missing/nonfinite query score; retry after checking the server response.')
            if abs(score-p['score'])>1e-5:
                raise VectorError('Server cosine score disagrees with original vectors.')
            hits.append({k:payload[k] for k in ('chunk_key','source_sha256','inventory_sha256','ordinal','start','end','section','text')}|{'score':score})
        hits.sort(key=lambda h:(-h['score'],h['chunk_key']))
        hits=hits[:selected['top_k']]
    model.check_files();vb.sources_check(prep)
    if runtime(cfg)!=state: raise VectorError('Runtime changed during query; audit and retry.')
    if producer!=vb.fingerprint(): raise VectorError('Query producer changed during execution; start a new process.')
    result={'schema':'vector-query-1','status':'ok','purpose':prep['purpose'],
            'build_uuid':prep['build_uuid'],'ready_sha256':selected['ready_sha256'],
            'audit_sha256':selected['audit_sha256'],'audit_path':selected['audit'],'space_sha256':prep['space_sha256'],
            'corpus_sha256':prep['corpus_sha256'],'runtime':state,'producer':vb.fingerprint(),
            'settings':{k:selected[k] for k in ('top_k','exact','hnsw_ef')},
            'filters':{'sources':sources or [],'section':section},'matched_count':n,'server_matched_count':observed_n,
            'tie_scope':'all-candidates' if small else 'returned-candidates',
            'integrity_mode':'full' if full_audit else 'light','query_model_tokens':counts[0],
            'hits':hits,'timing':{'checks_seconds':check_seconds,'encode_seconds':encode_seconds,
            'search_seconds':time.monotonic()-search_begin,'total_seconds':time.monotonic()-begin}}
    return publish(output,result) if output else le.seal(result)
