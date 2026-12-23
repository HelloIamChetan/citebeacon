#!/usr/bin/env python3
"""Real-server fictional-only validation; not a capacity/production-quality benchmark."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from insurance_rag import learning_embeddings as le
from insurance_rag import vector_builds as vb
from insurance_rag import vector_search as vs
from insurance_rag import vector_eval as ve
from insurance_rag.vector_store import config,read,path,digest,publish,VectorError


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--target',required=True)
    p.add_argument('--restore-config',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();out=path(args.output,exists=False);out.mkdir()
    cfg=config(args.config);recovery_cfg=config(args.restore_config)
    selected=vs.load_target(args.target);prep,_,_=vb.load_build(selected['ready'])
    source=le.ROOT/'docs/test docs/fictional_health_policy.txt'
    if len(prep['sources'])!=1 or prep['sources'][0]['source_sha256']!=digest(source):
        raise VectorError('Live validation accepts only the existing fictional text source.')
    before={str(source):digest(source)}
    for i in prep['inputs']:
        for k in ('artifact','qualification'):before[i[k]]=digest(i[k])
    spec=importlib.util.spec_from_file_location('native_manager',le.ROOT/'tools/vector_db_runtime.py')
    manager=importlib.util.module_from_spec(spec);spec.loader.exec_module(manager)
    checks=[];question='What is the daily room-charge limit?'
    q=vs.query(cfg,args.target,question,output=out/'query-before.json')
    assert q['matched_count']==9 and len(q['hits'])==3
    artifact,model=le.load_artifact(prep['inputs'][0]['artifact'],prep['inputs'][0]['qualification'])
    vectors,_=model.embed([question],kind='query');query=vb.normalized(vectors[0].tolist())
    oracle=[]
    with vb.connect(prep) as db:
        for row in db.execute('select offset,length,row_sha from records'):
            item=vb.record_at(prep,row);score=math.fsum(a*b for a,b in zip(query,vb.normalized(item['vector'])))
            oracle.append((score,item['payload']['chunk_key']))
    oracle.sort(key=lambda x:(-x[0],x[1]))
    assert [h['chunk_key'] for h in q['hits']]==[x[1] for x in oracle[:3]]
    checks.append('nine real BGE vectors queried; ranking matches independent original-vector cosine oracle')
    filtered=vs.query(cfg,args.target,question,section=q['hits'][0]['section'],output=out/'query-filter.json')
    assert all(h['section']==q['hits'][0]['section'] for h in filtered['hits'])
    assert vs.query(cfg,args.target,question,section='absent fictional section',output=out/'query-empty.json')['hits']==[]
    checks.append('source-linked section filter and independently counted empty result')
    full=vs.query(cfg,args.target,question,full_audit=True,output=out/'query-full-audit.json')
    assert full['hits']==q['hits'];checks.append('opt-in real full audit preserves ranking')
    lock=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
    with manager.managed(path(cfg['runtime_lock']).parent):
        manager.stop(lock,kill=True);manager.launch(lock)
    try:vs.query(cfg,args.target,question)
    except VectorError as exc:
        assert 'stale' in str(exc)
    else:raise AssertionError('Restart must invalidate old audit receipt')
    receipt=vb.audit(cfg,selected['ready']);fresh=out/'reaudited-target.json'
    publish(fresh,vb.target(cfg,selected['ready'],receipt))
    after=vs.query(cfg,fresh,question,output=out/'query-after-restart.json')
    assert after['hits']==q['hits'];checks.append('actual populated DB kill/restart, stale receipt refusal and re-audited identical ranking')
    backup=vb.backup(cfg,selected['ready']);checks.append('real Qdrant snapshot size/checksum and immutable backup manifest')
    restored=vb.restore(recovery_cfg,backup)
    recovered=vs.query(recovery_cfg,restored,question,output=out/'query-restored.json')
    assert recovered['hits']==q['hits'];checks.append('snapshot restored into independently provisioned empty native instance; exact hits preserved')
    rebuilt=vb.rebuild(cfg,backup_path=backup)
    rebuilt_result=vs.query(cfg,rebuilt,question,output=out/'query-rebuilt.json')
    assert rebuilt_result['hits']==q['hits'];checks.append('backup-spool rebuild uses new UUID/collection and preserves ranking')
    questions=le.ROOT/'config/learning-embeddings/questions.development.json'
    a=ve.evaluate(cfg,fresh,questions,out/'evaluation-original.json')
    b=ve.evaluate(cfg,rebuilt,questions,out/'evaluation-rebuilt.json')
    compared=ve.compare(out/'evaluation-original.json',out/'evaluation-rebuilt.json',out/'comparison.json')
    assert not a['summary']['failed'] and not b['summary']['failed']
    assert all(delta==0 for delta in compared['delta'].values())
    checks.append('two development questions, fixed denominator and same-model rebuild A/B zero-delta control (not model superiority)')
    assert all(digest(p)==h for p,h in before.items())
    checks.append('fictional source and retained qualification/vector export unchanged')
    # Stop only the verified isolated auxiliary server; preserve every file/collection.
    recovery_lock=read(recovery_cfg['runtime_lock'],'vector-native-runtime-lock-1')
    with manager.managed(path(recovery_cfg['runtime_lock']).parent):manager.stop(recovery_lock)
    result=publish(out/'validation.json',{'schema':'native-vector-validation-1','status':'passed',
        'source_sha256':digest(source),'count':9,'dimension':prep['dimension'],
        'config':str(path(args.config)),'initial_target':str(path(args.target)),
        'current_target':str(fresh),'backup':str(backup),'restored_target':str(restored),'rebuilt_target':str(rebuilt),
        'checks':checks,'original_summary':a['summary'],'rebuilt_summary':b['summary'],
        'preserved_sha256':before,'main_server':'left running','auxiliary_server':'stopped; data preserved',
        'limits':['fictional nine-chunk corpus only','no host reboot/power-loss or large-corpus capacity result',
                  'one real embedding model only; two-model switching covered by synthetic tests',
                  'two author-labelled development questions; no production quality claim']})
    print(json.dumps({'status':result['status'],'evidence':str(out/'validation.json'),'checks':len(checks)}))

if __name__=='__main__':main()
