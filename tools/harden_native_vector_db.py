#!/usr/bin/env python3
"""Consolidated native DB hardening on newly provisioned fictional-only instances."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from insurance_rag import learning_embeddings as le,vector_builds as vb,vector_search as vs
from insurance_rag.vector_store import Store,VectorError,config,read,path,publish,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-config',required=True);p.add_argument('--restore-config',required=True)
    p.add_argument('--journey-restore-config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=path(a.output,exists=False);out.mkdir()
    cfg=config(a.source_config);dst=config(a.restore_config);journey_cfg=config(a.journey_restore_config)
    for c in (cfg,dst,journey_cfg):
        if Store(c).collections():raise VectorError('Hardening requires fresh empty disposable instances only.')
    spec=importlib.util.spec_from_file_location('hardening_manager',le.ROOT/'tools/vector_db_runtime.py')
    manager=importlib.util.module_from_spec(spec);spec.loader.exec_module(manager)
    exports=le.ROOT/'outputs/learning-embeddings/bge-small-2026-11-29-101638-0o66gdab'
    artifact=exports/'embeddings.json';qual=exports/'qualification.json'
    target=vb.import_build(cfg,[artifact],[qual]);selected=vs.load_target(target);ready=selected['ready']
    checks=[];backup=vb.backup(cfg,ready)
    entered=threading.Event();release=threading.Event();results=[]
    upload=Store.upload_snapshot
    def blocked_upload(store,*args):
        entered.set()
        if not release.wait(30):raise RuntimeError('Native restore scheduling barrier timed out')
        return upload(store,*args)
    def restoring():
        try:results.append(vb.restore(dst,backup))
        except Exception as exc:results.append(exc)
    with patch.object(Store,'upload_snapshot',new=blocked_upload):
        thread=threading.Thread(target=restoring);thread.start()
        assert entered.wait(30)
        try:
            for name,action in [('second restore',lambda:vb.restore(dst,backup)),
                                ('concurrent import',lambda:vb.import_build(dst,[artifact],[qual]))]:
                try:action()
                except VectorError as exc:assert 'Instance is busy' in str(exc)
                else:raise AssertionError(name+' must be excluded before server writes')
            assert Store(dst).collections()==[]
        finally:release.set();thread.join(30)
    assert not thread.is_alive() and len(results)==1 and isinstance(results[0],Path),results
    restored_result=vs.query(dst,results[0],'What is the daily room-charge limit?',output=out/'restored.json')
    assert restored_result['matched_count']==9
    checks.append('real snapshot restore serialized against second restore and import; losing operations make no server writes')
    original_audit=vb.audit;lock=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
    def audit_then_real_restart(*args,**kwargs):
        receipt=original_audit(*args,**kwargs)
        with manager.managed(path(cfg['runtime_lock']).parent):manager.stop(lock);manager.launch(lock)
        return receipt
    with patch.object(vb,'audit',side_effect=audit_then_real_restart):
        try:vb.backup(cfg,ready)
        except VectorError as exc:assert 'Runtime changed after backup audit' in str(exc)
        else:raise AssertionError('Backup may not use pre-restart audit')
    receipt=vb.audit(cfg,ready);fresh=out/'current-target.json';publish(fresh,vb.target(cfg,ready,receipt))
    checks.append('actual process restart between full audit and snapshot refuses backup publication; explicit audit recovers')
    begin=time.monotonic()
    def question(i):
        return vs.query(cfg,fresh,'What is the daily room-charge limit?',output=out/f'query-{i}.json')
    with ThreadPoolExecutor(max_workers=4) as pool:queries=list(pool.map(question,range(4)))
    assert all(q['matched_count']==9 and q['hits']==queries[0]['hits'] for q in queries)
    concurrent_seconds=time.monotonic()-begin
    checks.append('four concurrent real BGE queries preserve exact ranking/source identity on one native instance')
    overflow=out/'overflow.json'
    try:vs.query(cfg,fresh,'room '*600,output=overflow)
    except ValueError:pass
    else:raise AssertionError('Overflow must fail without truncation')
    assert not overflow.exists();checks.append('actual BGE query overflow rejects without partial successful output')
    clone=vb.rebuild(cfg,ready);c=vs.load_target(clone);prep,_,_=vb.load_build(c['ready'])
    store,_=vb.live(cfg,prep)
    with vb.connect(prep) as db:
        point_id=db.execute('select id from records order by id limit 1').fetchone()[0]
        point=vb.record(prep,db,point_id)
    point['payload']['text']='FICTIONAL HARDENING CORRUPTION'
    store.request('PUT',f'/collections/{prep["collection"]}/points?wait=true',{'points':[point]})
    for operation in (lambda:vs.query(cfg,clone,'room',output=out/'corrupt-query.json'),
                      lambda:vb.audit(cfg,c['ready'])):
        try:operation()
        except VectorError as exc:assert 'payload/source identity changed' in str(exc)
        else:raise AssertionError('Corrupt disposable clone must be refused')
    assert not (out/'corrupt-query.json').exists()
    checks.append('real corrupted payload in an isolated clone is refused by exact query and full audit; no successful partial ranking')
    # Run the complete positive recovery/eval journey on the unaffected valid build.
    validation_spec=importlib.util.spec_from_file_location('native_validation',le.ROOT/'tools/validate_native_vector_db.py')
    validator=importlib.util.module_from_spec(validation_spec);validation_spec.loader.exec_module(validator)
    argv=sys.argv
    try:
        sys.argv=['validate','--config',a.source_config,'--target',str(fresh),
                  '--restore-config',a.journey_restore_config,'--output',str(out/'journey')]
        validator.main()
    finally:sys.argv=argv
    checks.append('full real query/oracle/filter/restart/snapshot/isolated-restore/spool-rebuild/A-B journey passes after fixes')
    # All hardening fixtures are stopped, not deleted. The owner's original main is untouched.
    for c in (cfg,dst):
        managed_lock=read(c['runtime_lock'],'vector-native-runtime-lock-1')
        with manager.managed(path(c['runtime_lock']).parent):manager.stop(managed_lock)
    report=publish(out/'hardening.json',{'schema':'native-vector-hardening-1','status':'passed',
        'checks':checks,'concurrent_queries':4,'concurrent_seconds':concurrent_seconds,
        'source_config':a.source_config,'restore_config':a.restore_config,'journey_restore_config':a.journey_restore_config,
        'corrupt_clone_target':str(clone),'positive_journey':str(out/'journey/validation.json'),
        'fixture_servers':'stopped; data preserved','main_server':'not touched',
        'limits':['nine fictional chunks only','deterministic scheduling hooks and corruption injection explicitly used',
                  'timings diagnostic; no latency/capacity claim','no deletion/real-policy/paid inference/host reboot']})
    print(json.dumps({'status':report['status'],'evidence':str(out/'hardening.json')}))

if __name__=='__main__':main()
