#!/usr/bin/env python3
"""Fictional-only native validation for accepted rebuild producer-provenance fix."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from insurance_rag import vector_builds as vb,vector_search as vs
from insurance_rag.vector_store import config,digest,path,publish,read,Store


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--restore-config',required=True)
    p.add_argument('--source-target',required=True);p.add_argument('--source-backup',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();cfg=config(a.config);other=config(a.restore_config);out=path(a.output,exists=False);out.mkdir()
    if Store(cfg).collections() or Store(other).collections():raise ValueError('Use fresh empty native validation instances only.')
    old_target=vs.load_target(a.source_target);old,_,folder=vb.load_build(old_target['ready'])
    backup=read(a.source_backup,'vector-backup-2');back=read(path(a.source_backup).parent/'prepared.json','vector-build-1')
    preserved={str(folder/'prepared.json'):digest(folder/'prepared.json'),str(folder/'ready.json'):digest(folder/'ready.json'),
               str(path(a.source_target)):digest(a.source_target),str(path(a.source_backup)):digest(a.source_backup)}
    current=vb.fingerprint();assert old['producers']!=current and back['producers']!=current
    normal=vb.rebuild(cfg,old_target['ready']);fallback=vb.rebuild(cfg,backup_path=a.source_backup)
    for target,source in ((normal,old),(fallback,back)):
        prep,_,_=vb.load_build(vs.load_target(target)['ready'])
        assert prep['producers']==current and prep['lineage']['source_producers']==source['producers']
        assert prep['space_sha256']==source['space_sha256'] and prep['corpus_sha256']==source['corpus_sha256']
    normal_q=vs.query(cfg,normal,'What is the daily room-charge limit?',output=out/'normal-query.json')
    fallback_q=vs.query(cfg,fallback,'What is the daily room-charge limit?',output=out/'backup-query.json')
    assert normal_q['hits']==fallback_q['hits'] and normal_q['matched_count']==9
    spec=importlib.util.spec_from_file_location('native_journey',Path(__file__).with_name('validate_native_vector_db.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    argv=sys.argv
    try:
        sys.argv=['validate','--config',a.config,'--target',str(normal),'--restore-config',a.restore_config,'--output',str(out/'journey')]
        module.main()
    finally:sys.argv=argv
    assert all(digest(p)==h for p,h in preserved.items())
    spec=importlib.util.spec_from_file_location('native_manager',Path(__file__).with_name('vector_db_runtime.py'))
    manager=importlib.util.module_from_spec(spec);spec.loader.exec_module(manager)
    lock=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
    with manager.managed(path(cfg['runtime_lock']).parent):manager.stop(lock)
    result=publish(out/'review-fix-validation.json',{'schema':'native-vector-review-fixes-1','status':'passed',
        'normal_target':str(normal),'backup_target':str(fallback),'current_producers':current,
        'source_producers_normal':old['producers'],'source_producers_backup':back['producers'],
        'preserved_sha256':preserved,'points_per_build':9,'journey':str(out/'journey/validation.json'),
        'scope':'Codex native execution, NOT independent reviewer evidence; fictional text only',
        'fixture_instances':'stopped; all data preserved'})
    print(json.dumps({'status':result['status'],'evidence':str(out/'review-fix-validation.json')}))

if __name__=='__main__':main()
