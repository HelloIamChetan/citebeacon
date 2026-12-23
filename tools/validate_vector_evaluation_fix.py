#!/usr/bin/env python3
"""Fictional-only native D1/I1 validation; fresh isolated instances are mandatory."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from insurance_rag import learning_embeddings as le, vector_builds as vb, vector_search as vs, vector_eval as ve
from insurance_rag.vector_store import Store, VectorError, config, digest, path, publish, read


def load_tool(name,filename):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(filename))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','restore-config','source-target','source-backup','output'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args();cfg=config(args.config);other=config(args.restore_config)
    out=path(args.output,exists=False);out.mkdir()
    if Store(cfg).collections() or Store(other).collections():raise VectorError('Use two NEW empty native instances only.')
    selected=vs.load_target(args.source_target);source,_,folder=vb.load_build(selected['ready'])
    fictional=le.ROOT/'docs/test docs/fictional_health_policy.txt'
    if len(source['sources'])!=1 or source['sources'][0]['source_sha256']!=digest(fictional):
        raise VectorError('Only the approved fictional text source is permitted.')
    preserved={str(p):digest(p) for p in (fictional,path(args.source_target),path(args.source_backup),folder/'prepared.json',folder/'ready.json')}
    for item in source['inputs']:
        for key in ('artifact','qualification'):preserved[item[key]]=digest(item[key])
    current=vb.fingerprint();assert current!=source['producers']
    normal=vb.rebuild(cfg,selected['ready']);backup=vb.rebuild(cfg,backup_path=args.source_backup)
    backup_source=read(path(args.source_backup).parent/'prepared.json','vector-build-1')
    for target,old in ((normal,source),(backup,backup_source)):
        prep,_,_=vb.load_build(vs.load_target(target)['ready'])
        assert prep['producers']==current and prep['lineage']['source_producers']==old['producers']
        for key in ('recipe','context','space_sha256','corpus_sha256','count'):assert prep[key]==old[key]
    assert vs.query(cfg,normal,'room limit')['hits']==vs.query(cfg,backup,'room limit')['hits']
    journey=load_tool('native_journey','validate_native_vector_db.py');argv=sys.argv
    try:
        sys.argv=['validate','--config',args.config,'--target',str(normal),'--restore-config',args.restore_config,'--output',str(out/'journey')]
        journey.main()
    finally:sys.argv=argv
    validation=read(out/'journey/validation.json','native-vector-validation-1')
    fresh=path(validation['current_target']);questions=le.ROOT/'config/learning-embeddings/questions.development.json'
    q=read(questions);q['questions'][0]['text']='room '*600
    content_questions=out/'content-questions.json'
    with content_questions.open('x') as handle:json.dump(q,handle)
    content=ve.evaluate(cfg,fresh,content_questions,out/'content-evaluation.json')
    assert content['summary']['denominator']==2 and content['summary']['failed']==1
    assert content['results'][0]['result']['failure_kind']=='query-content'
    ve.load_run(out/'content-evaluation.json')
    manager=load_tool('native_manager','vector_db_runtime.py');lock=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
    original=vs.query;calls=[];restart_reason=None
    def restart_after_first(*a,**kw):
        result=original(*a,**kw);calls.append(1)
        if len(calls)==1:
            with manager.managed(path(cfg['runtime_lock']).parent):manager.stop(lock,kill=True);manager.launch(lock)
        return result
    with patch.object(vs,'query',side_effect=restart_after_first):
        try:ve.evaluate(cfg,fresh,questions,out/'restart-must-not-publish.json')
        except VectorError as exc:
            restart_reason=str(exc);assert 'stale' in restart_reason or 'changed' in restart_reason
        else:raise AssertionError('Native restart was incorrectly scored as model quality.')
    assert not (out/'restart-must-not-publish.json').exists()
    receipt=vb.audit(cfg,vs.load_target(fresh)['ready']);recovered=out/'recovered-target.json'
    publish(recovered,vb.target(cfg,vs.load_target(fresh)['ready'],receipt))
    assert ve.evaluate(cfg,recovered,questions,out/'recovered-evaluation.json')['summary']['failed']==0
    # Mutate only a new disposable fictional clone, never an existing saved build.
    clone=vb.rebuild(cfg,vs.load_target(recovered)['ready']);prep,_,_=vb.load_build(vs.load_target(clone)['ready'])
    with vb.connect(prep) as db:
        point=vb.record_at(prep,db.execute('select offset,length,row_sha from records limit 1').fetchone())
    point['payload']['text']='intentionally corrupted fictional validation clone'
    Store(cfg).request('PUT',f'/collections/{prep["collection"]}/points?wait=true',{'points':[point]})
    try:ve.evaluate(cfg,clone,questions,out/'integrity-must-not-publish.json')
    except VectorError as exc:integrity_reason=str(exc);assert 'payload' in integrity_reason
    else:raise AssertionError('Native payload integrity fault was incorrectly scored.')
    assert not (out/'integrity-must-not-publish.json').exists()
    with manager.managed(path(cfg['runtime_lock']).parent):manager.stop(lock)
    command=[sys.executable,'-B','-m','insurance_rag','db-eval','--config',args.config,'--target',str(recovered),
             '--questions',str(questions),'--output',str(out/'service-must-not-publish.json')]
    failed=subprocess.run(command,cwd=le.ROOT,capture_output=True,text=True)
    assert failed.returncode==2 and 'Traceback' not in failed.stderr and not (out/'service-must-not-publish.json').exists()
    with (out/'service-error.txt').open('x') as handle:handle.write(failed.stderr)
    assert all(digest(p)==h for p,h in preserved.items())
    result=publish(out/'validation.json',{'schema':'native-vector-evaluation-fix-validation-1','status':'passed',
        'scope':'Codex execution if run by Codex; independent evidence only when actually executed by the reviewer on Mac',
        'policy':ve.FAILURE_POLICY,'normal_rebuild':str(normal),'backup_rebuild':str(backup),
        'journey':str(out/'journey/validation.json'),'restart_abort_reason':restart_reason,'integrity_abort_reason':integrity_reason,
        'content_summary':content['summary'],'service_exit_code':failed.returncode,'preserved_sha256':preserved,
        'instances':'both stopped; all data retained, including deliberately corrupted disposable clone',
        'limits':['nine fictional chunks only','no capacity/host-power-loss result','one real model; synthetic two-model coverage separately']})
    print(json.dumps({'status':result['status'],'evidence':str(out/'validation.json')}))

if __name__=='__main__':main()
