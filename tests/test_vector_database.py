"""Application/protocol checks, NOT evidence of real Qdrant durability or performance."""
import copy
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import uuid

from insurance_rag import learning_embeddings as le
from insurance_rag import vector_builds as vb
from insurance_rag import vector_search as vs
from insurance_rag import vector_store as st
from insurance_rag import vector_eval as ve
from learning_embedding_fixtures import make_profile,write_json

ROOT=le.ROOT
SOURCE=ROOT/'docs/test docs/fictional_health_policy.txt'


class ProtocolServer:
    def __init__(self):
        self.collections={};self.calls=[];self.fail_upload=False;self.omit_hit=False
        self.duplicate_hit=False;self.bad_score=False;self.lie_filtered_count=False
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):self.handle_request('GET')
            def do_PUT(self):self.handle_request('PUT')
            def do_POST(self):self.handle_request('POST')
            def handle_request(self,method):
                raw=self.rfile.read(int(self.headers.get('Content-Length',0)))
                route=self.path.split('?')[0];parts=route.strip('/').split('/')
                owner.calls.append((method,self.path))
                data=json.loads(raw) if raw and not self.headers.get('Content-Type','').startswith('multipart') else None
                try:
                    if route=='/': result={'version':'test-version'}
                    elif route=='/collections':result={'collections':[{'name':k} for k in owner.collections]}
                    else:
                        name=parts[1]
                        if method=='PUT' and len(parts)==2:
                            if name in owner.collections:raise ValueError('existing')
                            config=copy.deepcopy(data)
                            config={'params':{k:v for k,v in config.items() if k!='hnsw_config'},
                                    'hnsw_config':config['hnsw_config'],'quantization_config':None,'optimizer_config':{'test':1}}
                            owner.collections[name]={'config':config,'points':{},'indexes':{}}
                            result=True
                        elif parts[-1]=='upload':
                            payload=raw.split(b'\r\n\r\n',1)[1].rsplit(b'\r\n--',1)[0]
                            owner.collections[name]=json.loads(payload);result=True
                        else:
                            c=owner.collections[name]
                            if method=='GET' and len(parts)==2:
                                result={'status':'green','config':c['config'],'payload_schema':c['indexes']}
                            elif parts[-1]=='index':
                                c['indexes'][data['field_name']]={'data_type':data['field_schema']};result={'status':'completed'}
                            elif parts[-1]=='points' and method=='PUT':
                                for p in data['points']:
                                    p=copy.deepcopy(p);p['vector']=vb.normalized(p['vector']);c['points'][p['id']]=p
                                if owner.fail_upload:
                                    owner.fail_upload=False;self.send_response(503);self.end_headers();return
                                result={'status':'completed'}
                            elif parts[-1] in ('scroll','count','query'):
                                points=sorted(c['points'].values(),key=lambda p:p['id'])
                                for clause in (data.get('filter') or {}).get('must',[]):
                                    key=clause['key'];m=clause['match']
                                    points=[p for p in points if (p['payload'][key] in m['any'] if 'any' in m else p['payload'][key]==m['value'])]
                                if parts[-1]=='count':
                                    result={'count':len(points)+(1 if owner.lie_filtered_count and data.get('filter') else 0)}
                                elif parts[-1]=='scroll':
                                    if data.get('offset'):points=[p for p in points if p['id']>=data['offset']]
                                    n=data['limit'];result={'points':points[:n],'next_page_offset':points[n]['id'] if len(points)>n else None}
                                else:
                                    points=copy.deepcopy(points)
                                    for p in points:p['score']=math.fsum(x*y for x,y in zip(data['query'],p['vector']))
                                    points.sort(key=lambda p:(-p['score'],p['id']));points=points[:data['limit']]
                                    if owner.omit_hit:points=points[:-1]
                                    if owner.duplicate_hit and len(points)>1:points[1]=copy.deepcopy(points[0])
                                    if owner.bad_score and points:points[0]['score']+=.1
                                    result={'points':points}
                            elif parts[-1]=='snapshots':result={'name':'test.snapshot','size':len(json.dumps(c).encode())}
                            elif parts[-1]=='test.snapshot':
                                body=json.dumps(c).encode();self.send_response(200);self.send_header('Content-Length',str(len(body)))
                                self.end_headers();self.wfile.write(body);return
                            else:raise ValueError('route')
                    body=json.dumps({'status':'ok','result':result}).encode()
                    self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
                except (KeyError,ValueError):self.send_response(404);self.end_headers()
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def close(self):self.server.shutdown();self.server.server_close();self.thread.join()


def test_runtime(folder,server,label='a'):
    folder.mkdir();live=folder/'live';live.mkdir();snap=folder/'snapshots';snap.mkdir();work=folder/'work';work.mkdir()
    instance=str(uuid.uuid5(uuid.NAMESPACE_DNS,'synthetic-native-'+label));port=server.server.server_port
    binary=folder/'synthetic-binary';binary.write_bytes(b'not executable: native protocol-test fixture')
    server_file=folder/'config.yaml'
    write_json(server_file,{'telemetry_disabled':True,'cluster':{'enabled':False},
        'service':{'host':'127.0.0.1','http_port':port,'grpc_port':None,'enable_cors':False,'enable_static_content':False},
        'storage':{'storage_path':str(live),'snapshots_path':str(snap),'snapshots_config':{'snapshots_storage':'local'}}})
    proof=folder/'storage.json'
    st.publish(proof,{'schema':'vector-native-storage-check-1','passed':True,'storage':str(live),
        'binary_sha256':st.digest(binary),'checks':dict.fromkeys(('filesystem','kill_restart','graceful_restart'),True),
        'evidence':'synthetic protocol fixture; NOT actual native storage evidence'})
    lock=folder/'lock.json';endpoint=f'http://127.0.0.1:{port}'
    st.publish(lock,{'schema':'vector-native-runtime-lock-1','instance_uuid':instance,'binary':str(binary),
        'binary_sha256':st.digest(binary),'archive_sha256':'1'*64,'platform':'darwin/arm64','version':'test-version',
        'config_file':str(server_file),'config_sha256':st.digest(server_file),'storage':str(live),'snapshots':str(snap),
        'cwd':str(work),'process_control':str(folder/'unused-test-control.json'),'endpoint':endpoint,
        'setup_evidence':{'path':str(proof),'sha256':st.digest(proof)},'ram_budget_bytes':1024**3})
    receipt=folder/'receipt.json'
    st.publish(receipt,{'schema':'vector-native-runtime-receipt-1','lock_sha256':st.digest(lock),
        'endpoint':endpoint,'instance_uuid':instance})
    state={'instance_uuid':instance,'pid':1234,'start':'start-1','binary':str(binary),'listeners':[f'127.0.0.1:{port}']}
    cfg={'schema':'local-vector-db-config-1','endpoint':endpoint,'root':str(folder/'db'),
         'runtime_lock':str(lock),'runtime_receipt':str(receipt),'batch_points':3,'batch_bytes':4*1024**2,
         'timeout_seconds':2,'max_response_bytes':16*1024**2}
    config_path=folder/'config.json';write_json(config_path,cfg)
    return st.config(config_path),state,config_path


class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent=ROOT/'test-results/vector-db-implementation/2026-11-29';parent.mkdir(parents=True,exist_ok=True)
        cls.folder=Path(tempfile.mkdtemp(prefix='checks-',dir=parent))
        cls.models=[]
        for i,d in enumerate((3,3,5)):
            recipe=make_profile(cls.folder/f'model-{i}',dimension=d,mean=i==1)
            q=cls.folder/f'q-{i}.json';a=cls.folder/f'a-{i}.json'
            le.qualify(recipe,q);le.embed(SOURCE,recipe,q,a);cls.models.append((a,q))
    def setUp(self):
        self.out=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-',dir=self.folder))
        self.server=ProtocolServer();self.addCleanup(self.server.close)
        self.cfg,self.state,self.cfg_path=test_runtime(self.out/'runtime',self.server)
        self.states={self.state['instance_uuid']:self.state}
        patcher=patch.object(st,'native_state',side_effect=lambda lock:copy.deepcopy(self.states[lock['instance_uuid']]))
        patcher.start();self.addCleanup(patcher.stop)
    def build(self,i=0):
        a,q=self.models[i];return vb.import_build(self.cfg,[a],[q])
    def query(self,target,**kwargs):return vs.query(self.cfg,target,'room limit',**kwargs)
    def test_import_query_exact_oracle_and_no_per_query_scroll(self):
        target=self.build();prep,ready,_=vb.load_build(vs.load_target(target)['ready'])
        before=len(self.server.calls);r=self.query(target)
        self.assertEqual(r['matched_count'],9);self.assertEqual(len(r['hits']),3)
        self.assertFalse(any(route.endswith('/scroll') for _,route in self.server.calls[before:]))
        # Synthetic CLS vectors all equal, so the independent tie oracle is sorted chunk keys.
        with vb.connect(prep) as db:oracle=sorted(row[0] for row in db.execute('select chunk_key from records'))[:3]
        self.assertEqual([h['chunk_key'] for h in r['hits']],oracle)
        full=self.query(target,full_audit=True);self.assertEqual(full['integrity_mode'],'full')
        self.assertNotEqual(full['audit_sha256'],r['audit_sha256'])
    def test_configuration_only_models_equal_and_different_dimension(self):
        targets=[self.build(i) for i in range(3)]
        results=[self.query(t) for t in targets]
        self.assertEqual(len({r['space_sha256'] for r in results}),3)
        self.assertEqual(len({r['corpus_sha256'] for r in results}),1)
        self.assertEqual(len(self.server.collections),3)
    def test_interrupted_acknowledged_upload_resumes_without_duplicates(self):
        self.server.fail_upload=True
        with self.assertRaisesRegex(st.VectorError,'Import incomplete'):self.build()
        folder=next((Path(self.cfg['root'])/'builds').iterdir())
        self.assertFalse((folder/'ready.json').exists())
        target=vb.resume(self.cfg,folder/'prepared.json')
        self.assertEqual(self.query(target)['matched_count'],9)
        self.assertEqual(len(next(iter(self.server.collections.values()))['points']),9)
    def test_filters_independent_counts_empty_and_unknown(self):
        target=self.build();section=self.query(target)['hits'][0]['section']
        self.assertTrue(all(h['section']==section for h in self.query(target,section=section)['hits']))
        self.assertEqual(self.query(target,section='does-not-exist')['hits'],[])
        with self.assertRaisesRegex(st.VectorError,'Unknown'):self.query(target,sources=['0'*64])
        self.server.lie_filtered_count=True
        with self.assertRaisesRegex(st.VectorError,'Filtered server count'):self.query(target,section=section)
    def test_omission_duplicate_and_score_corruption_fail_without_output(self):
        target=self.build()
        for flag in ('omit_hit','duplicate_hit','bad_score'):
            with self.subTest(flag=flag):
                setattr(self.server,flag,True)
                output=self.out/(flag+'.json')
                with self.assertRaises(st.VectorError):self.query(target,output=output)
                self.assertFalse(output.exists());setattr(self.server,flag,False)
    def test_payload_vector_and_missing_point_corruption(self):
        target=self.build();c=next(iter(self.server.collections.values()));pid=next(iter(c['points']))
        original=copy.deepcopy(c['points'][pid]);c['points'][pid]['payload']['text']='bad'
        with self.assertRaises(st.VectorError):self.query(target,top_k=9)
        c['points'][pid]=original;c['points'][pid]['vector'][0]+=.5
        with self.assertRaises(st.VectorError):self.query(target,top_k=9)
        del c['points'][pid]
        with self.assertRaisesRegex(st.VectorError,'count changed'):self.query(target)
    def test_stale_file_identity_and_runtime_restart_require_explicit_audit(self):
        target=self.build();selected=vs.load_target(target);prep,_,_=vb.load_build(selected['ready'])
        Path(prep['spool']['path']).touch()
        with self.assertRaisesRegex(st.VectorError,'files changed'):self.query(target)
        receipt=vb.audit(self.cfg,selected['ready']);out=self.out/'fresh-target.json'
        st.publish(out,vb.target(self.cfg,selected['ready'],receipt));self.query(out)
        self.state['start']='start-2'
        with self.assertRaisesRegex(st.VectorError,'stale'):self.query(out)
        receipt=vb.audit(self.cfg,selected['ready']);out2=self.out/'restart-target.json'
        st.publish(out2,vb.target(self.cfg,selected['ready'],receipt));self.query(out2)
    def test_missing_receipt_prepared_rejection_and_ready_publication_recovery(self):
        target=self.build();selected=vs.load_target(target);prep,_,folder=vb.load_build(selected['ready'])
        with self.assertRaises(st.VectorError):vs.opened(self.cfg,dict(selected,ready=str(folder/'prepared.json')))
        with self.assertRaises(st.VectorError):vs.opened(self.cfg,dict(selected,audit=str(folder/'absent.json')))
        self.assertEqual(self.query(vb.resume(self.cfg,folder/'ready.json'))['matched_count'],9)
    def test_locks_and_mismatched_existing_points(self):
        a,q=self.models[0];prepared=vb.prepare(self.cfg,[a],[q]);folder=prepared.parent
        with vb.locked(folder):
            with self.assertRaisesRegex(st.VectorError,'busy'):vb.resume(self.cfg,prepared)
        target=vb.resume(self.cfg,prepared)
        with self.assertRaises(st.VectorError):vb.prepare(self.cfg,[a,a],[q,q])
        # Published resume audits only; it never overwrites corruption.
        c=next(iter(self.server.collections.values()));p=next(iter(c['points'].values()));p['payload']['text']='wrong'
        with self.assertRaises(st.VectorError):vb.resume(self.cfg,folder/'ready.json')
        self.assertEqual(p['payload']['text'],'wrong')
    def test_backup_isolated_restore_and_rebuild_preserve_earlier_artifacts(self):
        target=self.build();selected=vs.load_target(target);before=st.digest(selected['ready'])
        backup=vb.backup(self.cfg,selected['ready'])
        with self.assertRaises(st.VectorError):vb.restore(self.cfg,backup)
        other=ProtocolServer();self.addCleanup(other.close)
        cfg,state,_=test_runtime(self.out/'recovery',other,label='b');self.states[state['instance_uuid']]=state
        restored=vb.restore(cfg,backup)
        self.assertEqual(vs.query(cfg,restored,'room')['matched_count'],9)
        rebuilt=vb.rebuild(self.cfg,selected['ready']);self.assertEqual(self.query(rebuilt)['matched_count'],9)
        self.assertEqual(st.digest(selected['ready']),before)
        self.assertEqual(len(self.server.collections),2)
    def test_backup_tamper_refused_before_remote_write(self):
        target=self.build();selected=vs.load_target(target);backup=vb.backup(self.cfg,selected['ready'])
        (backup.parent/'collection.snapshot').write_bytes(b'bad')
        with self.assertRaisesRegex(st.VectorError,'checksum'):vb.restore(self.cfg,backup)
    def test_evaluation_and_AB_different_dimensions_fixed_failure_denominator(self):
        a=self.build(0);b=self.build(2)
        questions=ROOT/'config/learning-embeddings/questions.development.json'
        ra=self.out/'eval-a.json';rb=self.out/'eval-b.json'
        ve.evaluate(self.cfg,a,questions,ra);ve.evaluate(self.cfg,b,questions,rb)
        r=ve.compare(ra,rb,self.out/'comparison.json')
        self.assertNotEqual(r['space_a'],r['space_b'])
        original=st.read(ra,'vector-evaluation-2')
        result=ve.summary(original['questions'],original['gold'],[],5)
        self.assertEqual(result['denominator'],2);self.assertEqual(result['failed'],2)
        self.assertEqual(result['metrics']['recall@5'],0.)
        self.server.omit_hit=True
        run=ve.evaluate(self.cfg,a,questions,self.out/'failed-eval.json')
        self.assertEqual(run['summary']['failed'],2)
    def test_ready_before_receipt_crash_is_recoverable_without_rewrite(self):
        a,q=self.models[0];prepared=vb.prepare(self.cfg,[a],[q]);folder=prepared.parent
        original=vb.publish
        def crash(filename,obj):
            if obj.get('schema')=='vector-audit-1':raise OSError('simulated receipt fsync failure')
            return original(filename,obj)
        with patch.object(vb,'publish',side_effect=crash):
            with self.assertRaises(OSError):vb.resume(self.cfg,prepared)
        ready=folder/'ready.json';self.assertTrue(ready.exists());before=st.digest(ready)
        recovered=vb.resume(self.cfg,ready)
        self.assertEqual(self.query(recovered)['matched_count'],9)
        self.assertEqual(st.digest(ready),before)
    def test_restored_runtime_restart_can_be_reaudited(self):
        target=self.build();selected=vs.load_target(target);backup=vb.backup(self.cfg,selected['ready'])
        other=ProtocolServer();self.addCleanup(other.close)
        cfg,state,_=test_runtime(self.out/'recovery',other,label='b');self.states[state['instance_uuid']]=state
        restored=vb.restore(cfg,backup);recovery=vs.load_target(restored)['recovery']['path']
        state['start']='new-start'
        with self.assertRaisesRegex(st.VectorError,'stale'):vs.query(cfg,restored,'room')
        result=vs.query(cfg,restored,'room',full_audit=True)
        self.assertEqual(result['integrity_mode'],'full')
        receipt=vb.audit(cfg,selected['ready'],recovery_path=recovery)
        self.assertTrue(receipt.exists())
        self.assertTrue(vb.backup(cfg,selected['ready'],recovery_path=recovery).exists())
    def test_changed_collection_settings_and_unacknowledged_empty_name_refused(self):
        target=self.build();c=next(iter(self.server.collections.values()))
        c['config']['hnsw_config']['m']=8
        with self.assertRaisesRegex(st.VectorError,'configuration incompatible'):self.query(target)
        a,q=self.models[0];prepared=vb.prepare(self.cfg,[a],[q]);prep=st.read(prepared,'vector-build-1')
        self.server.collections[prep['collection']]={'config':copy.deepcopy(c['config']),'points':{},'indexes':{}}
        with self.assertRaisesRegex(st.VectorError,'identity/creation uncertain'):vb.resume(self.cfg,prepared)
    def test_confounded_comparison_and_modified_scorer_hash_refused(self):
        target=self.build();questions=ROOT/'config/learning-embeddings/questions.development.json'
        first=self.out/'first.json';second=self.out/'second.json'
        ve.evaluate(self.cfg,target,questions,first)
        data=st.read(first,'vector-evaluation-2');data.pop('content_sha256');data['controls']['exact']=False
        st.publish(second,data)
        with self.assertRaisesRegex(st.VectorError,'controls'):ve.compare(first,second,self.out/'bad-compare.json')
        self.assertFalse((self.out/'bad-compare.json').exists())
        data=st.read(first,'vector-evaluation-2');data.pop('content_sha256');data['scorer_closure']['vector_eval.py']='0'*64
        changed=self.out/'changed-scorer.json';st.publish(changed,data)
        with self.assertRaisesRegex(st.VectorError,'identity mismatch'):ve.load_run(changed)
    def test_unknown_fields_and_mismatched_qualification_refused(self):
        data=json.loads(self.cfg_path.read_text());data['silent_remote_fallback']=True
        bad=self.out/'bad-config.json';write_json(bad,data)
        with self.assertRaises(le.LearningError):st.config(bad)
        a,_=self.models[0];_,wrong=self.models[2]
        with self.assertRaises(le.LearningError):vb.prepare(self.cfg,[a],[wrong])
    def test_cli_error_is_actionable_and_creates_no_output(self):
        import subprocess,sys
        output=self.out/'cli-output.json'
        result=subprocess.run([sys.executable,'-B','-m','insurance_rag','db-query','--config',str(self.cfg_path),
            '--target',str(self.out/'missing.json'),'--question','room','--output',str(output)],capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('Preserve all partial artifacts',result.stderr)
        self.assertFalse(output.exists())

    def test_target_cli_tunes_parameters_without_rewriting_original(self):
        import argparse,contextlib,io
        from insurance_rag.vector_cli import run
        target=self.build();selected=vs.load_target(target);before=st.digest(target);output=self.out/'ann-target.json'
        args=argparse.Namespace(command='db-target',config=self.cfg_path,build=Path(selected['ready']),
            audit=Path(selected['audit']),top_k=5,ann=True,hnsw_ef=256,recovery=None,output=output)
        with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(run(args),0)
        changed=vs.load_target(output)
        self.assertFalse(changed['exact']);self.assertEqual(changed['hnsw_ef'],256)
        self.assertEqual(len(self.query(output)['hits']),5);self.assertEqual(st.digest(target),before)

    def test_corrupt_snapshot_can_rebuild_from_backup_spool_without_model_inference(self):
        target=self.build();selected=vs.load_target(target);backup=vb.backup(self.cfg,selected['ready'])
        (backup.parent/'collection.snapshot').write_bytes(b'corrupt snapshot')
        with patch.object(le,'encoder',side_effect=AssertionError('rebuild must not encode')):
            rebuilt=vb.rebuild(self.cfg,backup_path=backup)
        self.assertEqual(self.query(rebuilt)['matched_count'],9)

    def test_remote_endpoint_and_escaping_paths_refused(self):
        for value in ('http://localhost:6333','https://127.0.0.1:6333','http://127.0.0.1:6333/a','http://user@127.0.0.1:6333'):
            with self.assertRaises(st.VectorError):st.endpoint(value)
        with self.assertRaises(st.VectorError):st.path('/tmp/escape',exists=False)
    def test_published_output_never_overwritten_and_bad_runtime_refused(self):
        p=self.out/'new.json';st.publish(p,{'schema':'example'})
        with self.assertRaises(st.VectorError):st.publish(p,{'schema':'example'})
        self.state['instance_uuid']='wrong-instance'
        with self.assertRaisesRegex(st.VectorError,'identity differs'):self.build()


if __name__=='__main__':unittest.main()
