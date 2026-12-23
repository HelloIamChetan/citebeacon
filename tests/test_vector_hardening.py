"""Consolidated DB failure/concurrency regressions; all text/data are fictional."""
import copy
import errno
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from insurance_rag import learning_embeddings as le,vector_builds as vb,vector_search as vs
from insurance_rag import vector_store as st
from learning_embedding_fixtures import make_profile
from test_vector_database import ProtocolServer,test_runtime

ROOT=le.ROOT;SOURCE=ROOT/'docs/test docs/fictional_health_policy.txt'


class DatabaseHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent=ROOT/'test-results/vector-db-hardening/2026-11-29';parent.mkdir(parents=True,exist_ok=True)
        cls.scratch=Path(tempfile.mkdtemp(prefix='checks-',dir=parent))
        recipe=make_profile(cls.scratch/'model',dimension=3)
        cls.qual=cls.scratch/'qualification.json';cls.artifact=cls.scratch/'embeddings.json'
        le.qualify(recipe,cls.qual);le.embed(SOURCE,recipe,cls.qual,cls.artifact)
    def setUp(self):
        self.folder=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-',dir=self.scratch))
        self.server=ProtocolServer();self.addCleanup(self.server.close)
        self.cfg,self.state,_=test_runtime(self.folder/'a',self.server)
        self.states={self.state['instance_uuid']:self.state}
        mock=patch.object(st,'native_state',side_effect=lambda lock:copy.deepcopy(self.states[lock['instance_uuid']]))
        mock.start();self.addCleanup(mock.stop)
    def build(self,cfg=None):return vb.import_build(cfg or self.cfg,[self.artifact],[self.qual])
    def prepared(self,cfg=None):return vb.prepare(cfg or self.cfg,[self.artifact],[self.qual])
    def restored_server(self):
        server=ProtocolServer();self.addCleanup(server.close)
        cfg,state,_=test_runtime(self.folder/'b',server,label='b');self.states[state['instance_uuid']]=state
        return cfg,server
    def gated_restore(self,cfg,backup):
        entered=threading.Event();release=threading.Event();results=[]
        original=st.Store.upload_snapshot
        def upload(store,*args):
            if not entered.is_set():
                entered.set()
                if not release.wait(10):raise RuntimeError('Test barrier timed out')
            return original(store,*args)
        def worker():
            try:results.append(vb.restore(cfg,backup))
            except Exception as exc:results.append(exc)
        patcher=patch.object(st.Store,'upload_snapshot',new=upload);patcher.start()
        thread=threading.Thread(target=worker);thread.start()
        self.assertTrue(entered.wait(10),'first restore must reach upload')
        def finish():
            release.set();thread.join(15);patcher.stop()
            self.assertFalse(thread.is_alive(),'restore thread must finish')
        return results,finish
    def test_second_restore_cannot_pass_same_empty_instance_check(self):
        target=self.build();ready=vs.load_target(target)['ready'];backup=vb.backup(self.cfg,ready)
        cfg,server=self.restored_server();results,finish=self.gated_restore(cfg,backup)
        try:
            with self.assertRaisesRegex(st.VectorError,'Instance is busy'):vb.restore(cfg,backup)
            self.assertEqual(server.collections,{})
        finally:finish()
        self.assertEqual(len(results),1);self.assertIsInstance(results[0],Path)
    def test_import_cannot_mutate_instance_while_restore_is_in_flight(self):
        target=self.build();ready=vs.load_target(target)['ready'];backup=vb.backup(self.cfg,ready)
        cfg,server=self.restored_server();results,finish=self.gated_restore(cfg,backup)
        try:
            with self.assertRaisesRegex(st.VectorError,'Instance is busy'):self.build(cfg)
            self.assertEqual(server.collections,{})
        finally:finish()
        self.assertEqual(len(results),1);self.assertIsInstance(results[0],Path)
    def test_relocated_config_alias_cannot_bypass_restore_lock(self):
        target=self.build();backup=vb.backup(self.cfg,vs.load_target(target)['ready'])
        cfg,server=self.restored_server()
        alias=self.folder/'alias';alias.mkdir();lock_copy=alias/'lock.json'
        lock_copy.write_bytes(Path(cfg['runtime_lock']).read_bytes())
        alternate=dict(cfg,runtime_lock=str(lock_copy),root=str(alias/'different-output-root'))
        results,finish=self.gated_restore(cfg,backup)
        try:
            with self.assertRaisesRegex(st.VectorError,'Instance is busy'):vb.restore(alternate,backup)
            self.assertEqual(server.collections,{})
        finally:finish()
        self.assertIsInstance(results[0],Path)
    def test_backup_restart_after_snapshot_download_refuses_complete_manifest(self):
        target=self.build();ready=vs.load_target(target)['ready'];original=st.Store.download
        def download_then_restart(store,*args):
            original(store,*args);self.state['start']='restarted-during-backup-download'
        with patch.object(st.Store,'download',new=download_then_restart):
            with self.assertRaisesRegex(st.VectorError,'Runtime changed after backup audit'):vb.backup(self.cfg,ready)
        backups=list((Path(self.cfg['root'])/'backups').iterdir())
        self.assertEqual(len(backups),1)
        self.assertTrue((backups[0]/'collection.snapshot').exists())
        self.assertFalse((backups[0]/'backup.json').exists())

    def test_backup_runtime_restart_between_audit_and_snapshot_is_refused(self):
        target=self.build();ready=vs.load_target(target)['ready'];original=vb.audit
        def audit_then_restart(*args,**kwargs):
            result=original(*args,**kwargs);self.state['start']='restarted-after-audit';return result
        with patch.object(vb,'audit',side_effect=audit_then_restart):
            with self.assertRaisesRegex(st.VectorError,'Runtime changed after backup audit'):vb.backup(self.cfg,ready)
    def test_full_disk_at_ready_publication_preserves_data_and_can_resume(self):
        prepared=self.prepared();folder=prepared.parent;original=vb.publish
        def no_space(filename,obj):
            if obj.get('state')=='ready':raise OSError(errno.ENOSPC,'Injected full-disk condition')
            return original(filename,obj)
        with patch.object(vb,'publish',side_effect=no_space):
            with self.assertRaises(OSError):vb.resume(self.cfg,prepared)
        self.assertFalse((folder/'ready.json').exists())
        self.assertEqual(len(next(iter(self.server.collections.values()))['points']),9)
        target=vb.resume(self.cfg,prepared)
        self.assertEqual(vs.query(self.cfg,target,'room')['matched_count'],9)
    def test_failed_atomic_link_preserves_temp_and_never_publishes_success(self):
        output=self.folder/'not-published.json'
        with patch.object(st.os,'link',side_effect=OSError(errno.ENOSPC,'Injected link failure')):
            with self.assertRaises(OSError):st.publish(output,{'schema':'test'})
        self.assertFalse(output.exists());self.assertTrue(list(self.folder.glob('.publish-*')))
    def test_query_token_overflow_has_no_partial_output(self):
        target=self.build();output=self.folder/'overflow.json'
        with self.assertRaises(ValueError):vs.query(self.cfg,target,'room '*600,output=output)
        self.assertFalse(output.exists())
    def test_http_redirect_never_reaches_target_service(self):
        target=self.server
        class Redirect(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                self.send_response(302);self.send_header('Location',f'http://127.0.0.1:{target.server.server_port}/');self.end_headers()
        server=ThreadingHTTPServer(('127.0.0.1',0),Redirect)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            cfg=dict(self.cfg,endpoint=f'http://127.0.0.1:{server.server_port}')
            with self.assertRaisesRegex(st.VectorError,'Redirect refused'):st.Store(cfg).version()
            self.assertEqual(self.server.calls,[])
        finally:server.shutdown();server.server_close();thread.join()
    def test_request_body_limit_refuses_before_network(self):
        cfg=dict(self.cfg,batch_bytes=8)
        with self.assertRaisesRegex(st.VectorError,'byte limit'):
            st.Store(cfg).request('POST','/collections/test/points',{'points':[{'payload':'fictional'}]})
        self.assertEqual(self.server.calls,[])
    def test_independent_builds_can_resume_concurrently(self):
        builds=[self.prepared(),self.prepared()];results=[]
        def worker(p):
            try:results.append(vb.resume(self.cfg,p))
            except Exception as exc:results.append(exc)
        threads=[threading.Thread(target=worker,args=(p,)) for p in builds]
        for t in threads:t.start()
        for t in threads:t.join(15)
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(len(results),2);self.assertTrue(all(isinstance(r,Path) for r in results),results)
        self.assertEqual(len(self.server.collections),2)


if __name__=='__main__':unittest.main()
