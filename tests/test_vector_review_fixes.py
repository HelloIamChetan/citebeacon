"""Regressions for initial native DB code review I1/O1; fictional data only."""
import argparse
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag import learning_embeddings as le,vector_builds as vb,vector_search as vs
from insurance_rag import vector_store as st
from insurance_rag.vector_cli import run
from learning_embedding_fixtures import make_profile
from test_vector_database import ProtocolServer,test_runtime

ROOT=le.ROOT;SOURCE=ROOT/'docs/test docs/fictional_health_policy.txt'


class ReviewFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=ROOT/'test-results/vector-db-review-fixes/2026-11-29';folder.mkdir(parents=True,exist_ok=True)
        cls.scratch=Path(tempfile.mkdtemp(prefix='checks-',dir=folder))
        recipe=make_profile(cls.scratch/'model',dimension=3)
        cls.qual=cls.scratch/'qualification.json';cls.artifact=cls.scratch/'embeddings.json'
        le.qualify(recipe,cls.qual);le.embed(SOURCE,recipe,cls.qual,cls.artifact)
    def setUp(self):
        self.folder=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-',dir=self.scratch))
        self.server=ProtocolServer();self.addCleanup(self.server.close)
        self.cfg,self.state,self.config_path=test_runtime(self.folder/'runtime',self.server)
        p=patch.object(st,'native_state',return_value=copy.deepcopy(self.state));p.start();self.addCleanup(p.stop)
    def build(self):return vb.import_build(self.cfg,[self.artifact],[self.qual])
    def rebuilt_provenance(self,from_backup):
        selected=vs.load_target(self.build());old,_,folder=vb.load_build(selected['ready'])
        preserved={str(p):st.digest(p) for p in (folder/'ready.json',folder/'prepared.json',Path(old['spool']['path']))}
        newer=dict(old['producers']);newer['vector_builds.py']='e'*64
        backup=vb.backup(self.cfg,selected['ready']) if from_backup else None
        with patch.object(vb,'fingerprint',return_value=newer),patch.object(le,'encoder',side_effect=AssertionError('No re-embedding')):
            target=vb.rebuild(self.cfg,backup_path=backup) if from_backup else vb.rebuild(self.cfg,selected['ready'])
        new,_,_=vb.load_build(vs.load_target(target)['ready'])
        self.assertEqual(new['producers'],newer)
        self.assertEqual(new['lineage']['source_producers'],old['producers'])
        self.assertEqual(new['lineage']['prepared_sha256'],st.digest(folder/'prepared.json'))
        for key in ('recipe','context','space_sha256','corpus_sha256','count'):self.assertEqual(new[key],old[key])
        self.assertTrue(all(st.digest(p)==h for p,h in preserved.items()))
    def test_normal_spool_rebuild_records_current_writer_and_source_producers(self):self.rebuilt_provenance(False)
    def test_backup_spool_rebuild_records_current_writer_and_source_producers(self):self.rebuilt_provenance(True)
    def test_malformed_collection_info_is_exit2_without_traceback(self):
        selected=vs.load_target(self.build());stderr=io.StringIO()
        args=argparse.Namespace(command='db-audit',config=self.config_path,build=Path(selected['ready']),recovery=None)
        with patch.object(st.Store,'info',return_value=[]),contextlib.redirect_stderr(stderr):
            self.assertEqual(run(args),2)
        self.assertIn('Malformed',stderr.getvalue());self.assertNotIn('Traceback',stderr.getvalue())
    def test_invalid_result_shape_is_rejected_at_transport_boundary(self):
        store=st.Store(self.cfg)
        with patch.object(store.opener,'open',return_value=io.BytesIO(le.canonical({'status':'ok','result':[]}))):
            with self.assertRaisesRegex(st.VectorError,'Malformed'):store.info('ir_test')
    def test_malformed_query_point_is_exit2_without_output(self):
        target=self.build();output=self.folder/'not-published.json';original=st.Store.request
        def malformed(store,method,route,*args,**kwargs):
            if route.endswith('/points/query'):return {'points':[None]*9}
            return original(store,method,route,*args,**kwargs)
        args=argparse.Namespace(command='db-query',config=self.config_path,target=target,question='room',
            output=output,source_sha256=None,section=None,full_audit=False,top_k=None)
        with patch.object(st.Store,'request',new=malformed),contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(run(args),2)
        self.assertFalse(output.exists());self.assertNotIn('Traceback',stderr.getvalue())


if __name__=='__main__':unittest.main()
