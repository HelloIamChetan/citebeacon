"""D1 regressions: only query failures become zeros; infrastructure fails closed."""
import copy
import argparse
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import urllib.request
from unittest.mock import patch

from insurance_rag import learning_embeddings as le, vector_builds as vb, vector_search as vs
from insurance_rag import vector_eval as ve, vector_store as st
from learning_embedding_fixtures import make_profile, write_json
from test_vector_database import ProtocolServer, test_runtime

ROOT=le.ROOT
QUESTIONS=ROOT/'config/learning-embeddings/questions.development.json'


class EvaluationPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent=ROOT/'test-results/vector-db-evaluation-fix/2026-11-29';parent.mkdir(parents=True,exist_ok=True)
        cls.scratch=Path(tempfile.mkdtemp(prefix='checks-',dir=parent))
        recipe=make_profile(cls.scratch/'model',dimension=3)
        cls.qual=cls.scratch/'qualification.json';cls.artifact=cls.scratch/'embeddings.json'
        le.qualify(recipe,cls.qual)
        le.embed(ROOT/'docs/test docs/fictional_health_policy.txt',recipe,cls.qual,cls.artifact)
    def setUp(self):
        self.folder=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-',dir=self.scratch))
        self.server=ProtocolServer();self.addCleanup(self.server.close)
        self.cfg,self.state,self.config_path=test_runtime(self.folder/'runtime',self.server)
        p=patch.object(st,'native_state',side_effect=lambda _:copy.deepcopy(self.state));p.start();self.addCleanup(p.stop)
        self.target=vb.import_build(self.cfg,[self.artifact],[self.qual])
        self.output=self.folder/'evaluation.json'
    def evaluate(self,questions=QUESTIONS):return ve.evaluate(self.cfg,self.target,questions,self.output)
    def query_envelope(self,body):
        original=urllib.request.OpenerDirector.open
        def opened(opener,request,*args,**kwargs):
            if request.full_url.split('?',1)[0].endswith('/points/query'):
                return io.BytesIO(le.canonical(body))
            return original(opener,request,*args,**kwargs)
        return patch.object(urllib.request.OpenerDirector,'open',new=opened)
    def test_transport_missing_result_aborts_evaluation_and_cli_without_output(self):
        from insurance_rag.vector_cli import run
        with self.query_envelope({'status':'ok','time':0.001}):
            with self.assertRaisesRegex(st.VectorError,'Malformed Qdrant query response'):self.evaluate()
            self.assertFalse(self.output.exists())
            args=argparse.Namespace(command='db-eval',config=self.config_path,target=self.target,
                                   questions=QUESTIONS,output=self.output,top_k=5)
            with contextlib.redirect_stderr(io.StringIO()) as stderr:self.assertEqual(run(args),2)
            self.assertIn('service',stderr.getvalue());self.assertIn('new output',stderr.getvalue())
            self.assertNotIn('Traceback',stderr.getvalue());self.assertFalse(self.output.exists())
    def test_transport_nonobject_query_result_is_actionable_integrity_abort(self):
        for result in (True,False,None,[]):
            with self.subTest(result=result),self.query_envelope({'status':'ok','result':result}):
                with self.assertRaisesRegex(st.VectorError,'Malformed Qdrant query response'):self.evaluate()
                self.assertFalse(self.output.exists())
    def test_transport_valid_result_without_points_stays_zero_in_full_denominator(self):
        with self.query_envelope({'status':'ok','result':{}}):result=self.evaluate()
        self.assertEqual(result['summary']['denominator'],2);self.assertEqual(result['summary']['failed'],2)
        self.assertTrue(all(r['result']['failure_kind']=='query-result' for r in result['results']))
        self.assertEqual(ve.load_run(self.output),result)
    def test_midrun_generic_faults_abort_without_scored_run(self):
        original=vs.query
        for i,error in enumerate((st.VectorError('service unavailable'),OSError('model file unavailable'),
                      RuntimeError('inference failed'),ValueError('qualification failed'))):
            self.output=self.folder/f'evaluation-{i}.json'
            with self.subTest(error=type(error).__name__):
                calls=[]
                def query(*args,**kwargs):
                    calls.append(1)
                    if len(calls)==2:raise error
                    return original(*args,**kwargs)
                with patch.object(vs,'query',side_effect=query):
                    with self.assertRaises((ValueError,OSError,RuntimeError)):self.evaluate()
                self.assertFalse(self.output.exists())
    def test_content_overflow_is_explicit_zero_with_complete_denominator(self):
        q=st.read(QUESTIONS);q['questions'][0]['text']='room '*600
        questions=self.folder/'questions.json';write_json(questions,q)
        result=self.evaluate(questions)
        self.assertEqual(result['schema'],'vector-evaluation-2')
        self.assertEqual(result['failure_policy'],'abort-infrastructure-zero-query-1')
        self.assertEqual(result['summary']['denominator'],2);self.assertEqual(result['summary']['failed'],1)
        self.assertEqual(result['results'][0]['result']['failure_kind'],'query-content')
        self.assertEqual(ve.load_run(self.output),result)
    def test_malformed_predictions_remain_loadable_zero_results(self):
        for i,bad in enumerate((None,[],{'status':'ok','hits':None}, {'status':'failed','reason':'unknown'})):
            self.output=self.folder/f'evaluation-{i}.json'
            with patch.object(vs,'query',return_value=bad):result=self.evaluate()
            self.assertEqual(result['summary']['denominator'],2);self.assertEqual(result['summary']['failed'],2)
            self.assertTrue(all(r['result']['failure_kind']=='query-result' for r in result['results']))
            self.assertEqual(ve.load_run(self.output),result)
    def test_missing_server_hits_stay_zero(self):
        self.server.omit_hit=True
        result=self.evaluate()
        self.assertEqual(result['summary']['failed'],2)
        self.assertEqual(result['results'][0]['result']['failure_kind'],'query-result')
    def test_malformed_points_and_scores_are_query_failures(self):
        original=st.Store.request
        for i,change in enumerate(('points','point','id','uuid','score','duplicate')):
            self.output=self.folder/f'evaluation-{i}.json'
            def malformed(store,method,route,*args,**kwargs):
                result=original(store,method,route,*args,**kwargs)
                if route.endswith('/points/query'):
                    if change=='points':return {}
                    if change=='point':result['points'][0]=None
                    if change=='id':result['points'][0]['id']=None
                    if change=='uuid':result['points'][0]['id']='invalid-uuid'
                    if change=='score':result['points'][0].pop('score')
                    if change=='duplicate':result['points'][1]=result['points'][0]
                return result
            with patch.object(st.Store,'request',new=malformed):result=self.evaluate()
            self.assertEqual(result['summary']['failed'],2)
            self.assertEqual(result['results'][0]['result']['failure_kind'],'query-result')
    def test_finite_cosine_integrity_fault_aborts(self):
        self.server.bad_score=True
        with self.assertRaisesRegex(st.VectorError,'score'):self.evaluate()
        self.assertFalse(self.output.exists())
    def test_payload_integrity_fault_aborts(self):
        collection=next(iter(self.server.collections.values()))
        point=next(iter(collection['points'].values()));point['payload']['text']='corrupt fictional clone'
        with self.assertRaises(st.VectorError):self.evaluate()
        self.assertFalse(self.output.exists())
    def test_independent_count_and_foreign_id_faults_abort(self):
        original=st.Store.count
        with patch.object(st.Store,'count',side_effect=lambda *a,**kw:original(*a,**kw)+1,autospec=True):
            with self.assertRaises(st.VectorError):self.evaluate()
        original_request=st.Store.request
        def foreign(store,method,route,*args,**kwargs):
            result=original_request(store,method,route,*args,**kwargs)
            if route.endswith('/points/query'):result['points'][0]['id']='00000000-0000-0000-0000-000000000000'
            return result
        with patch.object(st.Store,'request',new=foreign):
            with self.assertRaises(st.VectorError):self.evaluate()
        self.assertFalse(self.output.exists())
    def test_service_fault_is_cli_exit2_no_metrics_and_no_traceback(self):
        from insurance_rag.vector_cli import run
        args=argparse.Namespace(command='db-eval',config=self.config_path,target=self.target,
                                questions=QUESTIONS,output=self.output,top_k=5)
        with patch.object(vs,'query',side_effect=st.VectorError('service unavailable; restart and audit')),contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(run(args),2)
        self.assertIn('service unavailable',stderr.getvalue());self.assertNotIn('Traceback',stderr.getvalue())
        self.assertFalse(self.output.exists())
    def test_postloop_recheck_rejects_restart_even_when_every_query_overflows(self):
        original=vs.query;calls=[]
        q=st.read(QUESTIONS)
        for item in q['questions']:item['text']='room '*600
        questions=self.folder/'questions.json';write_json(questions,q)
        def query(*args,**kwargs):
            try:return original(*args,**kwargs)
            finally:
                calls.append(1)
                if len(calls)==2:self.state['start']='changed-after-last-content-failure'
        with patch.object(vs,'query',side_effect=query):
            with self.assertRaisesRegex(st.VectorError,'stale|changed'):self.evaluate(questions)
        self.assertFalse(self.output.exists())
    def test_historical_v1_and_recorded_infrastructure_failure_refused(self):
        result=self.evaluate();historical=self.folder/'historical-v1.json'
        old=copy.deepcopy(result);old.pop('content_sha256');old['schema']='vector-evaluation-1'
        old.pop('failure_policy',None);st.publish(historical,old);before=st.digest(historical)
        with self.assertRaisesRegex(st.VectorError,'historical|Historical'):ve.load_run(historical)
        self.assertEqual(st.digest(historical),before)
        for i,alter in enumerate(('policy','infrastructure')):
            bad=copy.deepcopy(result);bad.pop('content_sha256')
            if alter=='policy':bad['failure_policy']='zero-everything'
            else:
                bad['results'][0]['result']={'status':'failed','failure_kind':'infrastructure','reason':'service down'}
                bad['summary']=ve.summary(bad['questions'],bad['gold'],bad['results'],bad['k'])
            filename=self.folder/f'bad-{i}.json';st.publish(filename,bad)
            with self.assertRaises(st.VectorError):ve.load_run(filename)
    def test_comparison_binds_new_policy(self):
        a=self.evaluate();other=self.folder/'second.json';ve.evaluate(self.cfg,self.target,QUESTIONS,other)
        comparison=ve.compare(self.output,other,self.folder/'comparison.json')
        self.assertEqual(comparison['schema'],'vector-comparison-2')
        self.assertEqual(comparison['failure_policy'],a['failure_policy'])


if __name__=='__main__':unittest.main()
