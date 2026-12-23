"""Consolidated local CLI/persistence/concurrency checks after owner milestone."""
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from insurance_rag import learning_embeddings as le
from insurance_rag import learning_eval as ev
from learning_embedding_fixtures import make_profile,write_json,sha

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'docs/test docs/fictional_health_policy.txt'


class LearningHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=ROOT/'test-results/learning-embeddings-hardening/2026-11-29'
        cls.scratch=Path(tempfile.mkdtemp(prefix='checks-',dir=folder))
        cls.recipe=make_profile(cls.scratch/'model',dimension=5,mean=True,external=True)
        cls.q=cls.scratch/'qualification.json';le.qualify(cls.recipe,cls.q)
        cls.a=cls.scratch/'artifact.json';le.embed(SOURCE,cls.recipe,cls.q,cls.a)
        text=SOURCE.read_bytes().decode();start=text.index('Room charges are covered')
        cls.questions=write_json(cls.scratch/'questions.json',{'schema':'learning-questions-1',
          'source_sha256':le.sha(SOURCE.read_bytes()),'label_status':'author-labelled-development',
          'questions':[{'id':'room','text':'What is the room limit?','split':'development','ranges':[[start,start+20]]}]})
        cls.run_path=cls.scratch/'run.json';ev.evaluate(cls.a,cls.q,cls.questions,cls.run_path)

    def out(self,name='out.json'):
        folder=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-',dir=self.scratch))
        return folder/name

    def cli(self,*args,code=None):
        cmd=[sys.executable,'-B','-m','insurance_rag',*map(str,args)]
        if code:cmd=[sys.executable,'-B','-c',code,*map(str,args)]
        return subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=45)

    def embed_args(self,path):
        return ['embed-learning','--source',SOURCE,'--recipe',self.recipe,'--qualification',self.q,'--output',path]

    def test_error_with_closed_stderr_returns_two_without_traceback(self):
        code="""import sys,runpy
sys.stderr.close()
sys.argv=['insurance_rag']+sys.argv[1:]
runpy.run_module('insurance_rag',run_name='__main__')
"""
        proc=self.cli('qualify-learning','--recipe',self.out('missing.json'),'--output',self.out(),code=code)
        self.assertEqual(proc.returncode,2,proc.stdout+proc.stderr)
        self.assertIn('Learning stopped:',proc.stdout)
        self.assertNotIn('Traceback',proc.stderr+proc.stdout)

    def test_parallel_same_destination_has_one_whole_winner(self):
        dest=self.out()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(lambda _:self.cli(*self.embed_args(dest)),range(12)))
        self.assertEqual(sum(p.returncode==0 for p in results),1)
        self.assertEqual(sum(p.returncode==2 for p in results),11)
        for p in results:
            if p.returncode:self.assertIn('new output path',p.stderr)
        artifact,_=le.load_artifact(dest,self.q)
        self.assertEqual(len(artifact['chunks']),9)
        winner=sha(dest)
        self.assertEqual(self.cli(*self.embed_args(dest)).returncode,2)
        self.assertEqual(sha(dest),winner)

    def test_parallel_distinct_destinations_are_deterministic(self):
        paths=[self.out() for _ in range(8)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(lambda path:self.cli(*self.embed_args(path)),paths))
        self.assertTrue(all(p.returncode==0 for p in results),[p.stderr for p in results])
        self.assertEqual(len({sha(p) for p in paths}),1)

    def test_real_partial_disk_limit_write_is_invalid_and_retry_succeeds(self):
        code="""import resource,signal,sys,runpy
resource.setrlimit(resource.RLIMIT_FSIZE,(128,128))
signal.signal(signal.SIGXFSZ,signal.SIG_IGN)
sys.argv=['insurance_rag']+sys.argv[1:]
runpy.run_module('insurance_rag',run_name='__main__')
"""
        path=self.out();proc=self.cli(*self.embed_args(path),code=code)
        self.assertEqual(proc.returncode,2,proc.stderr)
        self.assertIn('Output not published successfully',proc.stderr)
        self.assertNotIn('Traceback',proc.stderr)
        self.assertTrue(path.exists());self.assertLessEqual(path.stat().st_size,128)
        with self.assertRaises(ValueError):le.load_artifact(path,self.q)
        before=sha(path)
        self.assertEqual(self.cli(*self.embed_args(path)).returncode,2)
        self.assertEqual(sha(path),before)
        self.assertEqual(self.cli(*self.embed_args(self.out())).returncode,0)

    def test_existing_symlink_output_never_changes_target(self):
        target=self.out();target.write_text('owner bytes')
        link=self.out();link.symlink_to(target)
        result=self.cli(*self.embed_args(link))
        self.assertEqual(result.returncode,2)
        self.assertEqual(target.read_text(),'owner bytes');self.assertTrue(link.is_symlink())

    def test_malformed_inputs_fail_with_exit_two_and_no_output(self):
        cases=[b'',b'{',b'[]',b'null',b'{"schema":NaN}',b'{"schema":1,"schema":2}',b'\xff']
        for raw in cases:
            path=self.out();path.write_bytes(raw);dest=self.out()
            proc=self.cli('qualify-learning','--recipe',path,'--output',dest)
            self.assertEqual(proc.returncode,2,proc.stderr)
            self.assertNotIn('Traceback',proc.stderr);self.assertFalse(dest.exists())

    def test_bad_output_parent_and_directory_fail_cleanly(self):
        for out in (self.out().parent,self.out()/ 'absent'/'out.json'):
            result=self.cli(*self.embed_args(out))
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertNotIn('Traceback',result.stderr)

    def test_persisted_profile_edit_and_recipe_edit_keep_old_artifact(self):
        folder=self.out().parent;recipe=make_profile(folder/'new')
        q=self.out();a=self.out();le.qualify(recipe,q);le.embed(SOURCE,recipe,q,a)
        profile=recipe.parent/'profile.json';p=le.read_json(profile);p['model_id']='new-profile-id'
        write_json(profile,p);r=le.read_json(recipe);r['profile_sha256']=sha(profile);write_json(recipe,r)
        old,_=le.load_artifact(a,q);self.assertNotEqual(old['recipe']['profile']['model_id'],'new-profile-id')
        with self.assertRaisesRegex(ValueError,'Qualification does not match'):
            le.embed(SOURCE,recipe,q,self.out())

    def test_seeded_metric_oracle_and_failures_keep_denominator(self):
        rng=random.Random(148039)
        for _ in range(3000):
            n=rng.randrange(1,25);ranks=list(range(n));rng.shuffle(ranks)
            gold=set(rng.sample(range(n),rng.randrange(1,n+1)))
            scores=[float(n-i) for i in range(n)]
            actual,valid=ev.result_metrics({'status':'ok','ranking':ranks,'scores':scores},gold,n)
            self.assertTrue(valid)
            expected={f'recall@{k}':sum(x in gold for x in ranks[:k])/len(gold) for k in (1,3,5)}
            expected['mrr@N']=1/(min(ranks.index(x) for x in gold)+1)
            self.assertEqual(actual,expected)
            invalid=copy.deepcopy(ranks);invalid[0]=n
            self.assertFalse(ev.result_metrics({'status':'ok','ranking':invalid,'scores':scores},gold,n)[1])

    def test_tampered_retained_runs_cannot_rewrite_headline_metrics(self):
        for mutate in [lambda r:r['summary']['macro'].update({'mrr@N':.123}),
                       lambda r:r.update(scorer='different'),
                       lambda r:r['results'].append({'id':'unexpected','status':'failed'})]:
            data=le.read_json(self.run_path);mutate(data);path=self.out();le.save_new(path,data)
            with self.assertRaises(ValueError):ev.compare(path,self.run_path,self.out())

    def test_output_from_previous_cli_works_with_mutated_orchestration_identity(self):
        from unittest.mock import patch
        before=sha(self.a)
        with patch('insurance_rag.learning_embeddings.provenance',return_value={'new_cli':True}):
            artifact,_=le.load_artifact(self.a,self.q)
            self.assertEqual(len(artifact['chunks']),9)
        self.assertEqual(sha(self.a),before)

    def test_normalization_only_with_same_recipe_data_is_expected_tie(self):
        a=le.load_recipe(self.recipe);b=copy.deepcopy(a)
        b['processing']['normalization']='l2'
        self.assertTrue(ev.normalization_only(a,b))
        b['processing']['query_prefix']='changed '
        self.assertFalse(ev.normalization_only(a,b))

    def test_unavailable_or_broken_standard_streams_keep_exit_two(self):
        for setup in ('sys.stderr=None', 'sys.stderr=None; sys.stdout=None',
                      'os.close(2)', 'os.close(1); os.close(2)'):
            code='import os,sys,runpy\n'+setup+"\nsys.argv=['insurance_rag']+sys.argv[1:]\nrunpy.run_module('insurance_rag',run_name='__main__')\n"
            result=self.cli('qualify-learning','--recipe',self.out('absent.json'),'--output',self.out(),code=code)
            self.assertEqual(result.returncode,2,result.stdout+result.stderr)
            self.assertNotIn('Traceback',result.stdout+result.stderr)

    def test_same_parameter_requalification_does_not_change_frozen_backend(self):
        from insurance_rag.learning_backends import onnx_token_encoder_1 as backend
        before=sha(backend.__file__)
        q=self.out();le.qualify(self.recipe,q)
        a=self.out();le.embed(SOURCE,self.recipe,q,a)
        retained,_=le.load_artifact(a,q)
        original=le.read_json(self.a)
        self.assertEqual([c['vector'] for c in original['chunks']],
                         [c['vector'] for c in retained['chunks']])
        self.assertEqual(before,sha(backend.__file__))
