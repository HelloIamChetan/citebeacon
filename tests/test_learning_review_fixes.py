"""Regressions for code review I1/I2, after owner-approved D1/D2 contracts."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag import learning_embeddings as le
from insurance_rag import learning_eval as ev
from learning_embedding_fixtures import make_profile,write_json,sha

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'docs/test docs/fictional_health_policy.txt'


class LearningReviewFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent=ROOT/'test-results/learning-embeddings-fixes/2026-11-29'
        cls.scratch=Path(tempfile.mkdtemp(prefix='checks-',dir=parent))
        cls.recipe=make_profile(cls.scratch/'model',dimension=4)
        cls.q=cls.scratch/'v1.q.json';cls.a=cls.scratch/'v1.a.json'
        le.qualify(cls.recipe,cls.q);le.embed(SOURCE,cls.recipe,cls.q,cls.a)
        text=SOURCE.read_bytes().decode();start=text.index('Room charges are covered')
        cls.questions=write_json(cls.scratch/'questions.json',{'schema':'learning-questions-1',
         'source_sha256':le.sha(SOURCE.read_bytes()),'label_status':'author-labelled-development',
         'questions':[{'id':'room','text':'room limit','split':'development','ranges':[[start,start+20]]}]})
        cls.r=cls.scratch/'run.json';ev.evaluate(cls.a,cls.q,cls.questions,cls.r)
        data=le.read_json(cls.recipe);data['backend']='onnx-token-encoder-2'
        cls.v2=write_json(cls.recipe.parent/'recipe.v2.json',data)

    def out(self):
        p=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-',dir=self.scratch))
        return p/'out.json'

    def test_evaluation_stamps_actual_scorer_source(self):
        run=le.read_json(self.r)
        self.assertEqual(run['schema'],'learning-evaluation-2')
        self.assertEqual(run['scorer_source_sha256'],sha(ev.__file__))
        comparison=ev.compare(self.r,self.r,self.out())
        self.assertEqual(comparison['schema'],'learning-comparison-2')
        self.assertEqual(comparison['scorer_source_sha256'],sha(ev.__file__))
        self.assertEqual(comparison['input_scorer_sources'],{'a':sha(ev.__file__),'b':sha(ev.__file__)})

    def test_missing_or_different_scorer_identity_cannot_compare(self):
        for mutate in (lambda r:r.pop('scorer_source_sha256',None),
                       lambda r:r.update(scorer_source_sha256='0'*64)):
            data=le.read_json(self.r);mutate(data)
            path=self.out();le.save_new(path,data);before=sha(path);dest=self.out()
            with self.assertRaisesRegex(ValueError,'scorer'):
                ev.compare(path,self.r,dest)
            self.assertFalse(dest.exists());self.assertEqual(sha(path),before)

    def test_legacy_unhashed_runs_remain_unchanged_and_require_new_evaluation(self):
        data=le.read_json(self.r);data['schema']='learning-evaluation-1';data.pop('scorer_source_sha256',None)
        legacy=self.out();le.save_new(legacy,data);before=sha(legacy);dest=self.out()
        with self.assertRaisesRegex(ValueError,'Legacy evaluation'):
            ev.compare(legacy,legacy,dest)
        self.assertFalse(dest.exists());self.assertEqual(sha(legacy),before)
        self.assertEqual(le.read_json(legacy)['schema'],'learning-evaluation-1')

    def test_loaded_scorer_source_drift_is_refused(self):
        with patch.object(ev,'_source_digest',return_value='0'*64):
            with self.assertRaisesRegex(ValueError,'scorer source changed'):
                ev.scorer_source_sha256()

    def test_v2_probe_is_deterministic_and_excludes_unknown_and_added_tokens(self):
        paths=[self.out(),self.out()]
        for p in paths:
            r=subprocess.run([sys.executable,'-B','-m','insurance_rag','qualify-learning',
                  '--recipe',str(self.v2),'--output',str(p)],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
        a,b=[le.read_json(p) for p in paths]
        self.assertEqual(a['checks']['probe_sha256'],b['checks']['probe_sha256'])
        self.assertEqual(a['checks']['fill_id'],1)  # 0 is model UNK, specials are 2/3/5.
        self.assertEqual(a['checks'],b['checks'])
        model=le.encoder(le.load_recipe(self.v2))
        self.assertNotIn(a['checks']['fill_id'],model.tokenizer.get_added_tokens_decoder())

    def test_v2_full_synthetic_path_and_v1_retention(self):
        from insurance_rag.learning_backends import onnx_token_encoder_1 as v1
        before=sha(v1.__file__)
        q=self.out();a=self.out();run=self.out()
        le.qualify(self.v2,q);le.embed(SOURCE,self.v2,q,a);ev.evaluate(a,q,self.questions,run)
        compared=ev.compare(self.r,run,self.out())
        self.assertEqual(compared['denominator'],1)
        old,_=le.load_artifact(self.a,self.q)
        self.assertEqual(old['recipe']['backend'],'onnx-token-encoder-1')
        self.assertEqual([c['vector'] for c in old['chunks']],
                         [c['vector'] for c in le.read_json(a)['chunks']])
        self.assertEqual(sha(v1.__file__),before)
        prior=json.loads((ROOT/'test-results/learning-embeddings-hardening/2026-11-29/code-review-identity.json').read_text())
        self.assertEqual(before,prior['files_sha256']['insurance_rag/learning_backends/onnx_token_encoder_1.py'])
        self.assertNotIn('fill_id',le.read_json(self.q)['checks'])

    def test_v2_probe_check_tampering_requires_requalification(self):
        q=self.out();le.qualify(self.v2,q)
        for mutate in (lambda d:d['checks'].update(fill_id=True),
                       lambda d:d['checks'].update(fill_id=0),
                       lambda d:d['checks'].update(probe_sha256='0'*64)):
            data=le.read_json(q);mutate(data);path=self.out();le.save_new(path,data)
            with self.assertRaisesRegex(ValueError,'probe|fill'):
                le.qualification(path,le.load_recipe(self.v2))

    def test_v2_no_eligible_probe_token_is_an_explicit_failure(self):
        model=le.encoder(le.load_recipe(self.v2))
        # A fake vocabulary consisting solely of known exclusions tests the branch.
        class OnlySpecials:
            def get_vocab(self):return {'[UNK]':0,'[CLS]':2,'[SEP]':3,'[PAD]':5}
            def get_added_tokens_decoder(self):return {2:None,3:None,5:None}
            def to_str(self):return json.dumps({'model':{'unk_token':'[UNK]'}})
            def token_to_id(self,t):return 0
        from insurance_rag.learning_backends import onnx_token_encoder_2 as v2
        with self.assertRaisesRegex(ValueError,'eligible'):
            v2.probe_fill_id(OnlySpecials(),model.profile['tokens'])
