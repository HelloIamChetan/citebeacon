"""Focused end-to-end synthetic proofs; no real model or external service calls."""
import copy
import hashlib
import json
import os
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


class LearningEmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent=ROOT/'test-results/learning-embeddings-implementation'
        parent.mkdir(parents=True,exist_ok=True)
        cls.scratch=Path(tempfile.mkdtemp(prefix='focused-',dir=parent))
        cls.a=make_profile(cls.scratch/'a')
        cls.b=make_profile(cls.scratch/'b',dimension=7,context=640,mean=True,external=True,
                           segments=False,leading=4,pad=7,output='other_hidden')
        cls.qa=cls.scratch/'qa.json';cls.qb=cls.scratch/'qb.json'
        le.qualify(cls.a,cls.qa);le.qualify(cls.b,cls.qb)
        cls.aa=cls.scratch/'aa.json';cls.bb=cls.scratch/'bb.json'
        le.embed(SOURCE,cls.a,cls.qa,cls.aa);le.embed(SOURCE,cls.b,cls.qb,cls.bb)
        text=SOURCE.read_bytes().decode()
        labels=[]
        for ident,query,quote in [('room','What is the daily room limit?','Room charges are covered up to INR 5,000 per day.'),
                                  ('claims','Can I get cashless treatment?','Cashless treatment is not available under this fictional plan.')]:
            start=text.index(quote);labels.append({'id':ident,'text':query,'split':'development','ranges':[[start,start+len(quote)]]})
        cls.questions=write_json(cls.scratch/'questions.json',{'schema':'learning-questions-1',
             'source_sha256':le.sha(SOURCE.read_bytes()),'label_status':'author-labelled-development','questions':labels})
        cls.ra=cls.scratch/'ra.json';cls.rb=cls.scratch/'rb.json'
        ev.evaluate(cls.aa,cls.qa,cls.questions,cls.ra);ev.evaluate(cls.bb,cls.qb,cls.questions,cls.rb)

    def target(self,name='output.json'):
        d=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-',dir=self.scratch))
        return d/name

    def modified_recipe(self,recipe,mutate):
        data=le.read_json(recipe);mutate(data)
        data['profile']=str(recipe.parent/'profile.json')
        return write_json(self.target('recipe.json'),data)

    def test_two_models_different_dimensions_same_unchanged_backend(self):
        from insurance_rag.learning_backends import onnx_token_encoder_1 as backend
        before=sha(backend.__file__)
        a,ma=le.load_artifact(self.aa,self.qa);b,mb=le.load_artifact(self.bb,self.qb)
        self.assertEqual(a['inventory_sha256'],b['inventory_sha256'])
        self.assertEqual((len(a['chunks']),len(b['chunks'])),(9,9))
        self.assertEqual((len(a['chunks'][0]['vector']),len(b['chunks'][0]['vector'])),(3,7))
        self.assertEqual(''.join(c['text'] for c in a['chunks']),SOURCE.read_bytes().decode())
        self.assertEqual(before,sha(backend.__file__))
        self.assertNotEqual(a['recipe']['profile']['model_id'],b['recipe']['profile']['model_id'])
        self.assertEqual(mb.external_files,['weights.bin'])
        self.assertEqual(a['context']['execution'],b['context']['execution'])

    def test_external_embedded_numerical_equivalence(self):
        import numpy as np
        folder=self.target('model').parent
        a=make_profile(folder/'embedded',dimension=4,mean=True)
        b=make_profile(folder/'external',dimension=4,mean=True,external=True)
        x,_=le.encoder(le.load_recipe(a)).embed(['room claim','policy'])
        y,_=le.encoder(le.load_recipe(b)).embed(['room claim','policy'])
        np.testing.assert_array_equal(x,y)

    def test_end_to_end_ab_and_failed_denominator(self):
        out=ev.compare(self.ra,self.rb,self.target())
        self.assertEqual(out['denominator'],2)
        self.assertEqual(out['timing'],'sequential-not-comparable')
        for scores in out['paired'].values(): self.assertEqual(sum(scores.values()),2)
        self.assertTrue(any(x['field']=='profile.dimension' for x in out['recipe_differences']))

    def test_manual_metric_oracle_missing_duplicate_malformed_results(self):
        chunks=[{'ordinal':i,'start':i*10,'end':(i+1)*10} for i in range(6)]
        qs={'questions':[{'id':'first','ranges':[[10,12],[40,42]]},{'id':'second','ranges':[[0,1]]}],
            'label_status':'author-labelled-development'}
        results=[{'id':'first','status':'ok','ranking':[0,1,2,3,4,5],'scores':[6,5,4,3,2,1]}]
        summary=ev.summarize(qs,chunks,results)
        self.assertEqual(summary['per_query']['first'],{'recall@1':0,'recall@3':.5,'recall@5':1,'mrr@N':.5})
        self.assertEqual(summary['macro']['mrr@N'],.25)
        self.assertEqual(summary['failed_ids'],['second'])
        results.append(copy.deepcopy(results[0]))
        self.assertEqual(ev.summarize(qs,chunks,results)['macro']['mrr@N'],0)
        for wrong in ([0,1,1,3,4,5], [True,1,2,3,4,5], []):
            r={'status':'ok','ranking':wrong,'scores':[6,5,4,3,2,1]}
            self.assertFalse(ev.result_metrics(r,{1},6)[1])
        with self.assertRaises(le.LearningError):ev.summarize(qs,chunks,[{'id':'extra'}])

    def test_query_overflow_scores_zero_and_keeps_question(self):
        qs=le.read_json(self.questions);qs['questions'][0]['text']='room '*600
        path=write_json(self.target('questions.json'),qs)
        result=ev.evaluate(self.aa,self.qa,path,self.target())
        self.assertEqual(result['summary']['denominator'],2)
        self.assertIn('room',result['summary']['failed_ids'])
        self.assertEqual(result['summary']['per_query']['room']['mrr@N'],0)

    def test_schema_duplicate_keys_nonfinite_and_runtime_override_rejected(self):
        for raw in ('{"a":1,"a":2}', '{"x":NaN}'):
            path=self.target('bad.json');path.write_text(raw)
            with self.assertRaises(ValueError):le.read_json(path)
        for fn in [lambda d:d.update(unrecognized=True),lambda d:d['runtime'].update(batch_size=True),
                   lambda d:d['processing'].update(pooling='last_token'),lambda d:d['runtime'].update(provider='CUDA')]:
            path=self.modified_recipe(self.a,fn)
            with self.assertRaises(ValueError):le.load_recipe(path)

    def test_profile_hash_and_qualification_recipe_binding(self):
        recipe=self.modified_recipe(self.a,lambda d:d['processing'].update(query_prefix='claim '))
        with self.assertRaisesRegex(ValueError,'Qualification does not match'):le.embed(SOURCE,recipe,self.qa,self.target())
        recipe=self.modified_recipe(self.a,lambda d:d.update(profile_sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'Profile hash mismatch'):le.load_recipe(recipe)
        q=le.read_json(self.qa);q['checks']['repeat']=False
        dest=self.target();le.save_new(dest,q)
        with self.assertRaisesRegex(ValueError,'did not pass'):le.qualification(dest,le.load_recipe(self.a))

    def test_no_special_postprocessor_and_extra_architecture_rejected(self):
        base=self.target().parent
        for name,kw in [('no_specials',{'no_specials':True}),('decoder',{'extra_input':True})]:
            recipe=make_profile(base/name,**kw)
            with self.assertRaises(ValueError):le.encoder(le.load_recipe(recipe))

    def test_special_id_and_padding_type_policy(self):
        recipe=le.load_recipe(self.a);model=le.encoder(recipe)
        from tokenizers import processors
        model.tokenizer.post_processor=processors.TemplateProcessing(single='$A [SEP]',special_tokens=[('[SEP]',recipe['profile']['tokens']['trailing'])])
        with self.assertRaisesRegex(ValueError,'leading special-token'):model.encode('room')
        model=le.encoder(recipe)
        with self.assertRaisesRegex(ValueError,'PAD occurs'):model.encode('[PAD]')
        ids,types=model.encode('room')
        self.assertEqual(types,[0]*len(ids))

    def test_preflight_no_truncation_and_token_edge_includes_specials(self):
        recipe=le.load_recipe(self.a);recipe['processing']['context_limit']=5
        # Effective config from load_recipe, not mutating a model to avoid its validation.
        path=self.modified_recipe(self.a,lambda d:d['processing'].update(context_limit=5))
        model=le.encoder(le.load_recipe(path))
        self.assertEqual(len(model.encode('room claim policy')[0]),5)
        with patch.object(model,'infer',wraps=model.infer) as infer:
            with self.assertRaises(ValueError):model.embed(['room','room claim policy room'])
            infer.assert_not_called()

    def test_preserve_existing_destination_partial_write_and_retry(self):
        target=self.target();target.write_text('owner data')
        with self.assertRaises(ValueError):le.save_new(target,{'schema':'example'})
        self.assertEqual(target.read_text(),'owner data')
        partial=self.target()
        with patch('insurance_rag.learning_embeddings.os.fsync',side_effect=OSError('disk failure')):
            with self.assertRaises(ValueError):le.save_new(partial,{'schema':'example'})
        self.assertTrue(partial.exists())
        with self.assertRaises(ValueError):le.save_new(partial,{'schema':'example'})
        self.assertEqual(le.save_new(self.target(),{'schema':'example'})['schema'],'example')

    def test_artifact_tamper_and_unapproved_source_refused(self):
        a=le.read_json(self.aa);a['chunks'][0]['vector'][0]=999
        p=self.target();write_json(p,a)
        with self.assertRaisesRegex(ValueError,'content hash mismatch'):le.load_artifact(p,self.qa)
        p=self.target();le.save_new(p,a)
        with self.assertRaises(ValueError):le.load_artifact(p,self.qa)
        p=self.target();p.write_text('unapproved fictional input')
        with self.assertRaises(ValueError):le.embed(p,self.a,self.qa,self.target())

    def test_stored_backend_identity_and_orchestration_drift(self):
        with patch('insurance_rag.learning_embeddings.provenance',return_value={'different_cli':True}):
            le.load_artifact(self.aa,self.qa)
        old=le.backend_identity('onnx-token-encoder-1')
        bad=copy.deepcopy(old);bad['files']['onnx_token_encoder_1.py']='0'*64
        with patch('insurance_rag.learning_embeddings.backend_identity',return_value=bad):
            with self.assertRaisesRegex(ValueError,'Backend execution identity changed'):le.load_artifact(self.aa,self.qa)
        bad=copy.deepcopy(old);bad['runtime']['numpy']='missing-old-runtime'
        with patch('insurance_rag.learning_embeddings.backend_identity',return_value=bad):
            with self.assertRaises(ValueError):le.load_artifact(self.aa,self.qa)

    def test_mutated_model_file_is_not_loaded(self):
        folder=self.target().parent;recipe=make_profile(folder/'mutable')
        model=le.encoder(le.load_recipe(recipe))
        with (recipe.parent/'model.onnx').open('ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'hash/size mismatch'):model.check_files()

    def test_vector_shape_zero_nonfinite_and_normalization(self):
        model=le.encoder(le.load_recipe(self.a))
        for vector in ([[0,0,0]],[[float('nan'),1,2]],[[1,2]],[[1e308,1e308,1e308]],[[1,1,1]],[[True,0,0]],[["1",0,0]]):
            with self.assertRaises(ValueError):model.validate_vectors(vector)

    def test_ab_refuses_changed_labels_and_recomputes_metrics(self):
        run=le.read_json(self.ra);run['summary']['macro']['mrr@N']=.999
        p=self.target();le.save_new(p,run)
        with self.assertRaisesRegex(ValueError,'recomputed'):ev.compare(p,self.rb,self.target())
        data=le.read_json(self.questions);data['questions'][0]['text']='Different wording'
        qp=write_json(self.target(),data);rp=self.target()
        ev.evaluate(self.aa,self.qa,qp,rp)
        with self.assertRaisesRegex(ValueError,'questions_sha256'):ev.compare(self.ra,rp,self.target())

    def test_cli_all_commands_synthetic_and_failure(self):
        d=self.target().parent
        commands=[['qualify-learning','--recipe',str(self.a),'--output',str(d/'q.json')],
                  ['embed-learning','--source',str(SOURCE),'--recipe',str(self.a),'--qualification',str(d/'q.json'),'--output',str(d/'a.json')],
                  ['eval-learning','--embeddings',str(d/'a.json'),'--qualification',str(d/'q.json'),'--questions',str(self.questions),'--output',str(d/'r.json')],
                  ['compare-learning','--a',str(d/'r.json'),'--b',str(self.rb),'--output',str(d/'comparison.json')]]
        for cmd in commands:
            r=subprocess.run([sys.executable,'-B','-m','insurance_rag',*cmd],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
        r=subprocess.run([sys.executable,'-B','-m','insurance_rag',*commands[0]],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertIn('new output path',r.stderr)

    def test_retained_artifact_uses_embedded_profile_after_config_edit(self):
        # A user may edit a model profile for a new run; A retains its original data.
        folder=self.target().parent;recipe=make_profile(folder/'profiles')
        q=self.target();a=self.target()
        le.qualify(recipe,q);le.embed(SOURCE,recipe,q,a)
        p=recipe.parent/'profile.json';data=le.read_json(p)
        data['defaults']['query_prefix']='new experiment '
        write_json(p,data)
        le.load_artifact(a,q)

    def test_runtime_inference_exception_is_a_reason_specific_failure(self):
        model=le.encoder(le.load_recipe(self.a))
        with patch.object(model.session,'run',side_effect=Exception('local execution failure')):
            with self.assertRaisesRegex(ValueError,'inference'):
                model.embed(['room'])

    def test_external_weight_reference_is_checked_before_session(self):
        import onnx
        from insurance_rag.learning_backends.onnx_token_encoder_1 import inspect_graph
        folder=self.target().parent;recipe=make_profile(folder/'weights',external=True)
        profile=le.read_json(recipe.parent/'profile.json');graph=recipe.parent/'model.onnx'
        model=onnx.load(str(graph),load_external_data=False)
        location=next(x for x in model.graph.initializer[0].external_data if x.key=='location')
        original=location.value
        for value in ('../outside.bin','/etc/passwd','weights.bin/../model.onnx','https://example.com/w','not-listed.bin'):
            location.value=value
            with self.assertRaises(ValueError):inspect_graph(model.SerializeToString(),recipe.parent,profile['files'],'model.onnx')
        location.value=original
        for key,value in [('offset','999999'),('length','1'),('offset','-1')]:
            changed=copy.deepcopy(model)
            entry=next((x for x in changed.graph.initializer[0].external_data if x.key==key),None)
            if entry is None:entry=changed.graph.initializer[0].external_data.add();entry.key=key
            entry.value=value
            with self.assertRaises(ValueError):inspect_graph(changed.SerializeToString(),recipe.parent,profile['files'],'model.onnx')

    def test_external_weight_hash_and_symlink_escape(self):
        folder=self.target().parent;recipe=make_profile(folder/'weights',external=True)
        profile=le.load_recipe(recipe)
        weights=recipe.parent/'weights.bin'
        weights.write_bytes(weights.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'hash/size mismatch'):le.encoder(profile)
        # Symlink points outside model directory, while remaining inside repo scratch.
        recipe=make_profile(folder/'links',external=True)
        original=recipe.parent/'weights.bin'
        original.rename(recipe.parent/'original-weights.bin')
        original.symlink_to(folder/'weights/weights.bin')
        with self.assertRaisesRegex(ValueError,'symlink escapes'):le.encoder(le.load_recipe(recipe))

    def test_normalization_only_ab_is_an_expected_tie(self):
        recipe=self.modified_recipe(self.a,lambda d:d['processing'].update(normalization='none'))
        q=self.target();a=self.target();r=self.target()
        le.qualify(recipe,q);le.embed(SOURCE,recipe,q,a);ev.evaluate(a,q,self.questions,r)
        comparison=ev.compare(self.ra,r,self.target())
        self.assertTrue(comparison['normalization_only_expected_tie'])
        self.assertEqual(comparison['delta_b_minus_a'],{m:0 for m in ev.METRICS})

    def test_mean_pooling_ignores_padding_and_matches_token_oracle(self):
        import numpy as np
        model=le.encoder(le.load_recipe(self.b))
        enc=model.encode('room claim')
        # Generator weights are (id * D + column + 1) / 10, no learned behavior.
        d=model.profile['dimension']
        expected=np.mean([(np.arange(d,dtype=np.float32)+i*d+1)/10 for i in enc[0]],axis=0)
        actual,_=model.embed(['room claim','policy room claim hospital'])
        np.testing.assert_allclose(actual[0],expected,atol=1e-5,rtol=1e-5)
        single,_=model.embed(['room claim'])
        np.testing.assert_allclose(single[0],actual[0],atol=1e-5,rtol=1e-5)

    def test_missing_and_nonmatching_qualification_are_refused(self):
        with self.assertRaises((ValueError,OSError)):le.embed(SOURCE,self.a,self.target('missing.json'),self.target())
        with self.assertRaisesRegex(ValueError,'Qualification does not match'):le.load_artifact(self.aa,self.qb)

    def test_partial_json_custom_domain_and_malformed_proto_refused(self):
        from insurance_rag.learning_backends.onnx_token_encoder_1 import inspect_graph
        import onnx
        p=self.target();p.write_text('{"schema":"learning-embeddings-1",')
        with self.assertRaises(ValueError):le.load_artifact(p,self.qa)
        recipe=le.load_recipe(self.a)
        model=onnx.load(str(self.a.parent/'model.onnx'))
        model.graph.node[0].domain='custom.operator'
        with self.assertRaisesRegex(ValueError,'Custom ONNX'):inspect_graph(model.SerializeToString(),self.a.parent,recipe['profile']['files'],'model.onnx')
        for raw in (b'\x00', b'\x3a\xff',b'\x3a\x05abc'):
            with self.assertRaises(ValueError):inspect_graph(raw,self.a.parent,recipe['profile']['files'],'model.onnx')

    def test_chunks_and_help_need_no_model_dependencies(self):
        code='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'numpy','onnxruntime','tokenizers','onnx','pymupdf'}:
   raise ImportError('dependency blocked for isolation test: '+fullname)
sys.meta_path.insert(0,Block())
sys.argv=['insurance_rag']+sys.argv[1:]
runpy.run_module('insurance_rag',run_name='__main__')
'''
        for args in (['chunks','--source',str(SOURCE)],['qualify-learning','--help'],['eval-learning','--help']):
            r=subprocess.run([sys.executable,'-B','-c',code,*args],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
        code='''import sys
from insurance_rag.learning_embeddings import encoder,load_recipe
encoder(load_recipe(sys.argv[1]))
assert 'onnx' not in sys.modules
assert 'insurance_rag.ingest' not in sys.modules
assert 'insurance_rag.safety_gate' not in sys.modules
'''
        r=subprocess.run([sys.executable,'-B','-c',code,str(self.a)],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr)

    def test_learning_modules_stay_out_of_inspection_producer_closure(self):
        import ast
        package=ROOT/'insurance_rag'
        tree=ast.parse((package/'inspection_artifacts.py').read_text())
        roots=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='PRODUCERS' for t in n.targets))
        pending=list(roots);seen=set()
        while pending:
            name=pending.pop()
            if name in seen:continue
            seen.add(name)
            module=ast.parse((package/(name.replace('.','/')+'.py')).read_text())
            pending.extend(n.module for n in ast.walk(module) if isinstance(n,ast.ImportFrom) and n.level==1 and n.module)
        for name in seen:
            self.assertFalse(name.startswith(('learning_embeddings','learning_eval','learning_backends')),name)

    def test_backend_source_drift_after_load_cannot_be_mislabelled(self):
        from insurance_rag.learning_backends import onnx_token_encoder_1 as backend
        with patch.object(backend,'digest',return_value='0'*64):
            with self.assertRaisesRegex(ValueError,'source changed after load'):
                backend.execution_identity()

    def test_content_token_cannot_masquerade_as_cls(self):
        from tokenizers import processors
        model=le.encoder(le.load_recipe(self.a))
        # A literal CLS-like content token is not a post-processor special token.
        model.tokenizer.post_processor=processors.TemplateProcessing(single='$A [SEP]',
                 special_tokens=[('[SEP]',model.profile['tokens']['trailing'])])
        with self.assertRaisesRegex(ValueError,'leading special-token'):
            model.encode('[CLS] room')
