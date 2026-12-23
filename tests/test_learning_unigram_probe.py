"""Regression for focused review F1: Unigram unknown IDs and frozen backends."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from insurance_rag import learning_embeddings as le

ROOT=Path(__file__).resolve().parents[1]
TOKENS={'pad':5,'leading':2,'trailing':3}


def target_backend():
    # Run the same unknown-exclusion assertion against the prior implementation
    # in the red phase; the version-preservation test separately requires v3.
    try:
        return le.backend_module('onnx-token-encoder-3')
    except le.LearningError:
        return le.backend_module('onnx-token-encoder-2')


class UnigramProbeContractTests(unittest.TestCase):
    def test_numeric_unk_id_is_never_the_probe(self):
        class UnigramVocabulary:
            def get_vocab(self):return {'<unk>':0,'a':1,'BOS':2,'EOS':3,'other':4,'PAD':5}
            def get_added_tokens_decoder(self):return {2:None,3:None,5:None}
            def to_str(self):return json.dumps({'model':{'type':'Unigram','unk_id':0}})
            def token_to_id(self,t):return self.get_vocab().get(t)
        backend=target_backend()
        self.assertEqual(backend.probe_fill_id(UnigramVocabulary(),TOKENS),1)

    def test_all_unknown_declarations_excluded_and_invalid_ids_refused(self):
        class Vocabulary:
            metadata={'unk_id':0,'unk_token':'other'}
            def get_vocab(self):return {'<unk>':0,'a':1,'BOS':2,'EOS':3,'other':4,'PAD':5}
            def get_added_tokens_decoder(self):return {2:None,3:None,5:None}
            def to_str(self):return json.dumps({'model':self.metadata})
            def token_to_id(self,t):return self.get_vocab().get(t)
        backend=target_backend();t=Vocabulary()
        self.assertEqual(backend.probe_fill_id(t,TOKENS),1)
        for value in (True,-1,'0',100):
            t.metadata={'unk_id':value}
            with self.assertRaisesRegex(ValueError,'unk_id'):backend.probe_fill_id(t,TOKENS)
        t.metadata={'unk_id':None}
        self.assertEqual(backend.probe_fill_id(t,TOKENS),0)

    def test_v3_exists_and_both_frozen_sources_stay_unchanged(self):
        self.assertEqual(le.backend_module('onnx-token-encoder-3').BACKEND,'onnx-token-encoder-3')
        old=json.loads((ROOT/'test-results/learning-embeddings-fixes/2026-11-29/focused-review-identity.json').read_text())['files_sha256']
        for name in ('onnx_token_encoder_1.py','onnx_token_encoder_2.py'):
            path='insurance_rag/learning_backends/'+name
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),old[path])


class NativeUnigramProbeTests(unittest.TestCase):
    def test_real_unigram_tokenizer_exclusion_without_onnx(self):
        from tokenizers import Tokenizer,models,AddedToken
        tokenizer=Tokenizer(models.Unigram([('<unk>',0.),('a',-1.),('BOS',-2.),('EOS',-2.),('other',-2.),('PAD',-2.)],unk_id=0))
        tokenizer.add_special_tokens([AddedToken(t,special=True) for t in ('BOS','EOS','PAD')])
        self.assertEqual(json.loads(tokenizer.to_str())['model']['unk_id'],0)
        self.assertNotIn(0,tokenizer.get_added_tokens_decoder())
        self.assertEqual(target_backend().probe_fill_id(tokenizer,TOKENS),1)

    def test_native_unigram_full_qualification_binding_and_embedding(self):
        from tokenizers import Tokenizer,models,AddedToken,processors
        from learning_embedding_fixtures import make_profile,write_json,sha
        parent=ROOT/'test-results/learning-unigram-fix/2026-11-29'
        folder=Path(tempfile.mkdtemp(prefix='checks-',dir=parent))
        recipe=make_profile(folder/'model',dimension=3,context=4096)
        tokenizer_path=recipe.parent/'tokenizer.json'
        old=json.loads(tokenizer_path.read_text())
        vocab=sorted(old['model']['vocab'],key=old['model']['vocab'].get)
        tokenizer=Tokenizer(models.Unigram([(word,-float(i)) for i,word in enumerate(vocab)],unk_id=0))
        tokenizer.add_special_tokens([AddedToken(t,special=True) for t in ('[CLS]','[SEP]','[PAD]')])
        tokenizer.post_processor=processors.TemplateProcessing(single='[CLS] $A [SEP]',special_tokens=[('[CLS]',2),('[SEP]',3)])
        tokenizer.save(str(tokenizer_path))
        profile=le.read_json(recipe.parent/'profile.json')
        profile['files']['tokenizer.json']={'sha256':sha(tokenizer_path),'bytes':tokenizer_path.stat().st_size}
        write_json(recipe.parent/'profile.json',profile)
        data=le.read_json(recipe);data['backend']='onnx-token-encoder-3';data['profile_sha256']=sha(recipe.parent/'profile.json')
        write_json(recipe,data)
        q=folder/'qualification.json';a=folder/'embeddings.json'
        record=le.qualify(recipe,q)
        self.assertEqual(record['checks']['fill_id'],1)
        le.embed(ROOT/'docs/test docs/fictional_health_policy.txt',recipe,q,a)
        retained,_=le.load_artifact(a,q)
        self.assertEqual(len(retained['chunks']),9)
        self.assertEqual(len(retained['chunks'][0]['vector']),3)

        from insurance_rag import learning_eval as ev
        run=folder/'evaluation.json';comparison=folder/'comparison.json'
        ev.evaluate(a,q,ROOT/'config/learning-embeddings/questions.development.json',run)
        result=ev.compare(run,run,comparison)
        self.assertEqual(result['denominator'],2)
        self.assertEqual(result['delta_b_minus_a'],{key:0 for key in ev.METRICS})
