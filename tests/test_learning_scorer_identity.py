"""Scorer/probe contract checks that need no numerical or tokenizer dependencies."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag import learning_embeddings as le
from insurance_rag import learning_eval as ev
from insurance_rag.learning_backends import onnx_token_encoder_2 as v2

ROOT=Path(__file__).resolve().parents[1]


class ScorerIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent=ROOT/'test-results/learning-embeddings-fixes/2026-11-29'
        parent.mkdir(parents=True,exist_ok=True)
        cls.scratch=Path(tempfile.mkdtemp(prefix='checks-scorer-',dir=parent))

    def out(self):
        return Path(tempfile.mkdtemp(prefix='case-',dir=self.scratch))/'run.json'

    def test_actual_source_and_loaded_drift(self):
        self.assertEqual(ev.scorer_source_sha256(),hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest())
        with patch.object(ev,'_source_digest',return_value='0'*64):
            with self.assertRaisesRegex(ValueError,'scorer source changed'):ev.scorer_source_sha256()

    def test_legacy_missing_and_mismatched_hash_refused_before_artifact_loading(self):
        cases=[({'schema':'learning-evaluation-1'},'Legacy evaluation'),
               ({'schema':'learning-evaluation-2'},'Missing scorer'),
               ({'schema':'learning-evaluation-2','scorer_source_sha256':'0'*64},'scorer source mismatch')]
        for obj,message in cases:
            path=self.out();le.save_new(path,obj);before=path.read_bytes();dest=self.out()
            with patch.object(ev,'load_artifact',side_effect=AssertionError('must refuse before loading models')):
                with self.assertRaisesRegex(ValueError,message):ev.compare(path,path,dest)
            self.assertFalse(dest.exists());self.assertEqual(path.read_bytes(),before)

    def test_comparison_carries_current_and_both_input_identities(self):
        # Numerical/ranking tests are elsewhere; mock only the artifact opener here.
        artifact={'source_sha256':'a'*64,'inventory_sha256':'b'*64,'content_sha256':'c'*64,
                  'decoded_chars':4,'chunks':[{'ordinal':0,'start':0,'end':4}],
                  'context':{'test_execution':'fixture'},'recipe':{}}
        questions={'schema':'learning-questions-1','source_sha256':'a'*64,
                   'label_status':'author-labelled-development','questions':[
                       {'id':'q','text':'fictional query','split':'development','ranges':[[0,4]]}]}
        results=[{'id':'q','status':'ok','ranking':[0],'scores':[1.0]}]
        record={'schema':'learning-evaluation-2','scorer':ev.SCORER,'scorer_source_sha256':ev.scorer_source_sha256(),
                'artifact_path':'fixture-only','qualification_path':'fixture-only','artifact_sha256':'c'*64,
                'inventory_sha256':'b'*64,'questions':questions,'questions_sha256':le.sha(le.canonical(questions)),
                'context':artifact['context'],'recipe':{},'results':results,
                'summary':ev.summarize(questions,artifact['chunks'],results),'provenance':{},'timing':{}}
        a=self.out();b=self.out();le.save_new(a,record);le.save_new(b,record)
        with patch.object(ev,'load_artifact',return_value=(artifact,SimpleNamespace(check_files=lambda:None))):
            out=ev.compare(a,b,self.out())
        expected=hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()
        self.assertEqual(out['schema'],'learning-comparison-2')
        self.assertEqual(out['scorer_source_sha256'],expected)
        self.assertEqual(out['input_scorer_sources'],{'a':expected,'b':expected})


class ProbeSelectionContractTests(unittest.TestCase):
    def test_order_independent_selection_excludes_added_unknown_and_boundary_ids(self):
        tokens={'pad':2,'leading':3,'trailing':4}
        class Vocabulary:
            def __init__(self,items):self.items=items
            def get_vocab(self):return dict(self.items)
            def get_added_tokens_decoder(self):return {1:None,2:None,3:None,4:None}
            def to_str(self):return json.dumps({'model':{'unk_token':'UNK'}})
            def token_to_id(self,token):return 0
        items=[('UNK',0),('ADDED',1),('PAD',2),('BOS',3),('EOS',4),('content',5),('other',8)]
        probes=[]
        for ordering in (items,list(reversed(items)),items[3:]+items[:3]):
            tokenizer=Vocabulary(ordering)
            fill,pair=v2.probe_spec({'tokens':tokens},{'context_limit':8},tokenizer)
            self.assertEqual(fill,5);self.assertEqual(len(pair[0][0]),8)
            probes.append(le.sha(le.canonical(pair)))
        self.assertEqual(len(set(probes)),1)
        with self.assertRaisesRegex(ValueError,'eligible'):
            v2.probe_fill_id(Vocabulary(items[:5]),tokens)
