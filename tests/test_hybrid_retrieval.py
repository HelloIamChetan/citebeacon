"""Fictional hybrid retrieval with real FTS5 and a disposable DB protocol fixture."""
import io
from argparse import Namespace
from fractions import Fraction
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag import hybrid_retrieval as hybrid
from insurance_rag import learning_embeddings as le, vector_builds, vector_store
from learning_embedding_fixtures import make_profile
from test_vector_database import ProtocolServer, SOURCE, test_runtime


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = le.ROOT / 'outputs/vector-db'
        parent.mkdir(parents=True, exist_ok=True)
        cls.scratch = Path(tempfile.mkdtemp(prefix='hybrid-checks-', dir=parent))
        recipe = make_profile(cls.scratch / 'synthetic', mean=True)
        cls.qualification = cls.scratch / 'qualification.json'
        cls.embeddings = cls.scratch / 'embeddings.json'
        le.qualify(recipe, cls.qualification)
        le.embed(SOURCE, recipe, cls.qualification, cls.embeddings)

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(dir=self.scratch))

    def build(self):
        server = ProtocolServer()
        self.addCleanup(server.close)
        cfg, state, config_path = test_runtime(self.folder / 'runtime', server)
        runtime = patch.object(vector_store, 'native_state', return_value=state)
        runtime.start()
        self.addCleanup(runtime.stop)
        return config_path, vector_builds.import_build(cfg, [self.embeddings], [self.qualification]), server

    def test_complete_candidates_exact_scores_scope_and_provenance(self):
        config, target, _ = self.build()
        result = hybrid.retrieve(config, target, 'Is maternity covered?')
        self.assertEqual(result, hybrid.retrieve(config, target, 'Is maternity covered?'))
        self.assertEqual(result['matched_count'], 9)
        self.assertEqual(result['content_sha256'], le.content_digest(result))
        ranks = [{h['chunk_key']: h['rank'] for h in result['branches'][name]}
                 for name in ('semantic', 'keyword')]
        def order(key):
            a, b = (branch.get(key, 100) for branch in ranks)
            score = sum(Fraction(1, 60 + r) for r in (a, b) if r <= 5)
            return -score, a, b, key
        expected = sorted(ranks[0].keys() | ranks[1].keys(), key=order)[:3]
        self.assertEqual([h['chunk_key'] for h in result['hits']], expected)
        source = SOURCE.read_text()
        for hit in result['hits']:
            self.assertEqual(hit['text'], source[hit['start']:hit['end']])
        scoped = hybrid.retrieve(config, target, 'Is maternity covered?',
                                 sources=[result['hits'][0]['source_sha256']], section='5. EXCLUSIONS')
        self.assertEqual(scoped['matched_count'], 1)
        self.assertEqual(len(scoped['branches']['keyword']), 1)
        self.assertEqual(scoped['hits'][0]['section'], '5. EXCLUSIONS')
        empty = hybrid.retrieve(config, target, 'maternity', section='nonexistent')
        self.assertEqual((empty['matched_count'], empty['hits']), (0, []))
        no_terms = hybrid.retrieve(config, target, 'what is it')
        self.assertEqual(no_terms['branches']['keyword'], [])
        self.assertEqual([x['chunk_key'] for x in no_terms['hits']],
                         [x['chunk_key'] for x in no_terms['branches']['semantic'][:3]])

    def test_ties_prefer_semantic_and_missing_winner_is_reported(self):
        def branch(keys):
            return [{'chunk_key': k, 'rank': i} for i, k in enumerate(keys, 1)]
        passages = {k: {'chunk_key': k} for k in 'abcdefgh'}
        hits, _ = hybrid.fuse(passages, branch('ba'), branch('ab'))
        self.assertEqual([h['chunk_key'] for h in hits], ['b', 'a'])
        hits, displaced = hybrid.fuse(passages, branch('abcde'), branch('fbcde'))
        self.assertEqual([h['chunk_key'] for h in hits], ['b', 'c', 'd'])
        self.assertEqual(displaced, {'semantic': 'a', 'keyword': 'f'})

    def test_scope_local_idf_and_keyword_order(self):
        one = {'chunk_key': 'a', 'section': None, 'text': 'covered'}
        self.assertEqual(hybrid.keyword_rows('covered', [one]), [('a', -1e-6)])
        policies = [one, dict(one, chunk_key='b', text='covered maternity'),
                    dict(one, chunk_key='c', text='covered')]
        self.assertEqual([key for key, _ in hybrid.keyword_rows('maternity covered', policies)],
                         ['b', 'a', 'c'])
        self.assertEqual(hybrid.keyword_rows('maternities', policies), [])

    def test_large_or_ann_target_fails_before_search(self):
        for exact, count in ((True, 101), (False, 9)):
            with self.subTest(exact=exact, count=count), \
                 patch.object(vector_store, 'digest', return_value='hash'), \
                 patch.object(hybrid.vector_search, 'load_target', return_value={'ready': 'p', 'exact': exact}), \
                 patch.object(vector_builds, 'load_build', return_value=({'count': count}, {}, self.folder)), \
                 patch.object(hybrid.vector_search, 'query') as search:
                with self.assertRaisesRegex(hybrid.HybridError, 'exact-mode ready build'):
                    hybrid.retrieve('config', 'target', 'maternity')
                search.assert_not_called()

    def test_both_branch_failures_are_safe_and_leave_no_output(self):
        config, target, server = self.build()
        output = self.folder / 'new.json'
        args = Namespace(config=config, target=target, question='maternity private text',
                         source_sha256=None, section=None, output=output)
        stream, err = io.StringIO(), io.StringIO()
        with patch.object(sys, 'stdout', stream), patch.object(sys, 'stderr', err):
            server.omit_hit = True
            self.assertEqual(hybrid.run(args), 2)
            server.omit_hit = False
            with patch.object(hybrid, 'keyword_rows', side_effect=sqlite3.Error(args.question)):
                self.assertEqual(hybrid.run(args), 2)
            self.assertEqual(stream.getvalue(), '')
            self.assertFalse(output.exists())
            self.assertIn('Semantic search failed', err.getvalue())
            self.assertIn('Keyword search failed', err.getvalue())
            self.assertNotIn(args.question, err.getvalue())
            self.assertEqual(hybrid.run(args), 0)
            original = output.read_bytes()
            self.assertEqual(hybrid.run(args), 2)
            self.assertEqual(output.read_bytes(), original)
        self.assertEqual(set(self.folder.glob('*.json')), {output})
