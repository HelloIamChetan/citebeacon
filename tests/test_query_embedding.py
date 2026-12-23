"""Focused offline query-encoding contracts; only synthetic models and text."""
import argparse
import copy
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

import numpy as np

from insurance_rag import learning_embeddings as le
from insurance_rag import query_embedding as qe
from insurance_rag import vector_builds as vb
from insurance_rag import vector_store as store
from learning_embedding_fixtures import make_profile


class QueryEmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = le.ROOT / 'outputs/vector-db/query-embedding-checks'
        parent.mkdir(parents=True, exist_ok=True)
        cls.scratch = Path(tempfile.mkdtemp(prefix='checks-', dir=parent))
        cls.recipe_path = make_profile(cls.scratch / 'model', dimension=3, context=16, mean=True)
        cls.qualification = cls.scratch / 'qualification.json'
        le.qualify(cls.recipe_path, cls.qualification)
        cls.recipe = le.load_recipe(cls.recipe_path)

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix=self._testMethodName + '-', dir=self.scratch))
        spool, index = self.folder / 'records.jsonl', self.folder / 'index.sqlite'
        # Offline metadata fixture, not a published real DB or a server audit.
        spool.write_bytes(b'not read by embed-query')
        index.write_bytes(b'not opened by embed-query')
        bid = str(uuid.uuid4())
        self.prep = dict.fromkeys(vb.PREP)
        self.prep.update(schema='vector-build-1', state='prepared', build_uuid=bid,
                         collection='ir_db1_' + uuid.UUID(bid).hex, purpose=vb.PURPOSE,
                         recipe=copy.deepcopy(self.recipe), context=le.context(self.recipe),
                         dimension=3, count=1, corpus_sha256='a'*64,
                         sources=[], producers={}, runtime_lock_sha256='b'*64, lineage=None,
                         inputs=[{'artifact': str(self.folder / 'absent-embeddings.json'),
                                  'artifact_sha256': 'c'*64,
                                  'qualification': str(self.qualification),
                                  'qualification_sha256': store.digest(self.qualification)}])
        for k, p in (('spool', spool), ('index', index)):
            self.prep[k] = {'path': str(p), 'sha256': store.digest(p), 'bytes': p.stat().st_size}
        self.prep['space_sha256'] = le.sha(le.canonical({
            'schema': 'vector-space-1', 'recipe': self.prep['recipe'],
            'context': self.prep['context'], 'dimension': 3, 'metric': 'Cosine',
            'db_vector_transform': 'cosine-unit-f32-1'}))
        self.build = self.write_build(self.prep)
        # Any attempt to inspect a live server or open the corpus/spool fails.
        for target in ('socket.socket.connect', 'insurance_rag.vector_store.runtime',
                       'insurance_rag.vector_store.Store.request',
                       'insurance_rag.vector_builds.connect'):
            mock = patch(target, side_effect=AssertionError('Offline boundary violated'))
            mock.start()
            self.addCleanup(mock.stop)

    def write_build(self, prepared):
        folder = Path(tempfile.mkdtemp(prefix='build-', dir=self.folder))
        # load_build binds spool/index parent to the prepared file's parent.
        for key in ('spool', 'index'):
            p = folder / Path(prepared[key]['path']).name
            p.write_bytes(b'offline fixture only')
            prepared[key] = {'path': str(p), 'sha256': store.digest(p), 'bytes': p.stat().st_size}
        prep_path = folder / 'prepared.json'
        saved = le.save_new(prep_path, prepared)
        ready = {'schema': 'vector-build-1', 'state': 'ready',
                 'prepared_path': str(prep_path), 'prepared_sha256': store.digest(prep_path),
                 'prepared_content_sha256': saved['content_sha256'],
                 'collection_settings_sha256': 'd'*64, 'count': prepared['count'], 'completed_ns': 1}
        build = folder / 'ready.json'
        le.save_new(build, ready)
        return build

    def embed(self, question='claim', build=None):
        selected = build or self.build
        return qe.embed_query(selected, store.digest(selected), question)

    def args(self, output=None):
        return argparse.Namespace(build=self.build, build_sha256=store.digest(self.build),
                                  question='claim', output=output)

    def cli(self, *extra):
        return [sys.executable, '-B', '-m', 'insurance_rag', 'embed-query',
                '--build', str(self.build), '--build-sha256', store.digest(self.build),
                '--question', 'claim', *extra]

    def test_offline_vector_has_independent_mean_pooling_oracle_and_bound_hashes(self):
        result = self.embed()
        # Fixture table is (id*3 + column + 1)/10. Query IDs: CLS=2,
        # prefix room=1, claim=4, SEP=3. Mean is [.85,.95,1.05].
        expected = [.85, .95, 1.05]
        norm = math.sqrt(sum(x*x for x in expected))
        np.testing.assert_allclose(result['vector'], [x/norm for x in expected], atol=1e-7)
        self.assertEqual(result['query_model_tokens'], 4)
        self.assertEqual(result['content_sha256'], le.content_digest(result))
        self.assertEqual(result['qualification_sha256'], store.digest(self.qualification))
        self.assertNotEqual(result['qualification_sha256'], le.read_json(self.qualification)['content_sha256'])
        self.assertEqual(result['recipe_sha256'], self.prep['context']['recipe_sha256'])
        self.assertEqual(result['space_sha256'], self.prep['space_sha256'])
        self.assertEqual(result['producer']['execution'], self.prep['context']['execution'])
        self.assertEqual(set(result['producer']), {'python', 'execution', 'files'})
        self.assertEqual(set(result), {'schema', 'status', 'purpose', 'build_uuid', 'ready_sha256',
            'prepared_sha256', 'space_sha256', 'recipe_sha256', 'qualification_sha256',
            'model_id', 'model_revision', 'backend', 'dimension', 'query_model_tokens',
            'vector', 'vector_transform', 'producer', 'timing', 'content_sha256'})

    def test_original_question_is_preserved_and_query_mode_selected(self):
        question = '  CLAIM Room\n'
        model = le.encoder(self.recipe)
        original = model.embed
        seen = []
        def observe(texts, kind):
            seen.append((texts, kind))
            return original(texts, kind=kind)
        with patch.object(le, 'encoder', return_value=model), patch.object(model, 'embed', side_effect=observe):
            self.embed(question)
        self.assertEqual(seen, [([question], 'query')])

    def test_empty_and_invalid_unicode_rejected_before_loading(self):
        for text in ('', ' \t\n', None, '\ud800'):
            with self.subTest(text=repr(text)), patch.object(vb, 'load_build') as load:
                with self.assertRaises(qe.QueryEmbeddingError): self.embed(text)
                load.assert_not_called()

    def test_context_boundary_includes_prefix_and_special_tokens(self):
        self.assertEqual(self.embed('claim '*13)['query_model_tokens'], 16)
        with self.assertRaisesRegex(qe.QueryEmbeddingError, '17 model tokens; limit is 16'):
            self.embed('claim '*14)

    def test_ready_hash_and_prepared_only_are_rejected(self):
        with self.assertRaisesRegex(qe.QueryEmbeddingError, 'build'):
            qe.embed_query(self.build, '0'*64, 'claim')
        prepared = Path(le.read_json(self.build)['prepared_path'])
        with self.assertRaisesRegex(qe.QueryEmbeddingError, 'build'):
            self.embed(build=prepared)

    def test_inconsistent_space_dimension_context_recipe_or_qualification_rejected(self):
        mutations = [lambda p: p.update(space_sha256='0'*64),
                     lambda p: p.update(dimension=4),
                     lambda p: p['context'].update(recipe_sha256='0'*64),
                     lambda p: p['recipe']['processing'].update(query_prefix='changed '),
                     lambda p: p['inputs'][0].update(qualification_sha256='0'*64),
                     lambda p: p.update(inputs=[])]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                prep = copy.deepcopy(self.prep)
                mutate(prep)
                build = self.write_build(prep)
                with self.assertRaises(qe.QueryEmbeddingError): self.embed(build=build)

    def test_no_tokens_and_general_encoder_errors_have_safe_actionable_messages(self):
        model = le.encoder(self.recipe)
        context_error = le.backend_module(self.recipe['backend']).ContextError
        for error, expected in ((context_error(0, 16), 'no model tokens'),
                                (ValueError('SECRET question fragment'), 'control tokens')):
            with self.subTest(error=type(error)), patch.object(le, 'encoder', return_value=model), \
                 patch.object(model, 'embed', side_effect=error):
                with self.assertRaisesRegex(qe.QueryEmbeddingError, expected) as got:
                    self.embed('SECRET question fragment')
                self.assertNotIn('SECRET', str(got.exception))
        with self.assertRaisesRegex(qe.QueryEmbeddingError, 'control tokens'):
            self.embed('[PAD]')

    def test_invalid_vector_or_count_output_rejected(self):
        model = le.encoder(self.recipe)
        for vectors, counts in ((np.array([[0., 0., 0.]]), [4]),
                                (np.array([[float('nan'), 1., 2.]]), [4]),
                                (np.array([[1., 2.]]), [4]),
                                (np.array([[True, False, True]]), [4]),
                                (np.array([[1., 2., 3.]]), [True]),
                                (np.array([[1., 2., 3.]]), [17])):
            with self.subTest(vectors=vectors, counts=counts), patch.object(le, 'encoder', return_value=model), \
                 patch.object(model, 'embed', return_value=(vectors, counts)):
                with self.assertRaisesRegex(qe.QueryEmbeddingError, 'Invalid encoder'):
                    self.embed()

    def test_dependency_drift_during_encoding_fails_without_output(self):
        model = le.encoder(self.recipe)
        original = model.embed
        def change(texts, kind):
            result = original(texts, kind)
            with self.build.open('ab') as stream: stream.write(b' ')
            return result
        with patch.object(le, 'encoder', return_value=model), patch.object(model, 'embed', side_effect=change):
            with self.assertRaisesRegex(qe.QueryEmbeddingError, 'dependencies changed'):
                self.embed()

    def test_stdout_is_one_sealed_ascii_line_without_question_or_tokens(self):
        stdout = io.StringIO()
        with patch.object(sys, 'stdout', stdout):
            self.assertEqual(qe.run(self.args()), 0)
        raw = stdout.getvalue()
        self.assertTrue(raw.isascii())
        self.assertEqual(len(raw.splitlines()), 1)
        result = json.loads(raw)
        self.assertEqual(result['content_sha256'], le.content_digest(result))
        self.assertNotIn('question', result)
        self.assertNotIn('token_ids', result)

    def test_file_output_is_one_name_and_refuses_existing_and_dangling_symlink(self):
        output = self.folder / 'query.json'
        before = set(self.folder.iterdir())
        with patch.object(sys, 'stdout', io.StringIO()):
            self.assertEqual(qe.run(self.args(output)), 0)
        self.assertEqual(set(self.folder.iterdir()) - before, {output})
        original = output.read_bytes()
        for destination in (output, self.folder / 'dangling.json'):
            if destination != output: destination.symlink_to(self.folder / 'absent.json')
            with patch.object(sys, 'stdout', io.StringIO()), patch.object(sys, 'stderr', io.StringIO()):
                self.assertEqual(qe.run(self.args(destination)), 2)
        self.assertEqual(output.read_bytes(), original)
        self.assertFalse((self.folder / 'absent.json').exists())

    def test_failure_leaves_no_success_file_or_question_in_stderr(self):
        args = self.args(self.folder / 'failed.json')
        args.question = '[PAD] secret-fragment'
        err = io.StringIO()
        with patch.object(sys, 'stderr', err), patch.object(sys, 'stdout', io.StringIO()):
            self.assertEqual(qe.run(args), 2)
        self.assertFalse(args.output.exists())
        self.assertNotIn('secret-fragment', err.getvalue())
        self.assertNotIn('[PAD]', err.getvalue())

    def test_cli_closed_pipe_and_failed_file_flush_exit_two(self):
        with subprocess.Popen(self.cli(), cwd=le.ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            proc.stdout.close()
            err = proc.stderr.read().decode()
            self.assertEqual(proc.wait(), 2, err)
        self.assertIn('Stdout failed', err)
        self.assertNotIn('Exception ignored', err)
        code = ('import resource,runpy,signal,sys; '
                'resource.setrlimit(resource.RLIMIT_FSIZE,(0,0)); '
                'signal.signal(signal.SIGXFSZ,signal.SIG_IGN); '
                "sys.argv=['insurance_rag']+sys.argv[1:]; "
                "runpy.run_module('insurance_rag',run_name='__main__')")
        with (self.folder / 'limited.json').open('wb') as sink:
            proc = subprocess.run([sys.executable, '-B', '-c', code, *self.cli()[4:]],
                                  cwd=le.ROOT, stdout=sink, stderr=subprocess.PIPE)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn(b'Stdout failed', proc.stderr)
        self.assertNotIn(b'Exception ignored', proc.stderr)

    def test_help_and_chunks_do_not_import_query_embedding(self):
        code = ("import runpy,sys; sys.argv=['insurance_rag','--help']; "
                "\ntry: runpy.run_module('insurance_rag',run_name='__main__')"
                "\nexcept SystemExit as e: assert e.code==0"
                "\nassert 'insurance_rag.query_embedding' not in sys.modules")
        proc = subprocess.run([sys.executable, '-B', '-c', code], cwd=le.ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == '__main__':
    unittest.main()
