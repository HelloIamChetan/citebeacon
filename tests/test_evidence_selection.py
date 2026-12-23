"""Evidence selection with sealed controlled hybrid results and real target files."""

from copy import deepcopy
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag import evidence_selection as es, learning_embeddings as le
from insurance_rag import vector_builds as vb, vector_store as vs


class EvidenceSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = le.ROOT / 'outputs/vector-db'
        parent.mkdir(parents=True, exist_ok=True)
        cls.scratch = Path(tempfile.mkdtemp(prefix='evidence-selection-checks-', dir=parent))
        cls.reviewed = le.read_json(es._CATALOGUE)
        cls.source = cls.reviewed['source']
        cls.text = le.file_path(cls.source['path']).read_bytes().decode('utf-8')
        cls.questions = {case['id']: case['question'] for case in cls.reviewed['cases']}

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(dir=self.scratch))
        ready, audit = self.folder / 'ready.json', self.folder / 'audit.json'
        ready.write_bytes(b'fictional controlled ready binding')
        audit.write_bytes(b'fictional controlled audit binding')
        self.ready_hash, self.audit_hash = vs.digest(ready), vs.digest(audit)
        self.target = self.folder / 'target.json'
        self.target_data = {
            'schema': 'vector-target-1', 'ready': str(ready), 'ready_sha256': self.ready_hash,
            'audit': str(audit), 'audit_sha256': self.audit_hash, 'top_k': 3,
            'exact': True, 'hnsw_ef': 128, 'recovery': None,
        }
        self.write_target()
        self.catalogue_file = self.folder / 'cases.json'
        self.catalogue = deepcopy(self.reviewed)
        self.catalogue['expected_build']['ready_sha256'] = self.ready_hash
        self.write_catalogue()
        patcher = patch.object(es, '_CATALOGUE', self.catalogue_file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_target(self):
        self.target.write_bytes(le.canonical(le.seal(self.target_data)))

    def write_catalogue(self):
        self.catalogue_file.write_bytes(le.canonical(self.catalogue))

    def hit(self, start, end, section, *, key='a'):
        return {
            'chunk_key': le.sha(key.encode()), 'source_sha256': self.source['sha256'],
            'inventory_sha256': '2' * 64, 'section': section, 'ordinal': 1,
            'start': start, 'end': end, 'text': self.text[start:end],
            'semantic_rank': 1, 'keyword_rank': 1, 'fused_score': 2 / 61,
        }

    def result(self, *hits, section=None):
        return le.seal({
            'schema': 'hybrid-query-1', 'status': 'ok', 'purpose': vb.PURPOSE,
            'build_uuid': self.catalogue['expected_build']['uuid'], 'ready_sha256': self.ready_hash,
            'corpus_sha256': '3' * 64, 'space_sha256': '4' * 64,
            'audit_sha256': self.audit_hash, 'audit_path': self.target_data['audit'],
            'filters': {'sources': [self.source['sha256']], 'section': section},
            'settings': {'semantic': {'exact': True}}, 'matched_count': len(hits),
            'server_matched_count': len(hits), 'hits': list(hits),
        })

    def select(self, case, result, section=None):
        with patch.object(es.hybrid_retrieval, 'retrieve', return_value=result) as retrieve:
            outcome = es.select_evidence('config', self.target, ' ' + self.questions[case] + '\n',
                                         section=section)
        retrieve.assert_called_once_with('config', self.target, self.questions[case],
                                         sources=[self.source['sha256']], section=section)
        return outcome

    def test_verified_question_strings_and_ranges(self):
        self.assertEqual([(c['question'], [p['ranges'] for p in c['parts']])
                          for c in self.reviewed['cases']], [
            ('What is the daily room-charge limit?', [[[1024, 1073]]]),
            ('Is treatment related to a pre-existing condition excluded, and is cashless treatment available?',
             [[[1839, 2148]], [[2982, 3044]]]),
            ('Is maternity covered?', [[[2164, 2380]]]),
            ('What is the exact premium?', [[[3074, 3230]]]),
        ])

    def test_fictional_catalogue_bytes(self):
        self.assertEqual(vs.digest('config/learning-embeddings/evidence-cases.fictional.json'),
                         '97069883e93a4e0a5357b385868c399eee55e3c7f55df04e2d70e9da5a427fc3')

    def test_room_limit_preserves_only_complete_quote_even_at_second_rank(self):
        irrelevant = self.hit(2382, 2591, '6. COST SHARING', key='cost')
        room = self.hit(701, 1338, '2. HOSPITAL COVERAGE')
        result = self.result(irrelevant, room)
        packet = self.select('room-limit', result)
        self.assertEqual(packet['schema'], 'evidence-packet-1')
        self.assertIs(packet['generation_allowed'], True)
        self.assertEqual(packet['status'], 'sufficient')
        self.assertEqual(packet['content_sha256'], le.content_digest(packet))
        self.assertEqual(packet['hybrid_content_sha256'], result['content_sha256'])
        self.assertEqual(packet['catalogue_sha256'], vs.digest(self.catalogue_file))
        (citation,) = packet['citations']
        self.assertEqual(citation['quote'], 'Room charges are covered up to INR 5,000 per day.')
        self.assertEqual(citation['chunk_key'], room['chunk_key'])
        self.assertEqual((citation['start'], citation['end']), (1024, 1073))
        self.assertEqual(packet['parts'][0]['citation_ids'], [citation['id']])
        self.assertNotIn(irrelevant['text'], str(packet))

    def test_two_parts_are_atomic_and_citations_follow_source_order(self):
        waiting = self.hit(1693, 2150, '4. WAITING PERIODS', key='waiting')
        claims = self.hit(2591, 3046, '7. CLAIMS', key='claims')
        packet = self.select('preexisting-cashless', self.result(claims, waiting))
        self.assertEqual([c['quote'] for c in packet['citations']],
                         [self.text[1839:2148], self.text[2982:3044]])
        self.assertEqual([p['citation_ids'] for p in packet['parts']], [['c1'], ['c2']])
        section = '7. CLAIMS'
        result = self.result(claims, section=section)
        gap = self.select('preexisting-cashless', result, section=section)
        self.assertEqual(gap['status'], 'evidence_gap')
        self.assertIs(gap['generation_allowed'], False)
        self.assertEqual(gap['gaps'], [{'part_id': 'preexisting', 'reason': 'required_span_missing',
                                       'expected_ranges': [[1839, 2148]]}])
        self.assertEqual(gap['filters'], result['filters'])
        self.assertNotIn('citations', gap)
        self.assertNotIn('disclosure_citations', gap)

    def test_complete_maternity_quote_and_no_join_across_partial_hits(self):
        whole = self.hit(2150, 2382, '5. EXCLUSIONS')
        packet = self.select('maternity', self.result(whole))
        self.assertEqual(packet['citations'][0]['quote'], self.text[2164:2380])
        first = self.hit(2150, 2280, '5. EXCLUSIONS', key='first')
        second = self.hit(2250, 2382, '5. EXCLUSIONS', key='second')
        gap = self.select('maternity', self.result(first, second))
        self.assertEqual(gap['gaps'][0]['reason'], 'required_span_missing')
        self.assertNotIn('citations', gap)

    def test_premium_disclosure_is_cited_but_a_miss_does_not_assert_omission(self):
        disclosure = self.hit(3046, len(self.text), '8. INFORMATION NOT PROVIDED')
        gap = self.select('premium', self.result(disclosure))
        self.assertIs(gap['generation_allowed'], False)
        self.assertEqual(gap['gaps'][0]['reason'], 'source_does_not_specify')
        self.assertEqual(gap['disclosure_citations'][0]['quote'], self.text[3074:3230])
        self.assertNotIn('citations', gap)
        miss = self.select('premium', self.result())
        self.assertEqual(miss['gaps'][0]['reason'], 'required_span_missing')
        self.assertNotIn('disclosure_citations', miss)

    def test_new_catalogue_case_uses_same_rules_and_deduplicates_ranges(self):
        case = deepcopy(self.catalogue['cases'][0])
        case['id'] = 'controlled-extra'
        case['question'] = 'Identify the room-charge amount and its unit.'
        case['parts'].append(dict(case['parts'][0], id='unit', description='Time unit'))
        case['verification']['scope'] = case['id']
        self.catalogue['cases'].append(case)
        self.write_catalogue()
        self.questions = dict(self.questions, **{case['id']: case['question']})
        a = self.hit(701, 1338, '2. HOSPITAL COVERAGE', key='first')
        b = self.hit(1024, 1100, '2. HOSPITAL COVERAGE', key='second')
        packet = self.select(case['id'], self.result(a, b))
        self.assertEqual([p['citation_ids'] for p in packet['parts']], [['c1'], ['c1']])
        (citation,) = packet['citations']
        self.assertEqual(citation['chunk_key'], a['chunk_key'])

    def test_unsupported_and_reviewed_block_stop_before_opening_target(self):
        case = self.catalogue['cases'][0]
        case['block'] = {'code': 'ambiguous_or_conflicting', 'explanation': 'Controlled ambiguity'}
        case['verification']['outcome'] = 'blocked'
        self.write_catalogue()
        signature = inspect.signature(es.select_evidence)
        self.assertEqual(list(signature.parameters), ['config_path', 'target_path', 'question', 'section'])
        with patch.object(es.hybrid_retrieval, 'retrieve') as retrieve:
            unknown = es.select_evidence('missing', 'missing', case['question'].lower())
            blocked = es.select_evidence('missing', 'missing', case['question'])
        self.assertEqual(unknown, {'status': 'unsupported_question', 'generation_allowed': False})
        self.assertEqual(blocked['reason'], 'ambiguous_or_conflicting')
        self.assertIs(blocked['generation_allowed'], False)
        retrieve.assert_not_called()

    def test_invalid_catalogue_or_source_stops_even_before_unknown_question(self):
        good = deepcopy(self.catalogue)
        def empty_ranges(d):
            d['cases'][0]['parts'][0]['ranges'] = []
        def empty_parts(d):
            d['cases'][0]['parts'] = []
        def missing_verification(d):
            d['cases'][0].pop('verification')
        def duplicate_question(d):
            d['cases'][1]['question'] = d['cases'][0]['question']
        def quote_field(d):
            d['cases'][0]['parts'][0]['quote'] = 'untrusted answer'
        def stale_source(d):
            d['source']['sha256'] = '1' * 64
        for change in (empty_ranges, empty_parts, missing_verification, duplicate_question,
                       quote_field, stale_source):
            with self.subTest(change=change.__name__):
                self.catalogue = deepcopy(good)
                change(self.catalogue)
                self.write_catalogue()
                with self.assertRaisesRegex(es.EvidenceSelectionError, 'Invalid evidence catalogue or source'):
                    es.select_evidence(None, None, 'unknown question')

    def test_invalid_scope_and_retrieval_failure_raise_without_payload(self):
        question = self.questions['room-limit']
        for change in ({'ready_sha256': '0' * 64}, {'exact': False}):
            original = self.target_data.copy()
            self.target_data.update(change)
            self.write_target()
            with patch.object(es.hybrid_retrieval, 'retrieve') as retrieve:
                with self.assertRaisesRegex(es.EvidenceSelectionError, 'scope or target'):
                    es.select_evidence('config', self.target, question)
                retrieve.assert_not_called()
            self.target_data = original
        self.write_target()
        with patch.object(es.hybrid_retrieval, 'retrieve', side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(es.EvidenceSelectionError, 'Hybrid retrieval failed'):
                es.select_evidence('config', self.target, question)

    def test_bad_seal_wrong_bindings_duplicate_and_tampered_hits_are_errors(self):
        hit = self.hit(701, 1338, '2. HOSPITAL COVERAGE')
        other_source = dict(hit, source_sha256='7' * 64)
        wrong_section = self.result(hit, section='5. EXCLUSIONS')
        tampered = dict(hit, text='altered')
        good = self.result(hit)
        bad_results = [
            (dict(good, content_sha256='0' * 64), None),
            (le.seal(dict(good, build_uuid='wrong')), None),
            (le.seal(dict(good, audit_sha256='0' * 64)), None),
            (self.result(other_source), None),
            (wrong_section, '5. EXCLUSIONS'),
            (self.result(tampered), None),
            (self.result(hit, hit), None),
            (le.seal(dict(good, hits=[])), None),
        ]
        for result, section in bad_results:
            with patch.object(es.hybrid_retrieval, 'retrieve', return_value=result):
                with self.assertRaisesRegex(es.EvidenceSelectionError, 'Could not verify retrieved evidence'):
                    es.select_evidence('config', self.target, self.questions['room-limit'], section=section)

    def test_retrieval_reports_only_the_hybrid_layers_safe_diagnostic(self):
        message = 'The question exceeds the selected encoder context. Shorten it and retry.'
        failures = ((es.hybrid_retrieval.HybridError(message), True),
                    (RuntimeError('internal diagnostic'), False))
        for failure, user_safe in failures:
            with self.subTest(failure=type(failure).__name__):
                with patch.object(es.hybrid_retrieval, 'retrieve', side_effect=failure):
                    with self.assertRaises(es.EvidenceSelectionError) as caught:
                        es.select_evidence('config', self.target, self.questions['room-limit'])
                self.assertIn('Hybrid retrieval failed', str(caught.exception))
                if user_safe:
                    self.assertIn(message, str(caught.exception))
                else:
                    self.assertNotIn(str(failure), str(caught.exception))
