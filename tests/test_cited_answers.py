"""Cited answer behavior with controlled, same-call selector outcomes."""

from inspect import signature
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from insurance_rag import cited_answers as answers, evidence_selection as es, learning_embeddings as le
from insurance_rag import vector_builds, vector_store


QUESTION = 'What is the daily room-charge limit?'
QUOTE = 'Room charges are covered up to INR 5,000 per day.'
SOURCE = '1' * 64
LABEL = 'Meadow Health Basic — DEMO-HEALTH-001 (fictional)'
SECTION = '2. HOSPITAL COVERAGE'


def citation(identifier, quote, start, section=SECTION):
    return dict(id=identifier, source_label=LABEL, source_sha256=SOURCE,
                inventory_sha256='2' * 64, chunk_key='3' * 64, section=section,
                start=start, end=start + len(quote), quote=quote)


def context(question=QUESTION, section=None):
    return dict(case_id='room-limit', question=question,
                build_uuid='00000000-0000-4000-8000-000000000001',
                filters={'sources': [SOURCE], 'section': section},
                **{k: '4' * 64 for k in ('catalogue_sha256', 'hybrid_content_sha256',
                                         'ready_sha256', 'corpus_sha256', 'space_sha256', 'audit_sha256')})


def packet(*citations, parts=None, question=QUESTION, section=None):
    return le.seal(dict(context(question, section), schema='evidence-packet-1',
                        status='sufficient', generation_allowed=True,
                        parts=parts or [{'id': 'limit', 'description': 'Daily room-charge limit',
                                         'citation_ids': ['c1']}], citations=list(citations)))


def gap(*reasons, disclose=(), question=QUESTION, section=None):
    result = dict(context(question, section), status='evidence_gap',
                  generation_allowed=False, gaps=list(reasons))
    if disclose:
        result['disclosure_citations'] = list(disclose)
    return result


def reason(part_id, code, start, end):
    return dict(part_id=part_id, reason=code, expected_ranges=[[start, end]])


class CitedAnswerTests(TestCase):
    def test_real_selector_contract_for_room_limit_and_filtered_gap(self):
        parent = le.ROOT / 'outputs/vector-db'
        parent.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='cited-answers-contract-', dir=parent))
        ready, audit, target = (folder / name for name in ('ready.json', 'audit.json', 'target.json'))
        ready.write_bytes(b'controlled ready identity')
        audit.write_bytes(b'controlled audit identity')
        ready_hash, audit_hash = vector_store.digest(ready), vector_store.digest(audit)
        le.save_new(target, dict(schema='vector-target-1', ready=str(ready),
                                ready_sha256=ready_hash, audit=str(audit), audit_sha256=audit_hash,
                                top_k=3, exact=True, hnsw_ef=128, recovery=None))
        data = le.read_json(es._CATALOGUE)
        data['expected_build']['ready_sha256'] = ready_hash
        catalogue = folder / 'catalogue.json'
        catalogue.write_bytes(le.canonical(data))
        source = le.file_path(data['source']['path']).read_bytes().decode('utf-8')
        source_sha = data['source']['sha256']
        for section, ordinal, start, end, expected in (
            (SECTION, 2, 701, 1338, 'answered'),
            ('6. COST SHARING', 6, 2382, 2591, 'evidence_gap'),
        ):
            with self.subTest(section=section):
                hit = dict(chunk_key='3' * 64, source_sha256=source_sha, inventory_sha256='2' * 64,
                           section=section, ordinal=ordinal, start=start, end=end,
                           text=source[start:end], semantic_rank=1, keyword_rank=1, fused_score=2 / 61)
                hybrid = le.seal(dict(
                    schema='hybrid-query-1', status='ok', purpose=vector_builds.PURPOSE,
                    build_uuid=data['expected_build']['uuid'], ready_sha256=ready_hash,
                    corpus_sha256='4'*64, space_sha256='5'*64, audit_sha256=audit_hash,
                    audit_path=str(audit), filters={'sources': [source_sha], 'section': section},
                    settings={'semantic': {'exact': True}}, matched_count=1, server_matched_count=1,
                    hits=[hit],
                ))
                with patch.object(es, '_CATALOGUE', catalogue), \
                     patch.object(es.hybrid_retrieval, 'retrieve', return_value=hybrid) as retrieve:
                    record, text = answers.answer_question('config', target, QUESTION, section=section)
                retrieve.assert_called_once_with('config', target, QUESTION, sources=[source_sha],
                                                 section=section)
                self.assertEqual(record['status'], expected)
                self.assertEqual(record['content_sha256'], le.content_digest(record))
                if expected == 'answered':
                    self.assertEqual(text, f"Daily room-charge amount and unit\n\n{QUOTE}\n[c1]\n\n"
                                           f"Sources\n[c1] {LABEL}, {SECTION}, [1024,1073)")
                else:
                    self.assertNotIn('citations', record)
                    self.assertNotIn('answer_parts', record)
                    self.assertEqual(text, 'The search did not return all the policy text needed.\n'
                                           'Missing parts: limit')

    def answer(self, outcome, question=QUESTION, section=None):
        with patch.object(es, 'select_evidence', return_value=outcome) as select:
            record, text = answers.answer_question('config', 'target', question, section=section)
        select.assert_called_once_with('config', 'target', question, section=section)
        self.assertEqual(record['content_sha256'], le.content_digest(record))
        self.assertEqual(record['schema'], 'fictional-answer-1')
        return record, text

    def reject(self, outcome, section=None):
        with patch.object(es, 'select_evidence', return_value=outcome):
            with self.assertRaisesRegex(answers.CitedAnswerError, 'could not be verified'):
                answers.answer_question('config', 'target', QUESTION, section=section)

    def test_room_limit_renders_exact_text_source_and_stable_record(self):
        source = citation('c1', QUOTE, 1024)
        original = packet(source)
        record, text = self.answer(original, ' \t' + QUESTION + '\n')
        self.assertEqual((record, text), self.answer(original))
        self.assertEqual(record['packet_sha256'], original['content_sha256'])
        self.assertEqual(set(record), {'schema', 'status', 'case_id', 'question', 'bindings',
                                       'packet_sha256', 'answer_parts', 'citations', 'content_sha256'})
        self.assertEqual(record['status'], 'answered')
        self.assertEqual(record['citations'], [source])
        self.assertEqual(text, f'Daily room-charge limit\n\n{QUOTE}\n[c1]\n\nSources\n'
                               f'[c1] {LABEL}, {SECTION}, [1024,1073)')

    def test_part_order_quote_blocks_overlap_and_shared_marks(self):
        data = (citation('c1', 'Full quote.\nNext sentence.', 100),
                citation('c2', 'Next sentence.', 112),
                citation('c3', 'Later quote.', 300, None))
        parts = [{'id': 'later', 'description': 'Later part', 'citation_ids': ['c3', 'c2']},
                 {'id': 'earlier', 'description': 'Earlier part', 'citation_ids': ['c1', 'c2']}]
        record, text = self.answer(packet(*data, parts=parts))
        self.assertEqual(record['answer_parts'], parts)
        main, sources = text.split('\n\nSources\n')
        self.assertEqual(main, 'Later part\n\nLater quote.\n[c3]\n\nNext sentence.\n[c2]\n\n'
                               'Earlier part\n\nFull quote.\nNext sentence.\n[c1]\n\nNext sentence.\n[c2]')
        self.assertEqual([line[:4] for line in sources.splitlines()], ['[c1]', '[c2]', '[c3]'])
        self.assertIn(f'{LABEL}, No section label, [300,312)', sources)

    def test_missing_and_ambiguous_and_unsupported_are_distinct(self):
        missing = reason('cashless', 'required_span_missing', 2982, 3044)
        repeated = reason('preexisting', 'required_span_missing', 1839, 2148)
        record, text = self.answer(gap(missing, repeated, section='4. WAITING PERIODS'),
                                   section='4. WAITING PERIODS')
        self.assertEqual(record['gaps'], [missing, repeated])
        self.assertEqual(record['bindings']['filters']['section'], '4. WAITING PERIODS')
        self.assertEqual(text, 'The search did not return all the policy text needed.\n'
                               'Missing parts: cashless, preexisting')
        self.assertFalse({'question', 'citations', 'answer_parts'} & record.keys())

        blocked = dict(status='evidence_gap', generation_allowed=False, case_id='unresolved',
                       reason='ambiguous_or_conflicting')
        self.assertEqual(self.answer(blocked)[1], 'This question is marked unresolved in the reviewed sample.')
        unknown = dict(status='unsupported_question', generation_allowed=False)
        result, text = self.answer(unknown, 'x' * 9000)
        self.assertEqual(set(result), {'schema', 'status', 'content_sha256'})
        self.assertEqual(text, 'This question is outside the reviewed sample set.')

    def test_premium_display_only_and_missing_premium_range(self):
        question = 'What is the exact premium?'
        cite = citation('c1', 'This document does not specify the premium.', 3074,
                        '8. INFORMATION NOT PROVIDED')
        disclosure = reason('premium', 'source_does_not_specify', cite['start'], cite['end'])
        record, text = self.answer(gap(disclosure, disclose=[cite], question=question), question)
        self.assertEqual(record['status'], 'evidence_gap')
        self.assertEqual(record['disclosure_citations'], [cite])
        self.assertNotIn('answer_parts', record)
        self.assertTrue(text.startswith('See the policy disclosure below.\n\nPolicy disclosure\n\n'
                                        + cite['quote'] + '\n[c1]'))
        miss = dict(disclosure, reason='required_span_missing')
        empty, text = self.answer(gap(miss, question=question), question)
        self.assertNotIn('disclosure_citations', empty)
        self.assertNotIn('does not specify', text)
        self.assertIn('Missing parts: premium', text)

    def test_invalid_selector_shapes_scope_and_citation_links_fail_closed(self):
        good = packet(citation('c1', QUOTE, 1024))
        invalid = [
            dict(good, content_sha256='0' * 64), le.seal(dict(good, generation_allowed=1)),
            le.seal(dict(good, question='Different question?')),
            le.seal(dict(good, build_uuid='not-uuid')),
            le.seal(dict(good, filters={'sources': [SOURCE, SOURCE], 'section': None})),
            le.seal(dict(good, citations=[dict(good['citations'][0], source_sha256='0' * 64)])),
            le.seal(dict(good, citations=[dict(good['citations'][0], end=1072)])),
            le.seal(dict(good, parts=[dict(good['parts'][0], citation_ids=['missing'])])),
            le.seal(dict(good, parts=[dict(good['parts'][0], citation_ids=['c1', 'c1'])])),
            le.seal(dict(good, citations=good['citations'] + [citation('c2', 'Extra.', 2090)])),
            dict(status='unsupported_question', generation_allowed=False, citations=good['citations']),
            dict(status='evidence_gap', generation_allowed=False, reason='ambiguous_or_conflicting'),
        ]
        for index, bad in enumerate(invalid):
            with self.subTest(index=index):
                self.reject(bad)
        self.reject(good, section=SECTION)

    def test_malformed_disclosures_or_gap_context_fail_closed(self):
        cite = citation('c1', 'No numeric premium specified.', 3074)
        omission = reason('premium', 'source_does_not_specify', cite['start'], cite['end'])
        good = gap(omission, disclose=[cite])
        for bad in (
            dict(good, question='Different question?'),
            dict(good, gaps=[dict(omission, reason='required_span_missing')]),
            gap(omission),
            dict(good, disclosure_citations=[dict(cite, source_sha256='0' * 64)]),
            dict(good, disclosure_citations=[dict(cite, quote='short')]),
            dict(good, disclosure_citations=[dict(cite, start=cite['start']+1, end=cite['end']+1)]),
        ):
            self.reject(bad)
        self.reject(good, section=SECTION)
        self.reject(gap(omission, disclose=[cite], section='7. CLAIMS'), section='7. CLAIMS')

    def test_inclusive_canonical_answer_budget_leaves_no_partial_text(self):
        def render(length):
            return self.answer(packet(citation('c1', 'X' * length, 0)))

        initial, _ = render(6600)
        size = len(le.canonical(initial))
        at = 6600 + 8192 - size
        record, text = render(at)
        self.assertEqual(len(le.canonical(record)), 8192)
        self.assertIn('X' * at, text)

        over, text = render(at + 1)
        self.assertEqual((over['reason'], over['measured_bytes'], over['limit_bytes']),
                         ('budget_exceeded', 8193, 8192))
        self.assertEqual(set(over), {'schema', 'status', 'case_id', 'packet_sha256',
                                     'reason', 'measured_bytes', 'limit_bytes', 'content_sha256'})
        self.assertEqual(text, 'The complete evidence is too large to show.')

    def test_oversized_unicode_disclosure_preserves_all_original_gap_reasons(self):
        cite = citation('c1', 'é' * 1450, 0)
        disclosure = reason('premium', 'source_does_not_specify', cite['start'], cite['end'])
        missing = reason('other', 'required_span_missing', 2000, 2030)
        record, text = self.answer(gap(disclosure, missing, disclose=[cite]))
        self.assertEqual(record['gaps'], [disclosure, missing])
        self.assertNotIn('disclosure_citations', record)
        self.assertNotIn('citations', record)
        self.assertGreater(record['budget']['measured_bytes'], 8192)
        self.assertEqual(record['budget']['reason'], 'budget_exceeded')
        self.assertNotIn('é', text)
        self.assertIn('Missing parts: other', text)
        self.assertIn('The policy disclosure is too large to show.', text)

    def test_public_signature_and_safe_errors(self):
        params = signature(answers.answer_question).parameters
        self.assertEqual(list(params), ['config_path', 'target_path', 'question', 'section'])
        self.assertEqual(params['section'].kind, params['section'].KEYWORD_ONLY)
        for failure, expected in (
            (es.EvidenceSelectionError('Select an audited exact-mode target.'), 'Select an audited'),
            (AttributeError('private value'), 'failed unexpectedly'),
        ):
            with patch.object(es, 'select_evidence', side_effect=failure):
                with self.assertRaisesRegex(answers.CitedAnswerError, expected) as caught:
                    answers.answer_question('config', 'target', QUESTION)
            self.assertNotIn('private value', str(caught.exception))
