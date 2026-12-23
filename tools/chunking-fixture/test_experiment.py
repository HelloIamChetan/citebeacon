"""Focused fixture checks. Generated check data stays in the repository."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import experiment as exp


class FixtureChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spans, questions, cls.snapshot, cls.admission = exp.admit()
        cls.queries = {q['id']: q for q in questions}

    def build_for_check(self, strategy):
        recipe = exp.build_identity(strategy, self.spans, self.snapshot, self.admission)
        return exp.make_passages(self.spans, recipe)['passages']

    def test_silver_clause_includes_exception_beyond_gold_fragment(self):
        for strategy in exp.STRATEGIES:
            with self.subTest(strategy=strategy):
                passages = self.build_for_check(strategy)
                q = self.queries['mixed-clause']
                selected = next(refs for refs in passages.values() if refs[0][0] == 'benefit')
                group, _, failure = exp.resolve(selected, self.spans, q)
                self.assertIsNone(failure)
                self.assertEqual({s for s, _, _ in group}, {'benefit', 'exception'})
                result = exp.retrieve(passages, self.spans, q, budget=1)
                self.assertEqual(result['ranges'], [])
                self.assertEqual(result['gaps'][0]['reason'], 'delivery_budget')
                self.assertEqual(result['gaps'][0]['rank'], 1)

    def test_sentence_splitting_does_not_drop_later_condition(self):
        passages = self.build_for_check('structural')
        selected = next(refs for refs in passages.values()
                        if refs[0][0] == 'medication' and refs[0][1] == 0)
        self.assertLess(len(selected), len(exp.token_ranges(self.spans['medication'])))
        group, _, failure = exp.resolve(selected, self.spans, self.queries['sentence-split'])
        self.assertIsNone(failure)
        self.assertEqual(group, set(exp.token_ranges(self.spans['medication'])))

    def test_scope_checks_option_and_amount(self):
        span = self.spans['equipment-band']
        self.assertTrue(exp.applies(span, self.queries['mobility-boundary']))
        self.assertFalse(exp.applies(span, self.queries['option-off']))
        self.assertFalse(exp.applies(span, self.queries['mobility-low']))

    def test_comparison_has_no_scope_or_result_integrity_failures(self):
        builds = {name: (self.build_for_check(name), {'id': name}) for name in exp.STRATEGIES}
        report = exp.evaluate(builds, self.spans, list(self.queries.values()),
                              self.snapshot, self.admission)
        for strategy, run in report['strategies'].items():
            for profile, result in run['profiles'].items():
                with self.subTest(strategy=strategy, profile=profile):
                    score = result['score']
                    self.assertEqual(score['unexpected_result_count'], 0)
                    self.assertEqual(score['counts'].get('invalid_result', 0), 0)
                    self.assertEqual(score['counts'].get('wrong_scope', 0), 0)
                    for row in result['rows']:
                        question = self.queries[row['id']]
                        for sid, _, _ in row['ranges']:
                            span = self.spans[sid]
                            self.assertEqual(span['document'], question['document'])
                            self.assertEqual(span['edition'], question['edition'])
                            self.assertEqual(span['role'], question['role'])
                            if span['variant'] != 'all':
                                self.assertEqual(span['variant'], question['variant'])
                            self.assertIn(question['amount'], range(span['minimum'], span['maximum'] + 1))
                            self.assertTrue(all(option in question['options']
                                                for option in span['options']))

    def test_preflight_prices_two_groups_and_scores_missing_rows(self):
        passages = self.build_for_check('structural')
        query = self.queries['two-groups']
        minimum = exp.minimum_cost(passages, self.spans, query)
        group, _, _ = exp.resolve(exp.token_ranges(self.spans['room-silver']), self.spans, query)
        self.assertEqual(minimum, exp.cost(group | set(exp.token_ranges(self.spans['dental'])), self.spans))
        score = exp.classify([], [query], self.spans, {query['id']: minimum}, minimum, 'main')
        self.assertEqual(score['denominator'], 1)
        self.assertEqual(score['counts'], {'invalid_result': 1})

    def test_invalid_registry_fails_closed_until_quarantined(self):
        scratch = exp.ROOT / 'checks' / uuid4().hex
        with patch.object(exp, 'ROOT', scratch):
            recipe = exp.build_identity('structural', self.spans, self.snapshot, self.admission)
            bid = exp.digest(exp.encode(recipe))
            path = exp.build_path(bid)
            interrupted = path / 'attempts' / 'interrupted'
            interrupted.mkdir(parents=True)
            registry = path / 'registry.json'
            registry.write_text('{"attempt":', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'owner-authorized quarantine'):
                exp.build('structural', self.spans, self.snapshot, self.admission)
            registry.rename(path / 'quarantined-registry.json')
            _, identity = exp.build('structural', self.spans, self.snapshot, self.admission)
            self.assertEqual(identity['id'], bid)
            self.assertTrue(interrupted.exists())
            self.assertEqual((path / 'quarantined-registry.json').read_text(), '{"attempt":')
            attempt = json.loads(registry.read_text())['attempt']
            with (path / 'attempts' / attempt / 'index.json').open('ab') as index:
                index.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'index digest mismatch'):
                exp.open_build(bid, self.spans, self.snapshot, self.admission)

    def test_producer_identity_changes_build_id_without_version_bump(self):
        args = ('windows', self.spans, self.snapshot, self.admission)
        original = exp.build_identity(*args)
        with patch.object(exp, 'producer', return_value='a' * 64):
            changed = exp.build_identity(*args)
        self.assertEqual(original['strategy_version'], changed['strategy_version'])
        self.assertNotEqual(exp.digest(exp.encode(original)), exp.digest(exp.encode(changed)))


if __name__ == '__main__':
    unittest.main()
