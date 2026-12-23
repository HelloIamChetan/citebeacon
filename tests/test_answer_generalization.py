"""Artificial terms unrelated to the development questions."""
import unittest

from insurance_rag import answer_parts as ap
from insurance_rag.luna_answers import _proposal_spans


def run_parts(question, wire, texts):
    citations = {k: dict(text=v, source_sha256=k[0]) for k, v in texts.items()}
    proposal = _proposal_spans({'parts': wire}, question)
    parts = ap.validate_proposal(proposal, question, citations)
    return ap.resolve_parts(parts, question, citations)


def finding(text, *keys):
    return dict(text=text, citation_ids=list(keys))


class RequestTests(unittest.TestCase):
    def test_whole_request_needs_no_boundaries_or_self_reference(self):
        question = '  Is the waiver automatic despite the fee? '
        answer = dict(claims=[finding('Approval is required.', 'a')])
        part, = run_parts(question, dict(whole=answer), {'a': 'Requires approval.'})
        self.assertEqual((part['start'], part['end']), (2, len(question.rstrip())))
        for invalid in [dict(whole=dict(answer, depends_on=[])), dict(whole=answer, last_word=7),
                        [dict(answer=dict(answer, depends_on=[]), last_word=7)]]:
            with self.assertRaises(ValueError):
                run_parts(question, invalid, {'a': 'Requires approval.'})

    def test_limited_is_partial_and_cannot_unlock_payment(self):
        answer = dict(limited_findings=[finding('Only the northern district is listed.', 't')])
        texts = {'t': 'Service area is north.'}
        single = run_parts('At the border?', dict(whole=answer), texts)
        self.assertEqual(ap.status_for(single), 'partial_answer')
        self.assertIn('incomplete', ap.LABELS[single[0]['outcome']].lower())
        result = run_parts('Eligible? Paid?', [
            dict(last_word=1, answer=dict(answer, depends_on=[])),
            dict(last_word=2, answer=dict(claims=[finding('Yes.', 't')],
                                          depends_on=[dict(request=1, state='met')]))], texts)
        self.assertEqual([p['outcome'] for p in result], ['limited', 'withheld'])
        bad = dict(limited_findings=[finding('The fee is INR 93.', 't')])
        part, = run_parts('Fee?', dict(whole=bad), texts)
        self.assertEqual(part['outcome'], 'withheld')

    def test_denial_kept_without_calculation(self):
        answer = dict(claims=[finding('This stay is excluded.', 'z'),
                              dict(room_excess=dict(amount='₹230', cap='INR 90'), citation_id='y')])
        texts = {'z':'Excluded.', 'y':'INR 90 a day.'}
        part, = run_parts('₹230 a day?', dict(whole=answer, eligibility='not_met'), texts)
        self.assertEqual([e['text'] for e in part['entries']], ['This stay is excluded.'])
        for wire in [dict(whole=answer), dict(whole=answer, eligibility='approved')]:
            with self.assertRaises(ValueError):
                run_parts('₹230 a day?', wire, texts)


class RoomTests(unittest.TestCase):
    def compare(self, question, second='Daily rate INR 930.', binding='b'):
        wire = dict(whole=dict(scoped_claims=[dict(room_limit_id='a'), dict(room_limit_id=binding)],
                               alternatives=[dict(term_id='b', condition_id='b2')]), eligibility='unknown')
        return run_parts(question, wire, {'a':'INR 420 per day.', 'b':second,
                                          'b2':'Requires enrollment.', 'c':'Daily limit INR 12.'})

    def test_two_conditional_totals_and_exact_sources(self):
        for rate, count in [('8 nights at INR 820/night',8), ('three days at ₹820 per day',3),
                            ('twenty-one nights at Rs. 820 a night',21)]:
            part, caveat = self.compare(rate+' plus INR 50?')
            self.assertEqual(caveat['outcome'], 'applicability_unclear')
            self.assertEqual([(e['citation_ids'],e['calculation']['total']) for e in part['entries']],
                             [(['a'],400*count),(['b'],0)])
            text = ap.calculation_text(part['entries'][0]['calculation'], 'A')
            self.assertIn('If A', text)
            self.assertIn('remaining cover', text)
            if 'night' in rate:
                self.assertIn('billing day', text)

    def test_all_or_none_and_no_cross_request_binding(self):
        for args in [('3 or 4 nights at ₹820/night',), ('2-4 days at ₹820/day',),
                     ('about two nights at ₹820/night',), ('2 days at ₹820/night',),
                     ('3 nights at ₹820/night or ₹830/night',), ('₹820/night',),
                     ('4 nights at ₹820/night', 'INR 450/day or INR 700/day.'),
                     ('4 nights at ₹820/night', 'Daily rate INR 930.', 'c')]:
            with self.subTest(args=args):
                part, _ = self.compare(*args)
                self.assertEqual(part['outcome'], 'limited')
                self.assertTrue(part['entries'])
                self.assertFalse(any(e['calculation'] for e in part['entries']))
        parts = run_parts('Three nights? ₹830/night?', [
            dict(last_word=2, answer=dict(gap=True)),
            dict(last_word=3, answer=dict(claims=[dict(room_limit_id='a')], depends_on=[]))],
            {'a':'INR 12 per day.'})
        self.assertEqual(parts[1]['outcome'], 'limited')

    def test_different_results_without_conditions_are_not_combined(self):
        wire = dict(whole=dict(claims=[dict(room_limit_id=k) for k in ['a', 'b']]),
                    eligibility='unknown')
        part, = run_parts('INR 619/day for eight days?', wire, {'a':'Daily cap INR 120.', 'b':'INR 890/day.'})
        self.assertEqual(part['outcome'], 'limited')
        self.assertTrue(part['calculation_incomplete'])
        self.assertFalse(any(e['calculation'] for e in part['entries']))

    def test_no_duration_from_currency_or_partial_number(self):
        for text in ['INR 9 days at INR 50/day', 'one hundred and six days at ₹80/day',
                     '1.5 days at ₹75/day']:
            self.assertIsNone(ap._charge(text))

    def test_offer_only_relevant_operations(self):
        import json
        from insurance_rag.luna_answers import LunaAdapter
        adapter = LunaAdapter(propose_instructions='Inspect.')
        passages = [dict(id='a', section='Fees', source_sha256='x', ranked_hit=True,
                         text='INR 200/day. Overall maximum INR 10000.')]
        for question, op in [('Six nights at INR 400/night plus Rs. 40?', 'room_limit_id'),
                             ('INR 400/day?', 'room_excess'),
                             ('Paid INR 600. New bill Rs. 300?', 'aggregate_split')]:
            data = dict(question=question, passages=passages, disclosure_only_ids=[])
            schema = json.loads(adapter.render('propose', json.dumps(data).encode()))['text']['format']['schema']
            for key in ['room_limit_id', 'room_excess', 'aggregate_split']:
                self.assertEqual(key in str(schema), key == op)

    def test_generation_boundaries_and_evidence_guidance(self):
        import json
        from insurance_rag.luna_answers import LunaAdapter
        adapter = LunaAdapter(propose_instructions='Inspect.')
        data = dict(question='Where? And why?', disclosure_only_ids=[],
                    passages=[dict(id='t', source_sha256='z', ranked_hit=True, section=None, text='Zone A.')])
        schema = json.loads(adapter.render('propose', json.dumps(data).encode()))['text']['format']['schema']
        single, many = schema['properties']['parts']['anyOf']
        self.assertEqual(many['items']['properties']['last_word']['maximum'], 3)
        for choice in single['properties']['whole']['anyOf']:
            if 'limited_findings' in choice['required'] or 'alternatives' in choice['required']:
                self.assertTrue(choice['description'])


class IndependentFindingTests(unittest.TestCase):
    texts = {'a': 'A courier fee is excluded.', 'a2': 'Prior approval is required.',
             'a3': 'Total limit INR 250.', 'b': 'Different terms apply abroad.'}
    fee = dict(standalone_fact='The ₹23 courier fee is excluded.', citation_ids=['a'])
    bad = finding('The total payable is INR 87.', 'a2')

    def resolve(self, *entries, limited=False):
        answer = dict(limited_findings=list(entries)) if limited else dict(claims=list(entries))
        part, = run_parts('What about ₹23 in fees?', dict(whole=answer, eligibility='unknown'), self.texts)
        return part

    def test_preserves_only_explicit_independent_facts(self):
        for limited in (True, False):
            part = self.resolve(self.fee, self.bad, finding('A related statement.', 'a'), limited=limited)
            self.assertEqual(part['outcome'], 'limited')
            self.assertEqual(part['removed_entries'], 2)
            self.assertEqual(part['calculation_issue'], 'amount_validation_failed')
            self.assertEqual([e['text'] for e in part['entries']], [self.fee['standalone_fact']])
            self.assertNotIn('standalone', str(part))
            self.assertNotIn('87', str(part))
            self.assertNotIn('a2', str(part))
            self.assertEqual(ap.status_for([part]), 'partial_answer')

    def test_rejects_unmarked_unsupported_or_missing_condition(self):
        for entries in [
            [finding('A fee applies.', 'a'), self.bad],
            [dict(self.fee, standalone_fact='The fee is ₹91.'), self.bad],
            [self.fee, self.bad, finding('Prior approval required.', 'a2')],
            [self.fee, finding('The adjusted amount is ₹76.', 'b')],
        ]:
            part = self.resolve(*entries)
            self.assertEqual((part['outcome'], part['entries']), ('withheld', []))

    def test_aggregate_binding_failure_does_not_erase_independent_fact(self):
        op = dict(aggregate_split=dict(prior_paid='₹17', bill='₹23', limit_id='a3', rule_ids=[]))
        part = self.resolve(op, self.fee)
        self.assertEqual(part['outcome'], 'limited')
        self.assertEqual(part['removed_entries'], 1)
        self.assertNotIn('prior_paid', str(part))

    def test_success_does_not_expose_marker_or_recovery_notice(self):
        part = self.resolve(self.fee)
        self.assertEqual(part['outcome'], 'supported')
        self.assertNotIn('standalone', str(part))
        self.assertNotIn('removed_entries', part)

    def test_never_unlocks_a_dependent_or_bypasses_a_prerequisite(self):
        for incoming in (True, False):
            deps = [dict(request=1, state='unknown')] if incoming else []
            results = run_parts('Eligible? ₹23 fee? Payment?', [
                dict(last_word=1, answer=dict(gap=True)),
                dict(last_word=3, answer=dict(claims=[self.fee, self.bad], depends_on=deps)),
                dict(last_word=4, answer=dict(claims=[finding('Allowed.', 'a')],
                                              depends_on=[dict(request=2, state='met')]))], self.texts)
            self.assertEqual(results[1]['outcome'], 'withheld' if incoming else 'limited')
            self.assertEqual(results[2]['outcome'], 'withheld')

    def test_no_recovery_from_malformed_or_scoped_entries(self):
        for value in [dict(claims=[self.fee, dict(self.bad, citation_ids=['unknown'])]),
                      dict(claims=[dict(self.fee, text='Second text.'), self.bad]),
                      dict(alternatives=[dict(term_id='a', condition_id='a2')],
                           scoped_claims=[self.fee, self.bad])]:
            with self.assertRaises(ValueError):
                run_parts('What about ₹23?', dict(whole=value, eligibility='unknown'), self.texts)


class AmountReferenceTests(unittest.TestCase):
    def test_figure_lookup_keeps_distinct_sources_and_excludes_restricted_passages(self):
        import json
        from insurance_rag.luna_answers import LunaAdapter
        passages = [dict(id=k, source_sha256=k[0], ranked_hit=False, section=None, text=t)
                    for k, t in [('z', 'Limit INR 310.'), ('a', 'Limit INR 430.'),
                                 ('a2', 'Unspecified INR 555.'), ('a3', 'No mention.')]]
        data = dict(question='Which terms differ?', passages=passages, disclosure_only_ids=['a2'])
        adapter = LunaAdapter(propose_instructions='Inspect.')
        packet = json.loads(json.loads(adapter.render('propose', json.dumps(data).encode()))['input'][0]['content'])
        self.assertEqual(packet['amount_references'], {'z': ['INR 310'], 'a': ['INR 430']})

    def test_multiple_findings_can_share_a_decision_but_ranges_cannot_overlap(self):
        first = dict(standalone_fact='Passes are included.', citation_ids=['a'])
        second = finding('Parking is separate.', 'b')
        texts = {'a':'Passes are included.', 'b':'Parking is separate.'}
        question = 'Is everything included?'
        result, = run_parts(question, dict(whole=dict(claims=[first, second])), texts)
        self.assertEqual([e['citation_ids'] for e in result['entries']], [['a'], ['b']])
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            run_parts(question, [dict(last_word=3, answer=dict(claims=[e], depends_on=[]))
                                 for e in [first, second]], texts)
