"""Local financial operations, prerequisite isolation and one-call contract."""
import unittest

from insurance_rag import answer_parts as ap
from insurance_rag.luna_answers import _proposal_spans, LunaAdapter


def resolve(question, answers, texts):
    if len(answers) == 1:
        answer = answers[0][1].copy()
        assert not answer.pop('depends_on', [])
        wire = dict(whole=answer)
        if ap.amounts(question):
            wire['eligibility'] = 'unknown'
    else:
        wire = [dict(last_word=n, answer=a) for n, a in answers]
    packet = _proposal_spans({'parts': wire}, question)
    citations = {k: dict(text=t, source_sha256=k) for k, t in texts.items()}
    return ap.resolve_parts(ap.validate_proposal(packet, question, citations), question, citations)


def claim(text, edges=()):
    return dict(claims=[dict(citation_ids=['a'], text=text)], depends_on=list(edges))


class SingleCallTests(unittest.TestCase):
    def test_no_verifier_stage(self):
        adapter = LunaAdapter(propose_instructions='Answer.')
        with self.assertRaises(ValueError):
            adapter.metadata('verify')

    def test_denial_unknown_and_disclosure_are_independent(self):
        for state in ['not_met', 'unknown', 'met']:
            parts = resolve('Eligible? Payment? Renewal?', [
                (1, claim('Eligible.' if state == 'met' else 'Eligibility has not been established.')),
                (2, claim('Payment follows.', [dict(request=1, state=state)])),
                (3, dict(disclosure_ids=['b'], depends_on=[dict(request=1, state='unknown')]))],
                {'a': 'Rule.', 'b': 'Renewal not specified.'})
            self.assertEqual(parts[1]['outcome'], 'supported' if state == 'met' else 'withheld')
            self.assertEqual(bool(parts[1]['entries']), state == 'met')
            self.assertEqual(parts[2]['outcome'], 'unspecified')

    def test_invalid_or_circular_edges(self):
        for edges in [[dict(request=1, state='yes')], [dict(request=2, state='met')],
                      [dict(request=1, state='met')]*2]:
            with self.assertRaises(ValueError):
                resolve('A? B?', [(1, claim('A')), (2, claim('B', edges))], {'a':'A'})

    def test_common_result_only_if_every_cited_cap_agrees(self):
        for cost, outcome in [('₹300', 'supported'), ('₹490', 'withheld')]:
            op = dict(common_excess=dict(amount=cost, cap_ids=['a','b']))
            part, = resolve(f'{cost} per day?', [(3, dict(claims=[op], depends_on=[]))],
                            {'a':'Room charge INR 400 per day.', 'b':'Daily room limit is INR 600.'})
            self.assertEqual(part['outcome'], outcome)
            if outcome == 'supported':
                self.assertEqual(part['entries'][0]['calculation']['excess'], 0)
                self.assertIn('enough', ap.calculation_text(part['entries'][0]['calculation'], 'Sources'))

    def test_aggregate_uses_only_bound_amounts_and_a_cited_limit(self):
        for prior,bill,cap,expected in [('₹810','₹320','INR 1,000',(190,130)),
                                        ('₹810','₹320','INR 1,500',(320,0)),
                                        ('₹810','₹320','INR 810',(0,320)),
                                        ('₹810','₹320','INR 800',None),
                                        ('₹818','₹320','INR 1,000',None),
                                        ('₹810','₹810','INR 1,000',None),
                                        ('₹810','₹320','USD 1,000',None)]:
            op=dict(aggregate_split=dict(prior_paid=prior,bill=bill,limit_id='a',rule_ids=['b']))
            part,=resolve('Insurer paid ₹810. Bill ₹320?', [(5,dict(claims=[op],depends_on=[]))],
                          {'a':f'Aggregate limit {cap}.','b':'You owe the excess.'})
            if expected is None:
                self.assertEqual(part['outcome'], 'withheld')
                self.assertFalse(part['entries'])
            else:
                calc=part['entries'][0]['calculation']
                self.assertEqual((calc['payable'],calc['share']),expected)
                text=ap.calculation_text(calc,'Source')
                self.assertIn('same policy period',text)
                self.assertIn('eligible',text)

    def test_no_citation_or_denial_for_unanswered_request(self):
        p,=resolve('Taxi?', [(1,dict(gap=True))], {'a':'Meals.'})
        self.assertFalse(p['entries'])
        self.assertIn('No answer was found',ap.LABELS[p['outcome']])

    def test_prose_cannot_bypass_monetary_checks(self):
        for text, ids in [('No excess under either cap.', ['a', 'b']),
                          ('You are owed INR 91.', ['a'])]:
            part, = resolve('₹490 per day?', [(3, dict(claims=[dict(text=text, citation_ids=ids)],
                                                       depends_on=[]))],
                            {'a': 'INR 400 per day.', 'b': 'Daily cap INR 600.'})
            self.assertEqual(part['outcome'], 'withheld')
            self.assertFalse(part['entries'])

    def test_dependency_cascade_preserves_an_independent_fact(self):
        parts = resolve('A? B? C? D?', [
            (1, dict(gap=True)), (2, claim('B.', [dict(request=1, state='met')])),
            (3, claim('C.', [dict(request=2, state='met')])), (4, claim('D.'))], {'a': 'D.'})
        self.assertEqual([part['outcome'] for part in parts],
                         ['evidence_gap', 'withheld', 'withheld', 'supported'])

    def test_calculation_cannot_use_a_daily_limit_as_an_aggregate(self):
        op = dict(aggregate_split=dict(prior_paid='₹21', bill='₹122', limit_id='a', rule_ids=[]))
        part, = resolve('Paid ₹21. Bill ₹122?', [(4,dict(claims=[op],depends_on=[]))],
                        {'a':'Daily maximum INR 500.'})
        self.assertEqual(part['outcome'], 'withheld')

    def test_matching_daily_limits_from_prose_are_recomputed(self):
        entries = [dict(text='The charge fits.', citation_ids=['a','b']),
                   dict(text='The change starts after an unspecified event.', citation_ids=['c'])]
        p, = resolve('₹322 per day?', [(3,dict(claims=entries, depends_on=[]))],
                     {'a':'INR 450 per day.', 'b':'Daily cap INR 850.', 'c':'Starts after approval.'})
        self.assertEqual(p['outcome'], 'supported')
        self.assertEqual(p['entries'][0]['calculation']['caps'], [450,850])
        self.assertEqual(p['entries'][0]['calculation']['excess'], 0)
        self.assertEqual(p['entries'][1]['text'], 'The charge fits.')
        self.assertEqual(p['entries'][2]['citation_ids'], ['c'])
