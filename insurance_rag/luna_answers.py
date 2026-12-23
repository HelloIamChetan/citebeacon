"""OpenAI Responses adapter for the fictional attachment-answer pilot."""

import http.client
import json
import os
import re

from . import answer_parts, learning_embeddings as le, public_policy
from .attached_answers import InvalidModelOutput, ModelOutputLimit


_MODEL = 'gpt-6-luna'
_INPUT_BYTES = 32_768
_OUTPUT_TOKENS = 2048
_REASONING = 'low'
_RESPONSE_BYTES = 131_072


def _object(**properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


_STRING = {'type': 'string'}


def _array(items):
    return {'type': 'array', 'items': items}


_INDEX = {'type': 'integer', 'minimum': 1}


def _choices(values):
    return {'type': 'string', 'enum': list(values)}


def _dependencies():
    items = _object(request=_INDEX, state=_choices(['met', 'not_met', 'unknown']))
    return {**_array(items), 'description': (
        'Add a dependency only when the truth of this answer requires '
        'a finding in another part. Would this answer still be true if eligibility were unknown? '
        'For a self-contained conditional procedure use [] even when the topic is shared. '
        'An assertion of personal entitlement or payment requires the relevant findings.'
    )}


def _requests(choices, monetary, word_count):
    # Preserve the same evidence guidance in both forms. Only a separate
    # request can depend on another request.
    whole = [dict(choice, **_object(**{k: v for k, v in choice['properties'].items()
                                      if k != 'depends_on'})) for choice in choices]
    fields = {'whole': {'anyOf': whole, 'description': (
        'One decision with one OR MANY findings. Background, comparisons, conditions and scenarios '
        'belong to that same decision.')}}
    if monetary:
        fields['eligibility'] = _choices(['met', 'not_met', 'unknown'])
    last = dict(_INDEX, maximum=word_count, description=(
        f'End of this distinct request, strictly increasing. The final one must be {word_count}.'))
    part = _object(last_word=last, answer={'anyOf': choices})
    return _object(parts={'anyOf': [_object(**fields), dict(_array(part), minItems=2,
        description='Separate requests only. If two findings address the same words, put them together inside whole.')]})


def _proposal_schema(passages, daily_amounts, restricted, amounts, repeated, word_count):
    disclosures = _object(disclosure_ids={**_array(_choices(hit['id'] for hit in passages)), 'minItems': 1})
    passages = [hit for hit in passages if hit['id'] not in restricted]
    gap = {**_object(gap={'type': 'boolean', 'enum': [True]}),
           'description': 'Use for a request with no direct evidence. No citation can prove silence.'}
    if not passages:
        return _requests([disclosures, gap], bool(amounts), word_count)
    citation = _choices(hit['id'] for hit in passages)
    references = {**_array(citation), 'minItems': 1}
    by_source = {}
    for hit in passages:
        by_source.setdefault(hit['source'], []).append(hit['id'])
    single_source = {'anyOf': [{**_array(_choices(ids)), 'minItems': 1} for ids in by_source.values()]}

    cap_ids = [hit['id'] for hit in passages if answer_parts.daily_caps(hit['text'])]
    limit_ids = [hit['id'] for hit in passages if set(answer_parts.amounts(hit['text']))
                 - set(answer_parts.daily_caps(hit['text']))]

    def prose(refs, *, scoped=False):
        ordinary = _object(text={**_STRING, 'description': (
            'A finding that needs surrounding context. Include necessary exceptions. '
            'Use a calculation object for arithmetic.')}, citation_ids=refs)
        if scoped:
            return [ordinary]
        return [_object(standalone_fact={**_STRING, 'description': (
            'An independent fact with all its own conditions and exceptions. Never a computed '
            'total, conditional payment or one side of a comparison.')}, citation_ids=refs), ordinary]

    def claims(refs, *, scoped=False):
        variants = prose(refs, scoped=scoped)
        if repeated and cap_ids:
            variants.insert(0, dict(_object(room_limit_id=_choices(cap_ids)), description=(
                'Required for each relevant daily cap in a room cost calculation. Include conditional limits.')))
        elif daily_amounts:
            variants.append(_object(room_excess=_object(amount=_choices(daily_amounts), cap=_STRING),
                                    citation_id=citation))
            if len(cap_ids) >= 2 and not scoped:
                variants.append(_object(common_excess=_object(
                    amount=_choices(daily_amounts), cap_ids={**_array(_choices(cap_ids)), 'minItems': 2})))
        if len(amounts) >= 2 and limit_ids and not scoped and not repeated:
            variants.append(_object(aggregate_split=_object(
                prior_paid=_choices(amounts), bill=_choices(amounts),
                limit_id=_choices(limit_ids), rule_ids=_array(citation))))
        return _array(variants[0] if len(variants) == 1 else {'anyOf': variants})

    # Let Luna choose absence of evidence before committing to any citations.
    choices = [
        gap,
        {**_object(claims={**claims(references), 'minItems': 1}, depends_on=_dependencies()),
         'description': 'Only when an applicable rule actually answers this request. Never cite silence.'},
        dict(_object(limited_findings={**_array({'anyOf': prose(references)}), 'minItems': 1},
                     depends_on=_dependencies()), description=(
            'Direct evidence resolves part of the decision. Explain the specific remaining uncertainty.')),
        dict(_object(alternatives={**_array(_object(term_id=citation, condition_id=citation)), 'minItems': 1},
                     scoped_claims=claims(single_source, scoped=True), depends_on=_dependencies()),
             description='Different results under competing provisions. Pair each changed term with its own condition.'),
        disclosures,
        _object(conflict_ids={**references, 'minItems': 2}, depends_on=_dependencies()),
        _object(clarification_ids=references),
    ]
    return _requests(choices, bool(amounts), word_count)


def _words(question):
    # Keep amounts intact but allow individual asks to end before a separator.
    return list(re.finditer(r'(?:[^\s,;]|(?<=\d),(?=\d))+|[,;]', question))


def _entries(role, ids):
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError('Expected distinct citations.')
    return [dict(role=role, citation_ids=[key], text='', calculation=None) for key in ids]


def _prose_entry(item, *, scoped=False):
    if not scoped and 'standalone_fact' in item:
        le.keys(item, {'standalone_fact', 'citation_ids'}, 'independent finding')
        return dict(role='support', calculation=None, standalone=True,
                    text=item['standalone_fact'], citation_ids=item['citation_ids'])
    le.keys(item, {'text', 'citation_ids'}, 'claim')
    return dict(role='support', calculation=None, **item)


def _answer_groups(answer):
    """Build the core's citation roles from one answer per ask."""
    if answer.keys() == {'limited_findings'}:
        findings = answer['limited_findings']
        if not isinstance(findings, list) or not findings:
            raise ValueError('Expected cited findings.')
        yield 'limited', [_prose_entry(item) for item in findings]
    elif answer.keys() in ({'claims'}, {'scoped_claims', 'alternatives'}):
        claims = answer.get('claims', answer.get('scoped_claims'))
        alternatives = answer.get('alternatives', [])
        if not isinstance(claims, list) or not isinstance(alternatives, list):
            raise ValueError('Expected lists of claims and conditional terms.')
        if not (claims if 'claims' in answer else alternatives):
            raise ValueError('Expected a claim or a conditional term.')
        supported = []
        for claim in claims:
            if 'room_limit_id' in claim:
                le.keys(claim, {'room_limit_id'}, 'room illustration')
                supported.append(dict(role='support', text='', citation_ids=[claim['room_limit_id']],
                                      calculation=claim))
            elif 'aggregate_split' in claim:
                le.keys(claim, {'aggregate_split'}, 'aggregate calculation')
                op = claim['aggregate_split'].copy()
                rule_ids = op.pop('rule_ids')
                if not isinstance(rule_ids, list):
                    raise ValueError('Expected calculation citations.')
                ids = list(dict.fromkeys([op['limit_id'], *rule_ids]))
                le.keys(op, {'prior_paid', 'bill', 'limit_id'}, 'aggregate operands')
                supported.append(dict(role='support', text='', citation_ids=ids, calculation=op))
            elif 'common_excess' in claim:
                le.keys(claim, {'common_excess'}, 'common daily calculation')
                op = claim['common_excess']
                le.keys(op, {'amount', 'cap_ids'}, 'daily operands')
                if not isinstance(op['cap_ids'], list) or len(op['cap_ids']) < 2:
                    raise ValueError('Expected multiple limits.')
                supported.append(dict(role='support', text='', citation_ids=op['cap_ids'],
                                      calculation={'amount': op['amount']}))
            elif 'room_excess' in claim:
                le.keys(claim, {'room_excess', 'citation_id'}, 'daily excess')
                supported.append(dict(role='support', text='', citation_ids=[claim['citation_id']],
                                      calculation=claim['room_excess']))
            else:
                supported.append(_prose_entry(claim, scoped='scoped_claims' in answer))
        if supported:
            yield 'supported', supported
        if alternatives:
            # Preserve each pair, even when two terms share the same condition.
            entries = []
            for pair in alternatives:
                le.keys(pair, {'term_id', 'condition_id'}, 'conditional term')
                entries.extend(_entries('source_term', [pair['term_id']]))
                entries.extend(_entries('applicability', [pair['condition_id']]))
            yield 'applicability_unclear', entries
    elif answer.keys() == {'disclosure_ids'}:
        yield 'unspecified', _entries('disclosure', answer['disclosure_ids'])
    elif answer.keys() == {'conflict_ids'}:
        yield 'conflict', _entries('source_term', answer['conflict_ids'])
    elif answer.keys() == {'clarification_ids'}:
        yield 'clarification_required', _entries('applicability', answer['clarification_ids'])
    elif answer.keys() == {'gap'} and answer['gap'] is True:
        yield 'evidence_gap', []
    else:
        raise ValueError('Expected one answer per ask.')


def _proposal_spans(proposal, question):
    """Resolve references against the original question, never model-transcribed text."""
    words = _words(question)
    asks = proposal['parts']
    whole = isinstance(asks, dict)
    eligibility = None
    if whole:
        monetary = bool(answer_parts.amounts(question))
        le.keys(asks, {'whole', 'eligibility'} if monetary else {'whole'}, 'whole request')
        if monetary:
            eligibility = asks['eligibility']
            if eligibility not in ('met', 'not_met', 'unknown'):
                raise ValueError('Invalid eligibility state.')
        asks = [dict(last_word=len(words), answer=asks['whole'])]
    elif not isinstance(asks, list) or len(asks) < 2:
        raise ValueError('Expected at least two separate requests.')
    resolved = []
    prior = 0
    for index, ask in enumerate(asks, 1):
        le.keys(ask, {'last_word', 'answer'}, 'ask')
        first, last = prior + 1, ask['last_word']
        if type(last) is not int or not first <= last <= len(words):
            raise ValueError('Invalid or overlapping question range.')
        prior = last
        if not isinstance(ask['answer'], dict):
            raise ValueError('Expected an answer object.')
        answer = ask['answer'].copy()
        deps = [] if whole else answer.pop('depends_on', None)
        for group, (outcome, entries) in enumerate(_answer_groups(answer)):
            part = dict(id=f'p{index}' + ('u' if group else ''),
                        start=words[first - 1].start(), end=words[last - 1].end(),
                        outcome=outcome,
                        entries=[dict(entry, id=f'e{i}') for i, entry in enumerate(entries, 1)])
            if eligibility and outcome == 'supported':
                part['eligibility'] = eligibility
            if outcome not in answer_parts.INDEPENDENT:
                if not isinstance(deps, list):
                    raise ValueError('Missing prerequisites.')
                part['depends_on'] = []
                for dep in deps:
                    le.keys(dep, {'request', 'state'}, 'prerequisite')
                    n = dep['request']
                    if type(n) is not int or not 1 <= n <= len(asks) or n == index:
                        raise ValueError('Invalid prerequisite ask.')
                    part['depends_on'].append(dict(id=f'p{n}', state=dep['state']))
            resolved.append(part)
    if prior != len(words):
        raise ValueError('Incomplete question range.')
    return {'parts': resolved}


class LunaAdapter:
    """Use caller-supplied instructions so pilot prompts can be frozen separately."""

    def __init__(self, *, propose_instructions: str, public_transcript: bool = False):
        if not isinstance(propose_instructions, str) or not propose_instructions.strip():
            raise ValueError('Supply Luna instructions.')
        self._instructions = propose_instructions
        self._public = public_transcript
        self._input_bytes = 224 * 1024 if self._public else _INPUT_BYTES

    def metadata(self, stage: str) -> dict:
        if stage != 'propose':
            raise ValueError('Unknown Luna stage.')
        return {'adapter': 'luna-33-public-transcript-1' if self._public else 'openai-responses-luna-33', 'model': _MODEL,
                'sampling': {'reasoning_effort': _REASONING, 'max_output_tokens': _OUTPUT_TOKENS,
                             'max_request_bytes': self._input_bytes, 'store': False}}

    def render(self, stage: str, payload: bytes) -> str:
        packet = le.decode_json(payload)
        if self._public:
            if {p['source_sha256'] for p in packet['passages']} != {public_policy.TEXT_SHA}:
                raise ValueError('The public adapter requires the approved transcript alone.')
            public_policy.verify_passages(packet['passages'])
        sources = {}
        passages = []
        for passage in packet['passages']:
            source = sources.setdefault(passage['source_sha256'], len(sources) + 1)
            passages.append({
                'id': passage['id'], 'source': source, 'section': passage['section'],
                'text': passage['text'], 'ranked_hit': passage['ranked_hit'],
            })
        restricted = packet['disclosure_only_ids']
        model_input = {'question': packet['question'], 'passages': passages,
                       'disclosure_only_ids': restricted, 'source_numbers': list(sources.values())}
        # Use the same literal parser as validation. Repeated amounts in distinct
        # passages still need the citation for the specific governing rule.
        model_input['amount_references'] = {
            p['id']: values for p in passages
            if p['id'] not in restricted and (values := answer_parts.amounts(p['text']))
        }
        if stage != 'propose':
            raise ValueError('Unknown Luna stage.')
        question = packet['question']
        daily = answer_parts.daily_amounts(question)
        amounts = list(dict.fromkeys(answer_parts.amounts(question)))
        repeated = answer_parts.repeated_rate(question)
        words = _words(question)
        schema = _proposal_schema(passages, daily, restricted, amounts, repeated, len(words))
        model_input['numbered_words'] = [f'{i} {word.group()}' for i, word in enumerate(words, 1)]
        instructions = self._instructions
        if amounts:
            instructions += (
                ' For whole, set eligibility to not_met for an excluded expense, met if established, '
                'otherwise unknown. State denials directly and omit any payment calculation on denial.')
        if repeated:
            instructions += (
                ' For repeated room charges keep the rate, duration and comparison in ONE request. '
                'Use one room_limit_id claim per relevant daily cap including conditional caps. '
                'Code calculates each hypothetical room excess. If applicability could change the '
                'result, put ALL room_limit_id claims in scoped_claims and pair each uncertain '
                'term with its condition in alternatives. Explain the rule for other expenses if '
                'relevant. Do not combine charges or write any computed amounts.')
        elif daily:
            instructions += (
                ' For an applied daily rate, use common_excess with ALL relevant cap_ids if every '
                'cap yields the same excess. This is a supported answer even if timing is unknown. '
                'Cite the timing rule separately if asked about the other document. If results differ '
                'and applicability is unresolved use alternatives, with room_excess for the established '
                'rule only. For one daily excess use room_excess with cap literal including currency '
                'without units and citation_id. Never write calculated amounts in prose.')
        if len(amounts) >= 2 and not repeated:
            instructions += (
                ' Identify what each amount represents first. Use aggregate_split ONLY for a prior '
                'insurer payment and a separate new bill against a period limit. Keep those together, '
                'select prior_paid, bill, limit_id and rule_ids for cost sharing. Never treat a '
                'component of a bill or customer spending as prior_paid. For itemized costs give '
                'each known component and its rule as a separate standalone_fact. State the known '
                'minimum if supported and what could raise it. Leave any unverified balance uncalculated.')
        request = {
            'model': _MODEL, 'instructions': instructions,
            'input': [{'role': 'user', 'content': json.dumps(model_input, separators=(',', ':'))}],
            'store': False, 'truncation': 'disabled', 'tools': [],
            'reasoning': {'effort': _REASONING}, 'max_output_tokens': _OUTPUT_TOKENS,
            'text': {'format': {'type': 'json_schema', 'name': f'policy_{stage}',
                                'strict': True, 'schema': schema}},
        }
        # Select citations after the short finding so every stated condition can be attributed.
        return json.dumps(request, separators=(',', ':'))

    def fits(self, stage: str, prompt: str) -> bool:
        # Conservative cap on the whole serialized request, including the
        # instructions and schema, well inside Luna's context window.
        return len(prompt.encode('utf-8')) <= self._input_bytes

    def invoke(self, stage: str, prompt: str) -> dict:
        if stage != 'propose':
            raise ValueError('Unknown Luna stage.')
        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise RuntimeError('Configure OPENAI_API_KEY locally before calling Luna.')
        if not self.fits(stage, prompt):
            raise ValueError('Luna request exceeds the pilot limit.')
        if self._public:
            public_policy.source(public_policy.SOURCE)
        connection = http.client.HTTPSConnection('api.openai.com', timeout=90 if self._public else 30)
        try:
            connection.request('POST', '/v1/responses', prompt.encode('utf-8'), headers={
                'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json',
            })
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f'Luna API returned HTTP {response.status}.')
            raw = response.read(_RESPONSE_BYTES + 1)
        finally:
            connection.close()
        if len(raw) > _RESPONSE_BYTES:
            raise RuntimeError('Luna response exceeds the pilot limit.')

        result = le.decode_json(raw)
        if (result.get('model') == _MODEL and result.get('status') == 'incomplete'
                and (result.get('incomplete_details') or {}).get('reason') == 'max_output_tokens'):
            raise ModelOutputLimit('Luna reached its output token limit.')
        if result.get('status') != 'completed' or result.get('model') != _MODEL:
            raise RuntimeError('Luna did not complete the expected request.')
        message, = [item for item in result['output'] if item['type'] != 'reasoning']
        if message['type'] != 'message' or message['role'] != 'assistant' or message['status'] != 'completed':
            raise RuntimeError('Luna did not return a completed answer message.')
        content, = message['content']
        if content['type'] != 'output_text':
            raise RuntimeError('Luna did not return structured answer text.')
        try:
            parsed = le.decode_json(content['text'].encode('utf-8'))
            le.keys(parsed, {'parts'}, 'Luna structured response')
            request = le.decode_json(prompt.encode('utf-8'))
            model_input = le.decode_json(request['input'][0]['content'].encode('utf-8'))
            return _proposal_spans(parsed, model_input['question'])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise InvalidModelOutput('Unsupported Luna answer format.') from exc
