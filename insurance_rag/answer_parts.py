"""Validate and resolve the per-part answer contract before rendering."""

from graphlib import TopologicalSorter
import re

from . import learning_embeddings as le


INDEPENDENT = {'unspecified', 'evidence_gap', 'clarification_required'}
ROLES = {
    'supported': {'support'},
    'limited': {'support'},
    'unspecified': {'disclosure'},
    'evidence_gap': set(),
    'applicability_unclear': {'source_term', 'applicability'},
    'conflict': {'source_term'},
    'clarification_required': {'applicability'},
}
LABELS = {
    'supported': 'Supported by the policy',
    'limited': 'The evidence is incomplete. These findings do not establish a full answer.',
    'unspecified': 'Policy disclosure: this detail is not specified.',
    'evidence_gap': 'No answer was found in the attached documents. This does not mean the policy covers or excludes it.',
    'applicability_unclear': 'The documents do not establish which terms apply.',
    'conflict': 'The attached documents disagree. No combined conclusion is available.',
    'clarification_required': 'Restate this part with the detail needed to apply the cited condition.',
    'withheld': 'This part could not be established from the available information.',
}
_CLAIM_MARKER = re.compile(r'\[c[0-9]+\]', re.I | re.ASCII)
_ID = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,31}', re.ASCII)
_DAILY = re.compile(
    r'(?<!\w)((?:INR|Rs\.?|₹)\s*((?:[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,12})))(?:\s*(?:per\s+day|a\s+day)|\s*/day)\b',
    re.IGNORECASE,
)


def _list(value):
    if not isinstance(value, list):
        raise ValueError('Expected a list.')
    return value


def _ids(values, allowed=None):
    values = _list(values)
    if any(not isinstance(value, str) or not _ID.fullmatch(value) for value in values):
        raise ValueError('Invalid ID.')
    found = set(values)
    if len(found) != len(values) or (allowed is not None and not found <= set(allowed)):
        raise ValueError('Duplicate or unknown ID.')
    return found


def _keyed(rows, expected=None):
    rows = _list(rows)
    if any(not isinstance(row, dict) or 'id' not in row for row in rows):
        raise ValueError('Missing ID.')
    ids = _ids([row['id'] for row in rows], expected)
    if expected is not None and ids != set(expected):
        raise ValueError('Missing ID.')
    return {row['id']: row for row in rows}


def _sources(entries, citations):
    return {citations[key]['source_sha256'] for entry in entries for key in entry['citation_ids']}


def _shape(outcome, entries, citations):
    if {entry['role'] for entry in entries} != ROLES[outcome]:
        return False
    if outcome in ('applicability_unclear', 'conflict') and any(
        len(_sources([entry], citations)) != 1 for entry in entries if entry['role'] == 'source_term'
    ):
        return False
    if outcome == 'applicability_unclear':
        # Each consecutive pair retains the draft's term-to-condition binding.
        return [e['role'] for e in entries] == ['source_term', 'applicability'] * (len(entries) // 2)
    return outcome != 'conflict' or len(_sources(entries, citations)) >= 2


def validate_proposal(proposal, question, citations):
    le.keys(proposal, {'parts'}, 'answer proposal')
    parts = _keyed(proposal['parts'])
    if not parts:
        raise ValueError('Expected at least one question part.')
    prior = None
    shared = False
    edges = {}
    for part_id, part in parts.items():
        fields = {'id', 'start', 'end', 'outcome', 'entries'}
        if 'eligibility' in part:
            if (part.get('outcome') != 'supported'
                    or part['eligibility'] not in ('met', 'not_met', 'unknown')):
                raise ValueError('Invalid calculation eligibility.')
            fields.add('eligibility')
        if part.get('outcome') not in INDEPENDENT:
            fields.add('depends_on')
        le.keys(part, fields, 'question part')
        start, end, outcome = part['start'], part['end'], part['outcome']
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(question)
                or not question[start:end].strip() or outcome not in ROLES):
            raise ValueError('Invalid part span or outcome.')
        entries = _keyed(part['entries'])
        for entry in entries.values():
            fields = {'id', 'role', 'citation_ids', 'text', 'calculation'}
            if 'standalone' in entry:
                if (entry['standalone'] is not True or entry.get('role') != 'support'
                        or entry.get('calculation') is not None):
                    raise ValueError('Only cited prose can be an independent finding.')
                fields.add('standalone')
            le.keys(entry, fields, 'answer entry')
            if not _ids(entry['citation_ids'], citations):
                raise ValueError('Entry requires a citation.')
            role, text, calculation = entry['role'], entry['text'], entry['calculation']
            if not isinstance(text, str):
                raise ValueError('Expected entry text.')
            if calculation is not None:
                if outcome != 'supported' or role != 'support' or text or not isinstance(calculation, dict):
                    raise ValueError('Invalid calculation entry.')
                keys = set(calculation)
                if keys == {'room_limit_id'}:
                    if entry['citation_ids'] != [calculation['room_limit_id']]:
                        raise ValueError('Expected the cited daily limit.')
                elif keys == {'amount', 'cap'}:
                    if len(entry['citation_ids']) != 1:
                        raise ValueError('Expected one applicable limit.')
                elif keys not in ({'prior_paid', 'bill', 'limit_id'}, {'amount'}):
                    raise ValueError('Unknown calculation.')
                if any(not isinstance(v, str) or not 0 < len(v) <= 32 for v in calculation.values()):
                    raise ValueError('Invalid calculation operand.')
            elif role == 'support':
                if not text.strip() or len(text) > 1000 or not text.isprintable() or _CLAIM_MARKER.search(text):
                    raise ValueError('Invalid claim text.')
            elif text:
                raise ValueError('Evidence excerpts must come from the local citations.')
        if not _shape(outcome, part['entries'], citations):
            raise ValueError('Invalid citation roles for the part outcome.')
        if prior is not None and start < prior['end']:
            if (shared or (start, end) != (prior['start'], prior['end'])
                    or {outcome, prior['outcome']} != {'supported', 'applicability_unclear'}):
                raise ValueError('Invalid overlapping question parts.')
            supported = part if outcome == 'supported' else prior
            if any(len(_sources([entry], citations)) != 1 for entry in supported['entries']):
                raise ValueError('A shared question part needs source-scoped claims.')
            shared = True
        else:
            if question[prior['end'] if prior else 0:start].strip():
                raise ValueError('Skipped question text.')
            shared = False
        deps = _keyed(part.get('depends_on', []))
        edges[part_id] = _ids(list(deps), parts)
        for key, dep in deps.items():
            le.keys(dep, {'id', 'state'}, 'prerequisite')
            if dep['state'] not in ('met', 'not_met', 'unknown') or (
                    parts[key]['start'], parts[key]['end']) == (start, end):
                raise ValueError('Invalid prerequisite.')
        prior = part
    if question[prior['end']:].strip():
        raise ValueError('Incomplete question.')
    tuple(TopologicalSorter(edges).static_order())
    return parts


def daily_amounts(question):
    """The adapter offers arithmetic only for an explicit daily amount."""
    return list(dict.fromkeys(match[1] for match in _DAILY.finditer(question)))


_MONEY = re.compile(
    r'(?<!\w)(?:INR|Rs\.?|₹)\s*([0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}|[0-9]{1,12})'
    r'(?!\w|[.,][0-9])', re.I,
)


def amounts(text):
    return [m[0] for m in _MONEY.finditer(text)]


def _value(literal):
    return int(_MONEY.fullmatch(literal)[1].replace(',', ''))


def daily_caps(text):
    """Bind daily units on either side of the amount, never to a whole document."""
    return [m[0] for m in _MONEY.finditer(text)
            if re.match(r'\s*(?:per\s+day|a\s+day|/day|daily)\b', text[m.end():], re.I)
            or re.search(r'\bdaily\b[^.;:!?\d]{0,50}:?\s*$', text[:m.start()], re.I)]


_RATE_UNIT = re.compile(r'\s*(?:per\s+|a\s+|each\s+|/\s*)(day|night)\b', re.I)
_SMALL = ('zero one two three four five six seven eight nine ten eleven twelve thirteen '
          'fourteen fifteen sixteen seventeen eighteen nineteen').split()
_TENS = 'twenty thirty forty fifty sixty seventy eighty ninety'.split()
_NUMBER = r'(?:[0-9]+|' + '|'.join(_SMALL + _TENS) + r')'
_DURATION = re.compile(r'\b(' + _NUMBER + r'(?:[ -](?:' + '|'.join(_SMALL[1:10]) +
                       r'))?)[ -]+(day|night)s?\b', re.I)
_UNCERTAIN = re.compile(r'(?:\b(?:about|around|roughly|approximately|nearly|over|under|to|or|between|'
                        r'at least|at most|up to|more than|less than|(?:hundred|thousand)(?: and)?|'
                        + _NUMBER + r')|[~<>/\d–—-]|\d[.,])\s*$', re.I)


def _rates(question):
    for amount in _MONEY.finditer(question):
        unit = _RATE_UNIT.match(question, amount.end())
        if unit:
            yield amount, unit[1].lower()


def repeated_rate(question):
    return any(unit == 'night' or _DURATION.search(question) for _, unit in _rates(question))


def _charge(ask):
    rates, counts = list(_rates(ask)), list(_DURATION.finditer(ask))
    if len(rates) != 1 or len(counts) != 1:
        return None
    (rate, unit), duration = rates[0], counts[0]
    if (unit != duration[2].lower() or _UNCERTAIN.search(ask[:duration.start()])
            or any(m.start() <= duration.start() < m.end() for m in _MONEY.finditer(ask))
            or _UNCERTAIN.search(ask[:rate.start()])):
        return None
    words = duration[1].lower().replace('-', ' ').split()
    first = words[0]
    if first in _TENS:
        count = (_TENS.index(first) + 2) * 10 + (_SMALL.index(words[1]) if len(words) == 2 else 0)
    elif len(words) > 1 or len(first) > 12:
        return None
    else:
        count = int(first) if first.isdigit() else _SMALL.index(first)
    if count and _value(rate[0]):
        return dict(amount=_value(rate[0]), count=count, unit=unit)
    return None


def _illustrate(entries, ask, citations, caveat):
    """Resolve the selected limits together, including the conditional terms."""
    selected = [e for e in entries if 'room_limit_id' in (e['calculation'] or {})]
    ids = [e['citation_ids'][0] for e in selected]
    charge = _charge(ask)
    terms = {e['citation_ids'][0] for e in caveat if e['role'] == 'source_term'}
    caps = {k: daily_caps(citations[k]['text']) for e in entries + caveat for k in e['citation_ids']}
    limits = {k for k in caps if caps[k]}
    unresolved = _sources(caveat, citations)
    if (not charge or set(ids) != limits or len(ids) != len(limits)
            or any(len(caps[k]) != 1 for k in ids)
            or any(citations[k]['source_sha256'] in unresolved and k not in terms for k in ids)
            or (terms and not terms <= set(ids))):
        return None
    results = []
    for k in ids:
        cap = _value(caps[k][0])
        excess = max(charge['amount'] - cap, 0)
        results.append(dict(charge, cap=cap, excess=excess, total=excess*charge['count']))
    if not caveat and len({r['total'] for r in results}) > 1:
        return None
    return [dict(e, calculation=r) for e, r in zip(selected, results)]


def _resolve_calculation(entry, part, unresolved_sources, question, citations):
    op = entry['calculation']
    hits = [citations[k] for k in entry['citation_ids']]
    if any(hit['source_sha256'] in unresolved_sources for hit in hits):
        return None
    ask = question[part['start']:part['end']]
    if 'limit_id' in op:
        prior, bill = op['prior_paid'], op['bill']
        bound = amounts(ask)
        if (prior == bill or bound.count(prior) != 1 or bound.count(bill) != 1
                or op['limit_id'] not in entry['citation_ids']):
            return None
        source = citations[op['limit_id']]['text']
        limits = [v for v in amounts(source) if v not in daily_caps(source)]
        if len(limits) != 1:
            return None
        limit, paid, charge = map(_value, (limits[0], prior, bill))
        if paid > limit:
            return None
        remaining = limit - paid
        payable = min(remaining, charge)
        return dict(entry, calculation=dict(limit=limit, prior_paid=paid, bill=charge,
                    remaining=remaining, payable=payable, share=charge-payable, limit_id=op['limit_id']))

    if op['amount'] not in daily_amounts(ask):
        return None
    amount = _value(op['amount'])
    caps = [daily_caps(h['text']) for h in hits]
    if any(len(items) != 1 for items in caps):
        return None
    if 'cap' in op:
        if op['cap'] != caps[0][0]:
            return None
        cap = _value(op['cap'])
        return dict(entry, calculation=dict(amount=amount, cap=cap, excess=max(amount-cap, 0)))
    result = _common_excess(amount, caps)
    return dict(entry, calculation=result) if result is not None else None


def _common_excess(amount, caps):
    limits = [_value(items[0]) for items in caps]
    excesses = {max(amount-cap, 0) for cap in limits}
    if len(limits) < 2 or len(excesses) != 1:
        return None
    return dict(amount=amount, caps=limits, excess=excesses.pop())


def calculation_previews(parts, question, citations):
    """Resolve structured arithmetic before rendering any part."""
    unresolved = {}
    for part in parts:
        if part['outcome'] == 'applicability_unclear':
            unresolved[part['start'], part['end']] = _sources(part['entries'], citations)

    previews = {}
    for part in parts:
        scope = unresolved.get((part['start'], part['end']), set())
        for entry in part['entries']:
            if entry['calculation'] is not None and 'room_limit_id' not in entry['calculation']:
                previews[part['id'], entry['id']] = _resolve_calculation(entry, part, scope, question, citations)
    return previews


def calculation_text(calculation, source):
    if 'total' in calculation:
        c = calculation
        billing = 'one billing day per night, ' if c['unit'] == 'night' else ''
        return (
            f"If {source} applies, assuming {billing}an eligible stay and enough remaining cover, "
            f"the room charge is INR {c['amount']:,} per {c['unit']} against a daily limit of "
            f"INR {c['cap']:,}. Your room excess alone is INR {c['excess']:,} × {c['count']} "
            f"= INR {c['total']:,}."
        )
    if 'payable' in calculation:
        c = calculation
        return (
            f"Assuming the insurer already paid INR {c['prior_paid']:,} in the same policy period, "
            f"INR {c['remaining']:,} remains of the INR {c['limit']:,} limit. "
            f"If the INR {c['bill']:,} bill is fully eligible, the insurer pays INR {c['payable']:,} "
            f"and you pay INR {c['share']:,}. That leaves INR {c['remaining']-c['payable']:,} of this limit. "
            "The insurer may pay less if some costs are ineligible."
        )
    if 'caps' in calculation:
        limits = ', '.join(f'INR {cap:,}' for cap in calculation['caps'])
        return (
            f"At INR {calculation['amount']:,} per day, the excess is INR {calculation['excess']:,} "
            f"under every cited daily limit ({limits}). Which limit applies makes no difference here. "
            "Payment still requires an eligible stay and enough remaining cover."
        )
    return (
        f"Calculated under {source} for an otherwise covered stay. "
        f"The room costs INR {calculation['amount']:,} per day. The limit is INR {calculation['cap']:,} per day. "
        f"Room charges above the limit are INR {calculation['excess']:,} per day."
    )


def _bound_prose(entry, given, citations):
    """Free text may repeat amounts, but cannot introduce a computed rupee figure."""
    cited = {_value(v) for k in entry['citation_ids'] for v in amounts(citations[k]['text'])}
    return all(_value(v) in given | cited for v in amounts(entry['text']))


def _independent_facts(original, entries, ask, citations):
    """Never rescue one side of a comparison or drop distinct valid evidence."""
    if daily_amounts(ask) or repeated_rate(ask) or len(_sources(original, citations)) != 1:
        return []
    if any(e['calculation'] and 'limit_id' not in e['calculation'] for e in original):
        return []
    given = {_value(v) for v in amounts(ask)}
    valid = [e for e in entries if e is not None and _bound_prose(e, given, citations)]
    facts = [e for e in valid if e.get('standalone')]
    retained = {k for e in facts for k in e['citation_ids']}
    if any(k not in retained for e in valid for k in e['citation_ids']):
        return []
    return facts


def _check_amounts(entries, ask, citations, scoped):
    given = {_value(v) for v in amounts(ask)}
    limits = {}
    compared = set()
    for entry in entries:
        ids = entry['citation_ids']
        if not _bound_prose(entry, given, citations):
            return False
        for key in ids:
            caps = daily_caps(citations[key]['text'])
            if caps:
                limits[key] = caps
        if entry['calculation'] and 'caps' in entry['calculation']:
            compared.update(ids)
    daily = daily_amounts(ask)
    if scoped or not daily or len(limits) < 2:
        return True
    if compared:
        return set(limits) == compared
    # A direct comparison may arrive as prose. Derive the same calculation
    # from its cited terms without asking the model to repeat the numbers.
    if len(daily) != 1 or any(len(v) != 1 for v in limits.values()):
        return False
    result = _common_excess(_value(daily[0]), list(limits.values()))
    if result is None:
        return False
    identifier = next(f'local{i}' for i in range(len(entries)+1)
                      if all(e['id'] != f'local{i}' for e in entries))
    entries.insert(0, dict(id=identifier, role='support', text='', citation_ids=list(limits),
                           calculation=result))
    return True


def resolve_parts(parts, question, citations):
    edges = {key: [dep['id'] for dep in part.get('depends_on', [])] for key, part in parts.items()}
    previews = calculation_previews(parts.values(), question, citations)
    # A paired answer relies on displaying the corresponding caveat.
    # This is a presentation guard, never a factual prerequisite.
    caveats = {(p['start'], p['end']): key for key, p in parts.items()
               if p['outcome'] == 'applicability_unclear'}
    order = TopologicalSorter(edges)
    for key, part in parts.items():
        caveat = caveats.get((part['start'], part['end']))
        if caveat and caveat != key:
            order.add(key, caveat)
    resolved = {}
    for key in order.static_order():
        part = parts[key]
        reason = None
        denied = part.get('eligibility') == 'not_met'
        entries = [previews.get((key, e['id']), e) for e in part['entries']
                   if not (denied and e['calculation'])]
        paired = (part['start'], part['end']) in caveats
        ask = question[part['start']:part['end']]
        outcome = part['outcome']
        caveat = caveats.get((part['start'], part['end']))
        repeated = any(e and 'room_limit_id' in (e['calculation'] or {}) for e in entries)
        incomplete = False
        removed = 0
        if any(e is None for e in entries) or (
                outcome in ('supported', 'limited') and (not entries or not _check_amounts(
                    entries, ask, citations, paired or denied or repeated or outcome == 'limited'))):
            # Use the original part for source isolation, including failed operands.
            facts = []
            if not paired and not repeated:
                facts = _independent_facts(part['entries'], entries, ask, citations)
            if facts:
                removed = len(part['entries']) - len(facts)
                outcome, incomplete, entries = 'limited', True, facts
            else:
                reason = 'invalid_calculation'
        elif repeated:
            conditions = resolved[caveat]['entries'] if caveat else []
            figures = _illustrate(entries, ask, citations, conditions)
            if any(e['calculation'] and 'room_limit_id' not in e['calculation'] for e in entries):
                reason = 'invalid_calculation'
            elif figures is None:
                outcome, incomplete = 'limited', True
                entries = [dict(e, calculation=None, text='See the cited term for the room charge.')
                           if e['calculation'] else e for e in entries]
            else:
                entries = figures + [e for e in entries if not e['calculation']]
        if not reason and caveat and caveat != key and resolved[caveat]['outcome'] == 'withheld':
            reason = 'condition_missing'
        dependencies = part.get('depends_on', [])
        for dep in dependencies:
            other = resolved[dep['id']]
            if (dep['state'] != 'met' or other['outcome'] != 'supported'
                    or (other['start'], other['end']) in caveats):
                reason = 'prerequisite_failed'
        delivered = [] if reason else [{k: v for k, v in entry.items() if k != 'standalone'}
                                       for entry in entries]
        result = dict(id=key, start=part['start'], end=part['end'], depends_on=dependencies,
                      outcome='withheld' if reason else outcome, entries=delivered)
        if 'eligibility' in part:
            result['eligibility'] = part['eligibility']
        if incomplete and not reason:
            result['calculation_incomplete'] = True
            if removed:
                result.update(calculation_issue='amount_validation_failed', removed_entries=removed)
        if reason:
            result['withheld_reason'] = reason
        resolved[key] = result
    return [resolved[key] for key in parts]


def status_for(parts):
    outcomes = {part['outcome'] for part in parts}
    if 'limited' in outcomes:
        return 'partial_answer'
    delivered = {'supported', 'conflict'}
    if outcomes & delivered:
        if outcomes - delivered:
            return 'partial_answer'
        return 'disagreement' if 'conflict' in outcomes else 'answer'
    return 'clarification' if outcomes == {'clarification_required'} else 'gap'
