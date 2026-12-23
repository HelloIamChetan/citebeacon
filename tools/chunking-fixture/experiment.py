"""Local fictional retrieval experiment. No production loader or model imports."""
import argparse
from collections import Counter
from itertools import combinations, groupby
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'test-results' / 'chunking-retrieval'
SOURCE = Path(__file__).resolve()
TOKEN = re.compile(r'\w+|[^\w\s]', re.UNICODE)
STRATEGIES = {'structural': {'limit': 22}, 'windows': {'width': 12, 'stride': 8}}
RANKING = {'lexical': 'bm25(k1=1.2,b=0.75)', 'vector': 'term-count cosine', 'rrf_k': 60}
TOKENIZER = f'python-{sys.version.split()[0]}:unicode-word-punctuation-v1'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


PRODUCER = digest(SOURCE.read_bytes())


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def producer():
    require(digest(SOURCE.read_bytes()) == PRODUCER, 'Producer changed during execution')
    return PRODUCER


def scope(span):
    return tuple(span[k] for k in ('document', 'edition', 'role', 'variant', 'minimum', 'maximum', 'options'))


def applies(span, query):
    return ((span['document'], span['edition'], span['role']) ==
            (query['document'], query['edition'], query['role'])
            and span['variant'] in ('all', query['variant'])
            and span['minimum'] <= query['amount'] <= span['maximum']
            and set(span['options']) <= set(query['options']))


def token_ranges(span):
    return [(span['id'], m.start(), m.end()) for m in TOKEN.finditer(span['text'])]


def admit():
    raw = (HERE / 'fixtures.json').read_bytes()
    approval = (HERE / 'admission.json').read_bytes()
    manifest, fixture = json.loads(approval), json.loads(raw)
    require(manifest['purpose'] == 'fictional-fixtures-only' and
            manifest['snapshot_sha256'] == digest(raw), 'Fictional fixture admission mismatch')
    spans = {s['id']: s for s in fixture['spans']}
    require(len(spans) == len(fixture['spans']), 'Duplicate source span')
    require(manifest['members'] == {s: digest(encode(row)) for s, row in spans.items()},
            'Invalid fictional span membership')
    for sid, span in spans.items():
        require(re.fullmatch(r'[a-z0-9-]+', sid) and span['page'] >= 1 and token_ranges(span)
                and span['variant'] in ('all', 'gold', 'silver') and span['edition']
                and span['document'] and span['role'] in ('wording', 'cis')
                and 0 <= span['minimum'] <= span['maximum']
                and isinstance(span['options'], list) and all(isinstance(o, str) for o in span['options'])
                and span['type'] in ('clause', 'row', 'item', 'context') and span['parent']
                and span['scope_provenance'], f'Invalid source locator or scope: {sid}')
        for link in span['links']:
            target = spans.get(link['target'])
            require(link['source'] == sid and link['support'] == sid and link['verified_by']
                    and link['variant'] in ('all', 'gold', 'silver')
                    and link['type'] in ('qualification', 'definition', 'table context', 'lead-in')
                    and isinstance(link['required'], bool)
                    and (target is None or (target['document'], target['edition'], target['role']) ==
                         (span['document'], span['edition'], span['role'])),
                    f'Invalid verified association: {sid}')
    queries = fixture['questions']
    require(len({q['id'] for q in queries}) == len(queries), 'Duplicate question ID')
    for q in queries:
        require(bool(q['gold']) != bool(q.get('gap')), f'Invalid expectation: {q["id"]}')
        for sid, start, end in q['gold']:
            require(sid in spans and applies(spans[sid], q)
                    and 0 <= start < end <= len(spans[sid]['text']),
                    f'Invalid minimum evidence range: {q["id"]}')
    return spans, queries, digest(raw), digest(approval)


def make_passages(spans, recipe):
    name, settings = recipe['strategy'], recipe['settings']
    passages, unindexable = [], []
    for _, block in groupby(spans.values(), key=scope):
        group = list(block)
        if name == 'structural':
            pieces = []
            for span in group:
                refs = token_ranges(span)
                if len(refs) <= settings['limit']:
                    pieces.append(refs)
                elif span['type'] == 'clause':
                    for sentence in re.finditer(r'[^.!?]+[.!?]?', span['text']):
                        part = [ref for ref in refs if sentence.start() <= ref[1] < sentence.end()]
                        if len(part) <= settings['limit']:
                            pieces.append(part)
                        else:
                            unindexable.append({'span': span['id'], 'start': part[0][1],
                                                'end': part[-1][2]})
                else:
                    unindexable.append({'span': span['id'], 'start': refs[0][1],
                                        'end': refs[-1][2]})
            passages.extend(pieces)
        else:
            words = [ref for s in group for ref in token_ranges(s)]
            for start in range(0, len(words), settings['stride']):
                passages.append(words[start:start + settings['width']])
                if start + settings['width'] >= len(words):
                    break
    verified = {}
    for refs in passages:
        if not refs:
            continue
        require(len({encode(scope(spans[s])) for s, _, _ in refs}) == 1,
                'Passage crosses applicability blocks')
        require(all(ref in token_ranges(spans[ref[0]]) for ref in refs),
                'Passage has an unverified source range')
        types = sorted({spans[s]['type'] for s, _, _ in refs})
        pid = digest(encode([recipe['snapshot'], name, settings, types, refs]))
        verified[pid] = refs
    return {'passages': verified, 'unindexable': unindexable}


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_new(path, payload):
    with path.open('xb') as file:
        file.write(payload)
        file.flush()
        os.fsync(file.fileno())


def build_identity(strategy, spans, snapshot, admission):
    return {'schema': 1, 'snapshot': snapshot, 'admission': admission, 'strategy': strategy,
            'strategy_version': 1, 'settings': STRATEGIES[strategy],
            'links': digest(encode({s: row['links'] for s, row in spans.items()})),
            'ranking': RANKING, 'index_tokenizer': TOKENIZER, 'producer': producer()}


def build_path(bid):
    require(re.fullmatch(r'[0-9a-f]{64}', bid), 'Expected a SHA-256 build ID')
    path = ROOT / 'builds' / bid
    require(path.resolve() == path, 'Fixture build path must stay in its own store')
    return path


def read_member(path):
    require(path.resolve() == path, f'Invalid fixture member path: {path.name}')
    return path.read_bytes()


def open_build(bid, spans, snapshot, admission):
    path = build_path(bid)
    try:
        registry = json.loads(read_member(path / 'registry.json'))
        require(re.fullmatch(r'[0-9a-f]{32}', registry['attempt']), 'Invalid registry attempt ID')
        attempt = path / 'attempts' / registry['attempt']
        require(attempt == attempt.resolve(), 'Invalid registered attempt path')
        raw = read_member(attempt / 'manifest.json')
        require(digest(raw) == registry['manifest'], 'Registered manifest digest mismatch')
        manifest = json.loads(raw)
        recipe = manifest['recipe']
        require(digest(encode(recipe)) == bid and recipe ==
                build_identity(recipe['strategy'], spans, snapshot, admission),
                'Stale or mismatched fixture build identity')
        index = read_member(attempt / 'index.json')
        require(digest(index) == manifest['index'], 'Registered index digest mismatch')
        stored = json.loads(index)
        passages = {pid: [tuple(ref) for ref in refs] for pid, refs in stored['passages'].items()}
        return passages, {'id': bid, 'manifest': digest(raw), 'index_bytes': len(index),
                          'unindexable': stored['unindexable']}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f'Fixture build {bid} refused: {exc}. Verify admission and code identity. '
                         'If the registered entry is damaged, use owner-authorized quarantine.') from exc


def build(strategy, spans, snapshot, admission):
    recipe = build_identity(strategy, spans, snapshot, admission)
    bid = digest(encode(recipe))
    path = build_path(bid)
    entry = path / 'registry.json'
    if not os.path.lexists(entry):
        attempts = path / 'attempts'
        require(attempts.resolve() == attempts, 'Invalid attempt store')
        attempts.mkdir(parents=True, exist_ok=True)
        attempt = attempts / uuid4().hex
        attempt.mkdir()
        index = encode(make_passages(spans, recipe))
        write_new(attempt / 'index.json', index)
        manifest = encode({'recipe': recipe, 'index': digest(index)})
        write_new(attempt / 'manifest.json', manifest)
        for directory in (attempt, attempts, path, path.parent, ROOT):
            fsync_dir(directory)
        producer()
        temporary = path / f'registry-{attempt.name}.json'
        write_new(temporary, encode({'attempt': attempt.name, 'manifest': digest(manifest)}))
        try:
            os.link(temporary, entry)
        except FileExistsError:
            pass
        fsync_dir(path)
    return open_build(bid, spans, snapshot, admission)


def rank(passages, spans, query):
    counts = {}
    for pid, refs in passages.items():
        if all(applies(spans[s], query) for s, _, _ in refs):
            terms = [spans[s]['text'][a:b] for s, a, b in refs]
            for sid in dict.fromkeys(s for s, _, _ in refs):
                span = spans[sid]
                terms.extend(TOKEN.findall(span.get('heading') or span['type']))
            counts[pid] = Counter(term.casefold() for term in terms)
    if not counts:
        return []
    wanted = Counter(TOKEN.findall(query['text'].casefold()))
    df = Counter(t for count in counts.values() for t in count)
    average = sum(sum(count.values()) for count in counts.values()) / len(counts)
    norm = math.sqrt(sum(n*n for n in wanted.values())) or 1
    lexical, vector = {}, {}
    for pid, count in counts.items():
        length = sum(count.values())
        lexical[pid] = sum(math.log1p((len(counts)-df[t]+0.5)/(df[t]+0.5))
                           * count[t]*2.2/(count[t]+1.2*(0.25+0.75*length/average))
                           for t in wanted)
        vector[pid] = sum(n*count[t] for t, n in wanted.items()) / (
            norm * math.sqrt(sum(n*n for n in count.values())))
    fused = Counter()
    for scores in (lexical, vector):
        for i, pid in enumerate(sorted(scores, key=lambda p: (-scores[p], p)), 1):
            if scores[pid] > 0:
                fused[pid] += 1 / (RANKING['rrf_k'] + i)
    return sorted(fused.items(), key=lambda p: (-p[1], p[0]))


def resolve(refs, spans, query):
    full = set(refs)
    pending = [(sid, False) for sid in dict.fromkeys(s for s, _, _ in refs)]
    optional, seen = set(), set()
    while pending:
        sid, include_full = pending.pop(0)
        if (sid, include_full) in seen:
            continue
        seen.add((sid, include_full))
        span = spans.get(sid)
        if span is None or not applies(span, query):
            return None, set(), {'reason': 'missing_or_ineligible_companion', 'target': sid}
        if include_full:
            full.update(token_ranges(span))
        siblings = [other for other in spans.values()
                    if span['type'] == 'clause' and other['parent'] == span['parent']
                    and scope(other)[:3] == scope(span)[:3] and applies(other, query)]
        # A long clause can be split inside a single admitted span as well.
        if len(siblings) > 1 or (span['type'] == 'clause' and
                                 len(token_ranges(span)) > STRATEGIES['structural']['limit']):
            pending.extend((s['id'], True) for s in siblings)
        for link in span['links']:
            if link['variant'] not in ('all', query['variant']):
                continue
            if link['required']:
                pending.append((link['target'], True))
            else:
                optional.add(link['target'])
    return full, optional, None


def payload(refs, spans):
    lines = []
    for sid, ranges in groupby(sorted(refs), key=lambda r: r[0]):
        span = spans[sid]
        header = f"{span['document']} {span['edition']} p{span['page']} {sid}:"
        lines.append(header + ' ' + ' '.join(span['text'][a:b] for _, a, b in ranges))
    return '\n'.join(lines)


def cost(refs, spans):
    return len(TOKEN.findall(payload(refs, spans)))


def required_refs(query, spans):
    return {ref for sid, start, end in query['gold'] for ref in token_ranges(spans[sid])
            if ref[1] < end and ref[2] > start}


def minimum_cost(passages, spans, query):
    gold = required_refs(query, spans)
    if not gold:
        return None
    groups = set()
    for refs in passages.values():
        group, _, _ = resolve(refs, spans, query)
        if group and group & gold:
            groups.add(frozenset(group))
    if not gold <= set().union(*groups):
        return None
    mandatory = {group for group in groups if
                 group & (gold - set().union(*(other for other in groups if other != group)))}
    base = set().union(*mandatory)
    choices = sorted((group for group in groups - mandatory if group & (gold - base)),
                     key=lambda group: sorted(group))
    require(len(choices) <= 20, 'Fixture exceeds exact preflight search limit')
    best = None
    for count in range(len(choices) + 1):
        for subset in combinations(choices, count):
            combined = base.union(*subset)
            if gold <= combined:
                size = cost(combined, spans)
                best = size if best is None else min(size, best)
    return best


def retrieve(passages, spans, query, budget, diagnostic=False):
    started = perf_counter_ns()
    delivered, groups, gaps, optional = set(), [], [], set()
    ranking = rank(passages, spans, query)
    for position, (pid, score) in enumerate(ranking, 1):
        refs = passages[pid]
        group, extras, failure = (set(refs), set(), None) if diagnostic else resolve(refs, spans, query)
        if not failure and cost(delivered | group, spans) > budget:
            failure = {'reason': 'delivery_budget'}
        record = {'id': pid, 'rank': position, 'score': score,
                  'ranges': sorted(group if group is not None else refs)}
        if failure:
            gaps.append(record | failure)
            if not diagnostic:
                break
            continue
        delivered.update(group)
        optional.update(extras)
        groups.append(record)
    for sid in sorted(optional):
        if sid not in spans or not applies(spans[sid], query):
            continue
        group, _, failure = resolve(token_ranges(spans[sid]), spans, query)
        if not failure and cost(delivered | group, spans) <= budget:
            delivered.update(group)
    if not groups and not gaps:
        gaps.append({'reason': 'no_eligible_match', 'id': None, 'rank': None, 'ranges': []})
    return {'id': query['id'], 'ranked': ranking, 'groups': groups, 'gaps': gaps,
            'ranges': sorted(delivered), 'tokens': cost(delivered, spans),
            'citations': [{'document': spans[s]['document'], 'edition': spans[s]['edition'],
                           'role': spans[s]['role'], 'source_sha256': digest(spans[s]['text'].encode()),
                           'page': spans[s]['page'], 'span': s, 'start': a, 'end': b,
                           'quote': spans[s]['text'][a:b]}
                          for s, a, b in sorted(delivered)],
            'latency_ns': perf_counter_ns() - started}


def classify(rows, queries, spans, preflight, budget, profile):
    by_id = {}
    unexpected = []
    expected = {q['id'] for q in queries}
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get('id'), str)
                or row['id'] not in expected):
            unexpected.append(row)
            continue
        by_id.setdefault(row['id'], []).append(row)
    outcomes = {}
    for query in queries:
        qid = query['id']
        matches = by_id.get(qid, [])
        try:
            require(len(matches) == 1, 'Missing or duplicate result')
            row = matches[0]
            delivered = set(map(tuple, row['ranges']))
            gold = required_refs(query, spans)
            gaps = row['gaps']
            require(isinstance(gaps, list) and all(isinstance(g, dict) and
                    {'reason', 'id', 'rank', 'ranges'} <= g.keys() for g in gaps),
                    'Malformed gaps')
            require(all((s, a, b) in token_ranges(spans[s]) for s, a, b in delivered),
                    'Malformed delivered ranges')
            wrong_scope = any(not applies(spans[s], query) for s, _, _ in delivered)
            minimum = preflight[qid]
            over_budget = minimum is not None and minimum > budget
            expected_gap = any(g['reason'] == query.get('gap') and
                               (not query.get('gap_span') or
                                any(ref[0] == query['gap_span'] for ref in g['ranges']))
                               for g in gaps)
            budget_gap = any(g['reason'] == 'delivery_budget' and g['id'] and g['rank']
                             and (gold - delivered).intersection(map(tuple, g['ranges'])) for g in gaps)
            if wrong_scope:
                outcome = 'wrong_scope'
            elif (profile != 'diagnostic' and expected_gap or
                  profile == 'constrained' and over_budget and budget_gap):
                outcome = 'correct_gap'
            elif profile != 'diagnostic' and over_budget:
                outcome = 'undeliverable_budget'
            elif gold and gold <= delivered:
                outcome = 'complete'
            else:
                outcome = 'evidence_miss'
            qualifier_gold = {ref for ref in gold if ref[0] in query.get('qualifier_spans', [])}
            outcomes[qid] = {'outcome': outcome, 'missing_qualification': bool(qualifier_gold-delivered),
                             'numeric_binding': gold <= delivered and not wrong_scope
                             if query.get('numeric') else None}
        except (KeyError, TypeError, ValueError):
            outcomes[qid] = {'outcome': 'invalid_result',
                             'missing_qualification': bool(query.get('qualifier_spans')),
                             'numeric_binding': False if query.get('numeric') else None}
    return {'denominator': len(queries), 'counts': dict(Counter(o['outcome'] for o in outcomes.values())),
            'questions': outcomes, 'unexpected_result_count': len(unexpected),
            'missing_qualification_cases': sum(o['missing_qualification'] for o in outcomes.values()),
            'numeric_binding_complete': sum(o['numeric_binding'] is True for o in outcomes.values())}


def evaluate(builds, spans, queries, snapshot, admission):
    minimums = {name: {q['id']: minimum_cost(index, spans, q) for q in queries}
                for name, (index, _) in builds.items()}
    finite = [cost for costs in minimums.values() for cost in costs.values() if cost is not None]
    require(finite, 'No answerable fixture has a complete evidence group set')
    main_budget = max(finite)
    profiles = {'main': main_budget, 'constrained': main_budget // 2, 'diagnostic': main_budget}
    result = {'snapshot': snapshot, 'admission': admission, 'producer': producer(),
              'question_digest': digest(encode(queries)), 'delivery_tokenizer': TOKENIZER,
              'payload_serialization': 'source-headers-and-ordered-token-ranges-v1',
              'ranking': RANKING, 'budgets': profiles, 'strategies': {}}
    for name, (index, identity) in builds.items():
        report = {'build': identity, 'minimum_costs': minimums[name], 'profiles': {}}
        for profile, budget in profiles.items():
            rows = [retrieve(index, spans, q, budget, profile == 'diagnostic') for q in queries]
            timings = sorted(row['latency_ns'] for row in rows)
            report['profiles'][profile] = {
                'rows': rows, 'score': classify(rows, queries, spans, minimums[name], budget, profile),
                'latency_ns': {f'p{int(p * 100)}': timings[math.ceil(p * len(timings)) - 1]
                               for p in (0.5, 0.95)},
                'preflight_over_budget': sorted(qid for qid, size in minimums[name].items()
                                                if profile != 'diagnostic' and size is not None
                                                and size > budget)}
        result['strategies'][name] = report
    return result


def without_timing(value):
    if isinstance(value, dict):
        return {k: without_timing(v) for k, v in value.items() if k != 'latency_ns'}
    if isinstance(value, list):
        return [without_timing(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('compare', help='Build both strategies and run the frozen comparison twice')
    inspect = commands.add_parser('query', help='Query a selected fixture build ID')
    inspect.add_argument('build_id')
    inspect.add_argument('question_id')
    inspect.add_argument('--budget', type=int, required=True)
    args = parser.parse_args()
    try:
        spans, queries, snapshot, admission = admit()
        if args.command == 'query':
            require(args.budget >= 0, 'Budget must be nonnegative')
            query = next((q for q in queries if q['id'] == args.question_id), None)
            require(query is not None, 'Unknown fixture question ID')
            index, identity = open_build(args.build_id, spans, snapshot, admission)
            print(json.dumps({'build': identity, 'result': retrieve(index, spans, query, args.budget)}, indent=2))
            return
        builds = {name: build(name, spans, snapshot, admission) for name in STRATEGIES}
        first = evaluate(builds, spans, queries, snapshot, admission)
        reloaded = {name: open_build(identity['id'], spans, snapshot, admission)
                    for name, (_, identity) in builds.items()}
        second = evaluate(reloaded, spans, queries, snapshot, admission)
        require(without_timing(first) == without_timing(second), 'Frozen repeat run diverged')
        output = ROOT / 'runs' / uuid4().hex
        output.mkdir(parents=True)
        write_new(output / 'results.json', encode(first | {'repeat_equal_excluding_timing': True}) + b'\n')
        print(output / 'results.json')
        for name, result in first['strategies'].items():
            print(name, result['build']['id'])
            for profile, details in result['profiles'].items():
                print(f"  {profile} ({first['budgets'][profile]} tokens): {details['score']['counts']}")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f'Fixture experiment failed: {exc}\n')


if __name__ == '__main__':
    main()
