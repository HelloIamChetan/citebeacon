"""Strict rank-only fictional evaluation; no generation or seed evidence delivery."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import math
import statistics
import time

from .learning_embeddings import (LearningError, canonical, content_digest, context, file_path, hash_value,
                                   integer, keys, load_artifact, provenance, read_json,
                                   read_sealed, save_new, sha)

SCORER = 'learning-cosine-ranks-1'
METRICS = ('recall@1','recall@3','recall@5','mrr@N')


def _source_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


LOADED_SCORER_SOURCE_SHA256 = _source_digest()


def scorer_source_sha256() -> str:
    current = _source_digest()
    if current != LOADED_SCORER_SOURCE_SHA256:
        raise LearningError('Loaded scorer source changed; restart with the matching scorer or evaluate into new files.')
    return current


def questions(path,artifact):
    return _question_data(read_json(path),artifact)


def _question_data(data,artifact):
    keys(data,{'schema','source_sha256','label_status','questions'},'question set')
    if data['schema']!='learning-questions-1' or data['source_sha256']!=artifact['source_sha256']:
        raise LearningError('Question set source/schema mismatch.')
    if data['label_status']!='author-labelled-development':
        raise LearningError('Only author-labelled development diagnostics are enabled; validation custody needs owner assignment.')
    if not isinstance(data['questions'],list) or not data['questions']:
        raise LearningError('Expected nonempty frozen question set.')
    seen=set()
    for q in data['questions']:
        keys(q,{'id','text','split','ranges'},'question')
        if not isinstance(q['id'],str) or not q['id'] or q['id'] in seen:
            raise LearningError('Duplicate/empty/invalid query ID.')
        seen.add(q['id'])
        if not isinstance(q['text'],str) or not q['text'].strip() or q['split']!='development':
            raise LearningError('Expected nonempty development question text.')
        if not isinstance(q['ranges'],list) or not q['ranges']:
            raise LearningError('Question requires nonempty source relevance ranges.')
        for r in q['ranges']:
            if not isinstance(r,list) or len(r)!=2:
                raise LearningError('Expected [start,end] relevance range.')
            integer(r[0],'range start'); integer(r[1],'range end')
            if not 0<=r[0]<r[1]<=artifact['decoded_chars'] or not any(c['start']<=r[0]<r[1]<=c['end'] for c in artifact['chunks']):
                raise LearningError('Ambiguous/uncovered label range; correct before freezing, never omit after a run.')
    return data


def relevant(question,chunks):
    return {c['ordinal'] for c in chunks if any(c['start']<=a<b<=c['end'] for a,b in question['ranges'])}


def metrics(ranks: list[int], gold: set[int], n: int) -> dict:
    values={f'recall@{k}':len(set(ranks[:k]) & gold)/len(gold) for k in (1,3,5)}
    values['mrr@N']=next((1/i for i,x in enumerate(ranks,1) if x in gold),0.0)
    return values


def result_metrics(result, gold: set[int], n: int) -> tuple[dict, bool]:
    """Malformed/missing/failed results score zero; never shrink the denominator."""
    zero={k:0.0 for k in METRICS}
    try:
        if not isinstance(result,dict) or result.get('status')!='ok':
            return zero,False
        ranks=result['ranking']; scores=result['scores']
        if (not isinstance(ranks,list) or len(ranks)!=n or any(type(x) is not int for x in ranks)
                or set(ranks)!=set(range(n)) or not isinstance(scores,list) or len(scores)!=n
                or any(type(x) not in (int,float) or not math.isfinite(x) for x in scores)):
            return zero,False
        if any(scores[i]<scores[i+1] or (scores[i]==scores[i+1] and ranks[i]>ranks[i+1]) for i in range(n-1)):
            return zero,False
        return metrics(ranks,gold,n),True
    except (KeyError,TypeError,ValueError,OverflowError):
        return zero,False


def summarize(data: dict, chunks: list[dict], results: list[dict]) -> dict:
    if not isinstance(results,list):
        raise LearningError('Run results must be a list; fixed query denominator required.')
    ids={q['id'] for q in data['questions']}
    for r in results:
        if not isinstance(r,dict) or r.get('id') not in ids:
            raise LearningError('Unexpected/missing result query ID; run integrity failure.')
    counts=Counter(r['id'] for r in results)
    by_id={r['id']:r for r in results}
    per={}; failures=[]
    for q in data['questions']:
        result=by_id.get(q['id']) if counts[q['id']]==1 else None
        values,valid=result_metrics(result,relevant(q,chunks),len(chunks))
        per[q['id']]=values
        if not valid:
            failures.append(q['id'])
    mean={m:statistics.mean(v[m] for v in per.values()) for m in METRICS}
    return {'per_query':per,'macro':mean,'failed_ids':failures,'denominator':len(data['questions']),
            'N':len(chunks),'label_status':data['label_status'],'split':'development'}


def _percentile(values,p):
    if not values: return None
    values=sorted(values)
    return values[max(0,math.ceil(p*len(values))-1)]


def evaluate(embeddings,qualification_path,question_path,output):
    scorer_source = scorer_source_sha256()
    start=time.perf_counter()
    artifact,model=load_artifact(embeddings,qualification_path)
    cold=time.perf_counter()-start
    data=questions(question_path,artifact)
    np=model.np
    vectors=model.validate_vectors([c['vector'] for c in artifact['chunks']])
    docs=vectors/np.linalg.norm(vectors,axis=1,keepdims=True)
    # Warm-up is unscored and uses model-generated local text; no gold labels.
    warm='warmup'
    warmup_error=None
    try:
        model.embed([warm],kind='query')
    except ValueError as exc:
        warmup_error=str(exc)  # Unscored warm-up never removes a frozen question.
    results=[]; medians=[]
    for q in data['questions']:
        try:
            times=[]; ranking=None; scores=None
            for _ in range(5):
                begin=time.perf_counter()
                v,_=model.embed([q['text']],kind='query')
                v=v.astype(np.float64)
                v=v[0]/np.linalg.norm(v[0])
                cos=docs@v
                if not np.isfinite(cos).all(): raise ValueError('Nonfinite cosine scores.')
                order=sorted(range(len(cos)),key=lambda i:(-float(cos[i]),i))
                if ranking is not None and order!=ranking:
                    raise ValueError('Rank drift across timed repeats; deterministic result not established.')
                ranking=order; scores=[float(cos[i]) for i in order]
                times.append(time.perf_counter()-begin)
            median=statistics.median(times);medians.append(median)
            results.append({'id':q['id'],'status':'ok','ranking':ranking,'scores':scores,
                            'query_model_tokens':len(model.encode(q['text'],'query')[0]),
                            'median_seconds':median,'repeats_seconds':times})
        except (ValueError,RuntimeError) as exc:
            results.append({'id':q['id'],'status':'failed','reason':str(exc),
                            'query_model_tokens':getattr(exc,'count',None),
                            'context_limit':artifact['recipe']['processing']['context_limit'],
                            'ranking':[],'scores':[]})
    model.check_files()
    summary=summarize(data,artifact['chunks'],results)
    run={'schema':'learning-evaluation-2','scorer':SCORER,'scorer_source_sha256':scorer_source,'artifact_path':str(file_path(embeddings)),
         'qualification_path':str(file_path(qualification_path)),
         'artifact_sha256':artifact['content_sha256'],'inventory_sha256':artifact['inventory_sha256'],
         'questions':data,'questions_sha256':sha(canonical(data)),
         'context':context(artifact['recipe']),'recipe':artifact['recipe'],
         'results':results,'summary':summary,'provenance':provenance(),
         'timing':{'comparability':'sequential-not-comparable','cold_load_seconds':cold,
                   'warmup':'one attempted unscored local query','warmup_error':warmup_error,'repeats':5,
                   'p50_seconds':_percentile(medians,.50),'p95_seconds':_percentile(medians,.95),
                   'max_seconds':max(medians) if medians else None,
                   'method':'per-question medians; timing excludes failed queries; quality denominator includes all',
                   'workload_power_thermal':'not controlled; no comparative performance claim'}}
    scorer_source_sha256()  # Refuse file/source drift before publication.
    return save_new(output,run)


def load_run(path) -> tuple[dict, dict]:
    active_source = scorer_source_sha256()
    run=read_json(path)
    if not isinstance(run,dict):
        raise LearningError('Expected a sealed evaluation record.')
    if run.get('schema') == 'learning-evaluation-1':
        raise LearningError('Legacy evaluation has no scorer-source identity; preserve it and evaluate original embeddings into a new file before comparison.')
    if run.get('schema') != 'learning-evaluation-2' or run.get('content_sha256') != content_digest(run):
        raise LearningError('Evaluation schema/content hash mismatch; use an intact version-2 run.')
    if 'scorer_source_sha256' not in run:
        raise LearningError('Missing scorer source identity; preserve this file and evaluate again into a new path.')
    hash_value(run['scorer_source_sha256'])
    if run['scorer_source_sha256'] != active_source:
        raise LearningError('Evaluation scorer source mismatch; use its exact scorer implementation or evaluate original embeddings anew, preserving old runs.')
    keys(run,{'schema','scorer','scorer_source_sha256','artifact_path','qualification_path','artifact_sha256','inventory_sha256',
              'questions','questions_sha256','context','recipe','results','summary','provenance','timing','content_sha256'},'evaluation run')
    artifact,model=load_artifact(run['artifact_path'],run['qualification_path'])
    if (run['scorer']!=SCORER or run['artifact_sha256']!=artifact['content_sha256']
            or run['inventory_sha256']!=artifact['inventory_sha256']
            or run['context']!=artifact['context'] or run['recipe']!=artifact['recipe']
            or run['questions_sha256']!=sha(canonical(run['questions']))):
        raise LearningError('Run artifact/scorer/query/recipe identity mismatch.')
    # Revalidate retained questions without trusting separately recorded metrics.
    data=run['questions']
    validate_questions_data(data,artifact)
    summary=summarize(data,artifact['chunks'],run['results'])
    if summary!=run['summary']:
        raise LearningError('Retained run metrics disagree with recomputed frozen-denominator scores.')
    model.check_files()
    scorer_source_sha256()
    return run,artifact


def validate_questions_data(data,artifact):
    # Same validation as file input without writing any scratch/temporary files.
    return _question_data(data,artifact)


def differences(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        out=[]
        for k in sorted(set(a)|set(b)):
            out.extend(differences(a.get(k),b.get(k),prefix+'.'+k if prefix else k))
        return out
    return [] if a==b else [{'field':prefix,'a':a,'b':b}]


def compare(a_path,b_path,output):
    active_source = scorer_source_sha256()
    a,aa=load_run(a_path);b,bb=load_run(b_path)
    for key in ('inventory_sha256','questions_sha256','scorer','scorer_source_sha256'):
        if a[key]!=b[key]:
            raise LearningError('A/B requires identical '+key+'; freeze the same chunks/questions/scorer.')
    if aa['source_sha256']!=bb['source_sha256']:
        raise LearningError('A/B source mismatch.')
    delta={k:b['summary']['macro'][k]-a['summary']['macro'][k] for k in METRICS}
    pairs={}
    for key in METRICS:
        counts={'a_wins':0,'b_wins':0,'ties':0}
        for query in a['summary']['per_query']:
            x=a['summary']['per_query'][query][key];y=b['summary']['per_query'][query][key]
            counts['ties' if x==y else 'a_wins' if x>y else 'b_wins']+=1
        pairs[key]=counts
    changes=differences(a['recipe'],b['recipe'])
    scorer_source_sha256()
    return save_new(output,{'schema':'learning-comparison-2','scorer':SCORER,
        'scorer_source_sha256':active_source,
        'input_scorer_sources':{'a':a['scorer_source_sha256'],'b':b['scorer_source_sha256']},
        'a_sha256':a['content_sha256'],'b_sha256':b['content_sha256'],
        'inventory_sha256':a['inventory_sha256'],'questions_sha256':a['questions_sha256'],
        'denominator':a['summary']['denominator'],'delta_b_minus_a':delta,'paired':pairs,
        'per_query':{'a':a['summary']['per_query'],'b':b['summary']['per_query']},
        'failures':{'a':a['summary']['failed_ids'],'b':b['summary']['failed_ids']},
        'recipe_differences':changes,'comparison_kind':'configuration comparison; no isolated causal or superiority claim',
        'normalization_only_expected_tie':normalization_only(a['recipe'],b['recipe']),
        'timing':'sequential-not-comparable','limitations':'single fictional policy; author-labelled development diagnostics only'})


def normalization_only(a,b):
    changes=differences(a,b)
    return bool(changes) and all(c['field']=='processing.normalization' for c in changes)
