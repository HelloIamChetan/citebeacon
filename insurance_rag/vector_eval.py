"""Versioned DB evaluation: fixed denominator, top-k metrics and scorer closure binding."""
from __future__ import annotations

import math
from pathlib import Path

from . import learning_embeddings as le
from . import vector_builds as vb
from . import vector_search as vs
from .vector_store import QueryFailure, VectorError, digest, publish, read

FAILURE_POLICY='abort-infrastructure-zero-query-1'

_FILES=[Path(__file__),Path(vs.__file__),Path(vb.__file__),Path(__file__).with_name('vector_store.py'),
        Path(le.__file__),Path(__file__).with_name('learning_eval.py'),Path(__file__).with_name('vector_native.py')]
_LOADED={p.name:digest(p) for p in _FILES}


def scorer():
    current={p.name:digest(p) for p in _FILES}
    if current!=_LOADED: raise VectorError('DB scorer closure changed while loaded; start a fresh process.')
    return current


def labels(prep, question_path):
    data=read(question_path)
    le.keys(data,{'schema','source_sha256','label_status','questions'},'DB development questions')
    if (prep.get('purpose',vb.PURPOSE)!=vb.PURPOSE or len(prep['sources'])!=1 or data['schema']!='learning-questions-1'
        or data['source_sha256']!=prep['sources'][0]['source_sha256']
        or data['label_status']!='author-labelled-development' or not data['questions']):
        raise VectorError('Only existing single-source fictional development labels are enabled.')
    gold={}
    for q in data['questions']:
        le.keys(q,{'id','text','split','ranges'},'question')
        if (not isinstance(q['id'],str) or not q['id'] or q['id'] in gold
            or not isinstance(q['text'],str) or not q['text'].strip() or q['split']!='development'
            or not isinstance(q['ranges'],list) or not q['ranges']): raise VectorError('Invalid/duplicate question.')
        for r in q['ranges']:
            if not isinstance(r,list) or len(r)!=2 or any(type(x) is not int for x in r) or not 0<=r[0]<r[1]<=prep['sources'][0]['decoded_chars']:
                raise VectorError('Invalid gold range; correct frozen dataset explicitly.')
        gold[q['id']]=set()
    with vb.connect(prep) as db:
        for row in db.execute('select offset,length,row_sha from records'):
            p=vb.record_at(prep,row)['payload']
            for q in data['questions']:
                if any(p['start']<=a<b<=p['end'] for a,b in q['ranges']): gold[q['id']].add(p['chunk_key'])
    if any(not g for g in gold.values()): raise VectorError('Uncovered gold ranges; never omit labelled questions.')
    return data,{k:sorted(v) for k,v in gold.items()}


def score(result, gold, k):
    zero={'recall@1':0.0,'recall@3':0.0,'recall@5':0.0,'mrr@k':0.0}
    if not isinstance(result,dict) or result.get('status')!='ok': return zero,False
    try:
        hits=result['hits'];n=result['matched_count']
        if (type(n) is not int or n<0 or result['server_matched_count']!=n or not isinstance(hits,list)
            or len(hits)!=min(k,n) or result['settings']['top_k']!=k): return zero,False
        ranks=[h['chunk_key'] for h in hits];scores=[h['score'] for h in hits]
        if len(set(ranks))!=len(ranks) or any(not isinstance(x,str) for x in ranks): return zero,False
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in scores): return zero,False
        if any((-scores[i],ranks[i])>(-scores[i+1],ranks[i+1]) for i in range(len(ranks)-1)): return zero,False
        g=set(gold)
        if not g: return zero,False
        return {**{f'recall@{cut}':len(g.intersection(ranks[:cut]))/len(g) for cut in (1,3,5)},
                'mrr@k':next((1/i for i,c in enumerate(ranks,1) if c in g),0.0)},True
    except (KeyError,TypeError,ValueError,AttributeError,IndexError): return zero,False


def summary(questions,gold,results,k):
    ids=[q['id'] for q in questions['questions']]
    if len(set(ids))!=len(ids) or set(gold)!=set(ids): raise VectorError('Invalid evaluation denominator.')
    by_id={}
    for r in results:
        if not isinstance(r,dict) or r.get('id') not in ids or r['id'] in by_id:
            raise VectorError('Unexpected/duplicate evaluation result ID.')
        by_id[r['id']]=r.get('result')
    totals={'recall@1':0.,'recall@3':0.,'recall@5':0.,'mrr@k':0.};failed=0
    for i in ids:
        metrics,ok=score(by_id.get(i),gold[i],k)
        failed+=not ok
        for name,v in metrics.items():totals[name]+=v
    return {'denominator':len(ids),'failed':failed,'metrics':{name:v/len(ids) for name,v in totals.items()}}


def evaluate(cfg,target_path,question_path,output,*,k=5):
    le.positive(k,'evaluation k')
    if not 5<=k<=100: raise VectorError('DB evaluation k must be 5..100 for Recall@1/3/5.')
    closure=scorer();selected=vs.load_target(target_path);target_sha=digest(target_path)
    _,prep,_,state,model=vs.opened(cfg,selected);model.check_files()
    questions,gold=labels(prep,question_path);results=[]
    for q in questions['questions']:
        try: result=vs.query(cfg,target_path,q['text'],top_k=k)
        except QueryFailure as exc:
            result={'status':'failed','failure_kind':exc.kind,'reason':str(exc)}
        if isinstance(result,dict) and result.get('status')=='failed' and result.get('failure_kind') is not None:
            if result['failure_kind'] not in ('query-content','query-result'):
                raise VectorError('Infrastructure failure cannot be scored; recover the runtime and re-evaluate to a new file.')
        elif not score(result,gold[q['id']],k)[1]:
            result={'status':'failed','failure_kind':'query-result',
                    'reason':'Missing/malformed prediction; check the query response and retry this evaluation.'}
        results.append({'id':q['id'],'result':result})
    # Content failures can happen before per-query runtime/file postconditions.
    # Revalidate even an all-content-failure run; never publish a stale scored run.
    _,_,_,end_state,end_model=vs.opened(cfg,selected);end_model.check_files()
    if end_state!=state or digest(target_path)!=target_sha or vs.load_target(target_path)!=selected:
        raise VectorError('Evaluation target/runtime changed; audit and re-evaluate to a new file.')
    scorer()
    settings=read(Path(prep['spool']['path']).parent/'collection.json','vector-collection-1')['settings']
    # Dimensions are part of model identity, not a confounding index parameter.
    controls={key:value for key,value in settings.items() if key!='params'}
    controls['params']={key:value for key,value in settings['params'].items() if key!='vectors'}
    controls['vectors']={key:value for key,value in settings['params']['vectors'].items() if key!='size'}
    return publish(output,{'schema':'vector-evaluation-2','failure_policy':FAILURE_POLICY,'purpose':vb.PURPOSE,'scorer_closure':closure,
        'corpus_sha256':prep['corpus_sha256'],'space_sha256':prep['space_sha256'],'recipe':prep['recipe'],
        'target_path':str(Path(target_path).resolve()),'target_sha256':target_sha,
        'questions':questions,'questions_sha256':le.sha(le.canonical(questions)),'gold':gold,'k':k,
        'controls':{'collection':controls,'exact':selected['exact'],'hnsw_ef':selected['hnsw_ef'],
                    'filters':{'sources':[],'section':None},'runtime_version':read(cfg['runtime_lock'],'vector-native-runtime-lock-1')['version']},
        'results':results,'summary':summary(questions,gold,results,k),
        'timing_claim':'sequential diagnostic only; not controlled comparative performance'})


def load_run(filename):
    if read(filename).get('schema')=='vector-evaluation-1':
        raise VectorError('Historical v1 evaluation: preserve it and re-evaluate the original target to new files; never relabel/reseal it.')
    r=read(filename,'vector-evaluation-2')
    le.keys(r,{'schema','failure_policy','purpose','scorer_closure','corpus_sha256','space_sha256','recipe','target_path',
               'target_sha256','questions','questions_sha256','gold','k','controls','results','summary',
               'timing_claim','content_sha256'},'DB evaluation')
    if (r['failure_policy']!=FAILURE_POLICY or r['purpose']!=vb.PURPOSE or r['scorer_closure']!=scorer()
        or r['questions_sha256']!=le.sha(le.canonical(r['questions']))
        or r['summary']!=summary(r['questions'],r['gold'],r['results'],r['k'])):
        raise VectorError('Evaluation/scorer/metrics identity mismatch; re-evaluate with matching code.')
    for item in r['results']:
        q=item['result']
        if (not isinstance(q,dict) or q.get('status') not in ('ok','failed')
            or (q['status']=='failed' and (q.get('failure_kind') not in ('query-content','query-result')
                or not isinstance(q.get('reason'),str) or not q['reason']))):
            raise VectorError('Invalid failed-query policy; infrastructure failures cannot be scored. Re-evaluate to new files.')
        if q.get('status')=='ok' and (q.get('corpus_sha256')!=r['corpus_sha256'] or q.get('space_sha256')!=r['space_sha256']):
            raise VectorError('Evaluation hit run identity mismatch.')
    if len(r['results'])!=len(r['questions']['questions']):
        raise VectorError('Missing explicit query records; re-evaluate the original target to new files.')
    return r


def compare(a_path,b_path,output):
    closure=scorer();a=load_run(a_path);b=load_run(b_path)
    for key in ('failure_policy','corpus_sha256','questions_sha256','gold','k','controls','scorer_closure'):
        if a[key]!=b[key]:raise VectorError('Controlled DB comparison differs in '+key+'; create matched evaluations.')
    # Existing helper is pure and remains untouched; include its source hash in closure.
    from .learning_eval import normalization_only
    expected=normalization_only(a['recipe'],b['recipe'])
    scorer()
    return publish(output,{'schema':'vector-comparison-2','failure_policy':FAILURE_POLICY,'purpose':vb.PURPOSE,'scorer_closure':closure,
        'a_sha256':digest(a_path),'b_sha256':digest(b_path),'corpus_sha256':a['corpus_sha256'],
        'questions_sha256':a['questions_sha256'],'normalization_only_expected_tie':expected,
        'space_a':a['space_sha256'],'space_b':b['space_sha256'],'recipe_a':a['recipe'],'recipe_b':b['recipe'],
        'delta':{k:b['summary']['metrics'][k]-v for k,v in a['summary']['metrics'].items()},
        'failed_a':a['summary']['failed'],'failed_b':b['summary']['failed'],
        'timing_claim':'No controlled comparative performance claim.'})
