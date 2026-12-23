"""Additive DB CLI; no legacy command imports or implicit runtime installation."""
from __future__ import annotations

from pathlib import Path
import json
import sqlite3
import sys


def add_commands(commands):
    for name in ('import','resume','audit','query','backup','restore','rebuild','eval','compare','target'):
        p=commands.add_parser('db-'+name,help='Isolated persistent local Qdrant learning builds.')
        if name!='compare': p.add_argument('--config',required=True,type=Path)
        if name=='import':
            p.add_argument('--embeddings',required=True,action='append',type=Path)
            p.add_argument('--qualification',required=True,action='append',type=Path)
        if name in ('resume','audit','backup','target'):p.add_argument('--build',required=True,type=Path)
        if name=='restore':p.add_argument('--backup',required=True,type=Path)
        if name=='rebuild':
            choice=p.add_mutually_exclusive_group(required=True)
            choice.add_argument('--build',type=Path);choice.add_argument('--backup',type=Path)
        if name in ('audit','backup','target'):p.add_argument('--recovery',type=Path)
        if name in ('query','eval'):p.add_argument('--target',required=True,type=Path)
        if name=='query':
            p.add_argument('--question',required=True)
            p.add_argument('--source-sha256',action='append')
            p.add_argument('--section')
            p.add_argument('--full-audit',action='store_true')
            p.add_argument('--top-k',type=int)
        if name=='target':
            p.add_argument('--audit',required=True,type=Path)
            p.add_argument('--top-k',type=int,default=3)
            p.add_argument('--ann',action='store_true')
            p.add_argument('--hnsw-ef',type=int,default=128)
        if name=='eval':
            p.add_argument('--questions',required=True,type=Path)
            p.add_argument('--top-k',type=int,default=5)
        if name=='compare':
            p.add_argument('--a',required=True,type=Path);p.add_argument('--b',required=True,type=Path)
        if name in ('query','eval','compare','target'):p.add_argument('--output',required=True,type=Path)


def run(args):
    from . import vector_builds as vb
    from .vector_store import config
    try:
        cfg=config(args.config) if hasattr(args,'config') else None
        command=args.command[3:]
        if command=='import': result=vb.import_build(cfg,args.embeddings,args.qualification)
        elif command=='resume': result=vb.resume(cfg,args.build)
        elif command=='audit':result=vb.audit(cfg,args.build,recovery_path=args.recovery)
        elif command=='backup':result=vb.backup(cfg,args.build,recovery_path=args.recovery)
        elif command=='restore':result=vb.restore(cfg,args.backup)
        elif command=='rebuild':result=vb.rebuild(cfg,args.build,backup_path=args.backup)
        elif command=='query':
            from .vector_search import query
            result=query(cfg,args.target,args.question,output=args.output,sources=args.source_sha256,
                         section=args.section,full_audit=args.full_audit,top_k=args.top_k)
        elif command=='target':
            from . import vector_search as vs
            from . import learning_embeddings as le
            from .vector_store import digest,publish
            le.positive(args.top_k,'top_k');le.positive(args.hnsw_ef,'hnsw_ef')
            if args.top_k>100:raise ValueError('top_k must be 1..100.')
            recovery=None if args.recovery is None else {'path':str(args.recovery.resolve()),'sha256':digest(args.recovery)}
            selection=vb.target(cfg,args.build,args.audit,recovery=recovery)
            selection.update(top_k=args.top_k,exact=not args.ann,hnsw_ef=args.hnsw_ef)
            vs.opened(cfg,selection)
            result=publish(args.output,selection)
        elif command=='eval':
            from .vector_eval import evaluate
            result=evaluate(cfg,args.target,args.questions,args.output,k=args.top_k)
        else:
            from .vector_eval import compare
            result=compare(args.a,args.b,args.output)
        print(json.dumps({'status':'ok','artifact':str(result) if isinstance(result,Path) else str(args.output)}))
        return 0
    except (ValueError,OSError,RuntimeError,TypeError,KeyError,AttributeError,IndexError,sqlite3.Error) as exc:
        print(f'Database stopped: {type(exc).__name__}: {exc}. Preserve all partial artifacts; '
              'correct the named problem and explicitly audit/resume or use a fresh output.',file=sys.stderr)
        return 2
