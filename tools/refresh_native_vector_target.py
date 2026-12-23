"""Explicit audit/target refresh after a managed native Qdrant restart."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from insurance_rag import vector_builds as vb,vector_search as vs
from insurance_rag.vector_store import config,publish
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',required=True);p.add_argument('--target',required=True);p.add_argument('--output',required=True)
a=p.parse_args();cfg=config(a.config);old=vs.load_target(a.target)
r=vb.audit(cfg,old['ready'],recovery_path=old['recovery']['path'] if old['recovery'] else None)
publish(a.output,vb.target(cfg,old['ready'],r,recovery=old['recovery']))
print(json.dumps({'target':a.output}))
