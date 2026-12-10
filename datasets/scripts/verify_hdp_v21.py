"""Frozen synthetic stress test; no protected or training corpus access."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
import calibrate_semantic_threshold as c

DATA_HASH='58d3be0e99d3131aeb145cdf198785509a5251f122d15d35dc67860de06f4d7b'
THRESHOLD=.45
K=1
COUNTS={'deep':15,'equivalent':15,'long':15,'code_clone':15,'related':20,'hard_negative':15,'unrelated':5}

def load(base):
    path=base/'verification.jsonl'
    if c.file_sha(path)!=DATA_HASH: raise ValueError('Dataset hash changed')
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    if len(rows)!=100 or len({r['pair_id'] for r in rows})!=100 or collections.Counter(r['category'] for r in rows)!=COUNTS: raise ValueError('Invalid dataset')
    docs={}
    for r in rows:
        if r['origin']!='synthetic_representative_only' or type(r['contamination']) is not bool: raise ValueError('Unexpected row')
        if r['reference_id'] in docs and docs[r['reference_id']]!=r['reference']: raise ValueError('Conflicting reference')
        docs[r['reference_id']]=r['reference']
    if len(docs)!=30 or sum(r['contamination'] for r in rows)!=60: raise ValueError('Unexpected references or positives')
    return rows,docs

def evaluate(rows,docs,matrix,det):
    flags=c.flagged(matrix,det,'passage',THRESHOLD,K)
    y,t=c.truth(rows,docs); hit=flags[np.arange(len(rows)),t]; anyflag=flags.any(axis=1)
    tp=int((y&hit).sum()); neg=int((~y&anyflag).sum()); order=np.argsort(-matrix,axis=1,kind='stable')
    cats={}
    for cat in COUNTS:
        mask=np.array([r['category']==cat for r in rows]); pos=mask&y; negative=mask&~y
        cats[cat]={'positives':int(pos.sum()),'hits':int((pos&hit).sum()),'negatives':int(negative.sum()),'negative_flags':int((negative&anyflag).sum())}
    misses=[{'pair_id':r['pair_id'],'score':float(matrix[i,t[i]]),'rank':int(np.flatnonzero(order[i]==t[i])[0])+1} for i,r in enumerate(rows) if y[i] and not hit[i]]
    return {'recall':tp/int(y.sum()),'hits':tp,'positives':int(y.sum()),'negative_fpr':neg/int((~y).sum()),'negative_flags':neg,'review_pairs':int(flags.sum()),'pair_precision_under_synthetic_labels':tp/max(1,int(flags.sum())),'unrelated_fpr':cats['unrelated']['negative_flags']/5,'top5_recall_without_threshold':float((order[y,:5]==t[y,None]).any(axis=1).mean()),'by_category':cats,'misses':misses}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('phase',choices=['check','verify']); args=parser.parse_args()
    base=Path(__file__).resolve().parents[1]/'calibration'/'hdp_v21'
    if c.file_sha(Path(c.__file__))!='6ab2a688468f89ab35dcc19b5d945d874746744e030b913beca3c6bc85308120': raise ValueError('Original calibration runner changed')
    rows,docs=load(base)
    # Deterministic exact-match canaries separate from the 100 stress cases.
    canaries=[{'candidate':text} for text in docs.values()]
    exact=bool(np.diag(c.deterministic(canaries,docs)).all())
    if not exact: raise ValueError('Exact match canary failed')
    info={'pairs':len(rows),'references':len(docs),'positives':60,'negatives':40,'dataset_sha256':DATA_HASH,'exact_canaries_passed':exact,'threshold':THRESHOLD,'top_k':K,'training_approved':0}
    if args.phase=='check': print(json.dumps(info|{'status':'offline_check_passed'},indent=2)); return
    out=base/'results'; out.mkdir(exist_ok=True); report_path=out/'verification.json'
    if report_path.exists(): raise ValueError('Refusing to overwrite report')
    model=c.identity(); embedder=c.Embedder(out/'cache')
    matrix=c.score_matrices(rows,docs,embedder,{'passage'})['passage']; det=c.deterministic(rows,docs)
    result=evaluate(rows,docs,matrix,det)
    c.identity()
    report=info|{'model_identity':model,'runner_sha256':c.file_sha(Path(__file__)),'original_runner_sha256':c.file_sha(Path(c.__file__)),'metrics':result,'targets_met':result['recall']>=.98 and result['unrelated_fpr']<=.05 and exact,'new_embeddings':embedder.generated,'api_calls':embedder.calls,'limitations':['Author-generated synthetic examples; not independently adjudicated. Hard negatives alter requirements and may merit review under conservative policy.','30 references, correlated scenario families, only five unrelated queries; not representative of production scale or prevalence.','Exact canaries are separate deterministic self-matches, not an independent generalization test.','No production approval or training approval.']}
    c.write_new(report_path,report); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
