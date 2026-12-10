"""Preliminary local Gemma review of flagged V3 pairs; no training clearance."""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import screen_semantic_contamination as s
import adjudicate_contamination as a
import screen_smoke_final as smoke

ROOT=HERE.parents[1]
QUEUE=ROOT/'datasets/validation/hdp_v21_local/smoke_final_v3_review.jsonl'
SCAN=ROOT/'datasets/validation/hdp_v21_local/smoke_final_v3.json'
OUT=ROOT/'datasets/validation/hdp_v21_local/smoke_final_v3_adjudication.json'

def main():
    if OUT.exists():raise ValueError('refuse overwrite')
    rows=smoke.load_candidate()
    byid={r['example_id']:r for r in rows}
    queue=[json.loads(x) for x in QUEUE.read_text(encoding='utf-8').splitlines()]
    scan=json.loads(SCAN.read_text(encoding='utf-8'))
    if len(queue)!=64 or scan['candidate_sha256']!=smoke.EXPECTED or scan['threshold']!=.45:raise ValueError('scan identity')
    qhash=hashlib.sha256(QUEUE.read_bytes()).hexdigest()
    shash=hashlib.sha256(SCAN.read_bytes()).hexdigest()
    inv=s.manifest.inventory(ROOT)
    texts,groups,mapping,_=s.protected(ROOT,inv)
    refs={a.refkey(v):k for k,v in mapping.items()}
    cache=ROOT/'datasets/validation/hdp_v21_local/private_embedding_cache'
    def vector(t):
        return s.c.normalize_vectors(np.load(cache/(s.cache_key(t)+'.npy'),allow_pickle=False)[None,:],1)[0]
    plans=[]
    for qrow in queue:
        if not qrow['flags']:continue
        row=byid[qrow['example_id']]
        candidate='\n\n'.join(smoke.candidate_parts(row))
        parts=list(dict.fromkeys(w for t in smoke.candidate_parts(row) for w in s.query_parts(t)))
        q=np.stack([vector(s.c.instruct(t)) for t in parts])
        for flag in qrow['flags']:
            ref=flag['reference'];gid=refs[a.refkey(ref)]
            ids=np.flatnonzero(groups==gid)
            d=np.stack([vector(texts[i]) for i in ids])
            qi,di=np.unravel_index(np.argmax(q@d.T),(len(q),len(d)))
            plans.append({'example_id':row['example_id'],'original_example_id':row['original_example_id'],'reference':ref,'signals':flag['signals'],'candidate':candidate if len(candidate)<=3200 else parts[qi],'reference_text':texts[ids[di]],'candidate_excerpt_only':len(candidate)>3200,'reference_excerpt_only':True})
    digest=a.identity()
    decisions=[]
    for i,p in enumerate(plans,1):
        judgment,status=a.judge(p)
        decisions.append({k:v for k,v in p.items() if k not in ('candidate','reference_text')}|{'judgment':judgment,'review_status':status,'human_review_required':True})
        print(f'Adjudicated {i}/{len(plans)}',flush=True)
    if hashlib.sha256(QUEUE.read_bytes()).hexdigest()!=qhash or hashlib.sha256(SCAN.read_bytes()).hexdigest()!=shash or s.manifest.inventory(ROOT)!=inv or a.identity()!=digest:raise ValueError('input drift')
    report={'status':'preliminary_local_review_no_approval','candidate_sha256':smoke.EXPECTED,'queue_sha256':qhash,'scan_sha256':shash,'model_digest':digest,'flagged_candidates':sum(bool(q['flags']) for q in queue),'pairs':len(decisions),'counts':dict(collections.Counter(d['judgment']['classification'] for d in decisions)),'errors':sum(d['review_status']!='model_preliminary' for d in decisions),'training_approved':False,'limitations':['Excerpt-only LLM judgments; human review required','No automatic clearance of C0 or unflagged rows'],'decisions':decisions}
    with OUT.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='decisions'},indent=2))

if __name__=='__main__':main()
