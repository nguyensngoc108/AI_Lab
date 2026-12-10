"""HDP-V2.1 adapter for the frozen specialization and engineering candidates.

`check` is CPU-only. `scan` uses the existing local embedding model and cache;
it requires separate GPU authorization. Existing pilot artifacts are untouched.
"""
import argparse, hashlib, json, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import screen_semantic_contamination as hdp

ROOT=HERE.parents[1]
INPUT=ROOT/'datasets/processed/ai_lab_smoke_final_candidate_v3.jsonl'
OUTPUT=ROOT/'datasets/validation/hdp_v21_local/smoke_final_v3.json'
QUEUE=ROOT/'datasets/validation/hdp_v21_local/smoke_final_v3_review.jsonl'
EXPECTED='07b8566b36647964f4f6c754105272f7691ce5dcc9aa53ee1b574e7c2326c4fb'
EXPECTED_COUNT=64

def load_candidate():
    digest=hashlib.sha256(INPUT.read_bytes()).hexdigest()
    if digest!=EXPECTED:raise ValueError('candidate fingerprint changed')
    rows=[json.loads(s) for s in INPUT.read_text(encoding='utf-8').splitlines() if s.strip()]
    if len(rows)!=EXPECTED_COUNT or len({r['example_id'] for r in rows})!=EXPECTED_COUNT:raise ValueError('candidate identity/count')
    if all('original_example_id' in r for r in rows) and len({r['original_example_id'] for r in rows})!=EXPECTED_COUNT:raise ValueError('original identity/count')
    if any(r['training_approved'] or [m['role'] for m in r['messages']]!=['user','assistant'] for r in rows):raise ValueError('approval/roles')
    return rows

def candidate_parts(row):
    return [row['messages'][0]['content'],row['messages'][1]['content']]

def run(phase):
    rows=load_candidate()
    inv=hdp.manifest.inventory(ROOT)
    summary={'status':'offline_check_passed','candidate_sha256':EXPECTED,'count':len(rows),'inventory_sha256':hdp.manifest.SNAP_HASH,'threshold':hdp.THRESHOLD,'policy':hdp.POLICY,'training_approved':False}
    if phase=='check':return summary
    if OUTPUT.exists() or QUEUE.exists():raise ValueError('scan output exists; refuse overwrite')
    import shutil
    if shutil.disk_usage(ROOT).free<30*1024**3:raise ValueError('storage reserve')
    texts,groups,mapping,stats=hdp.protected(ROOT,inv)
    hdp.c.api=hdp.api
    identity=hdp.c.identity()
    cache=hdp.Cache(ROOT/'datasets/validation/hdp_v21_local/private_embedding_cache')
    dv=cache.many(texts)
    idx=hdp.index(texts)
    results=[]
    for row in rows:
        raw=candidate_parts(row)
        parts=list(dict.fromkeys(w for t in raw for w in hdp.query_parts(t)))
        if not parts:raise ValueError('empty candidate')
        q=cache.many([hdp.c.instruct(t) for t in parts])
        top=hdp.rank(q,dv,groups,len(mapping))
        det=hdp.deterministic(raw+parts,idx,groups)
        flags=set(det)
        if top[0][1]>=hdp.THRESHOLD:flags.add(top[0][0])
        results.append({'example_id':row['example_id'],'original_example_id':row.get('original_example_id',row['example_id']),'disposition':'hold_for_review' if flags else 'unflagged_not_approved','flags':[{'reference':mapping[g],'signals':sorted(det.get(g,set())|({'semantic'} if g==top[0][0] and top[0][1]>=hdp.THRESHOLD else set()))} for g in sorted(flags)],'diagnostic_top5':[{'reference':mapping[g],'score':round(s,6)} for g,s in top]})
    if hdp.manifest.inventory(ROOT)!=inv or hashlib.sha256(INPUT.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('input/protected inventory changed')
    summary.update(status='scan_completed_no_approval',processed=len(results),flagged=sum(bool(r['flags']) for r in results),new_embeddings=cache.generated,api_calls=cache.calls,model_identity=identity,reference_groups=len(mapping),reference_segments=len(texts),segments_by_class=stats)
    with QUEUE.open('x',encoding='utf-8') as f:
        for r in results:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with OUTPUT.open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['check','scan']);parser.add_argument('--engineering',action='store_true')
    args=parser.parse_args()
    if args.engineering:
        INPUT=ROOT/'datasets/processed/engineering_smoke_synthetic_v2.jsonl'
        OUTPUT=ROOT/'datasets/validation/hdp_v21_local/engineering_smoke_v2.json'
        QUEUE=ROOT/'datasets/validation/hdp_v21_local/engineering_smoke_v2_review.jsonl'
        EXPECTED='c9413ea2620f809b48b92c64eeed8305893ddf26aa04072a6423de6813458d89'
        EXPECTED_COUNT=16
    print(json.dumps(run(args.phase),indent=2))
