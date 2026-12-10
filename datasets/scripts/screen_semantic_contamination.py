"""HDP-V2.1 production pilot; local-only, no automatic clearance."""
import argparse, collections, hashlib, json, os, re, shutil, sys, tempfile, urllib.request
from pathlib import Path
import numpy as np
import build_protected_manifest as manifest
# Import only verified existing implementations.
HERE=Path(__file__).resolve().parent
CAL_HASH='6ab2a688468f89ab35dcc19b5d945d874746744e030b913beca3c6bc85308120'
manifest.checked(HERE/'calibrate_semantic_threshold.py',CAL_HASH)
import calibrate_semantic_threshold as c
manifest.checked(HERE/'screen_contamination.py','d5dd6db07e446c12458d9e95ccf093cdecc843b33431dff2521483e4943bc3d8')
import screen_contamination as lex
DRAFT_HASH='12b908c2f21341ba41adfbb4d58ffa31fbe8a69dd4866a38d398e8193828466b'
DRAFT='datasets/processed/candidates_draft_v3.jsonl'
THRESHOLD=.45
MAX_CHARS=1800
OVERLAP=250
OUT='datasets/validation/hdp_v21_local'
POLICY='production-pilot-v1: instructed query passages, raw reference segments; max over groups; 1800-character windows with overlap 250; all inventory text included; top1 per candidate, top5 diagnostics'
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw): raise ValueError('redirect blocked')
def api(path,payload=None):
    if path not in ('/api/version','/api/tags','/api/embed'): raise ValueError('endpoint blocked')
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    req=urllib.request.Request('http://127.0.0.1:11434'+path,data=None if payload is None else c.canonical(payload),headers={'Content-Type':'application/json'})
    with op.open(req,timeout=180) as r: return json.load(r)
def windows(text):
    text=text.strip()
    if not text: return []
    return [text[i:i+MAX_CHARS] for i in range(0,len(text),MAX_CHARS-OVERLAP) if i==0 or i+OVERLAP<len(text)]
def query_parts(text): return list(dict.fromkeys(w for p in c.passages(text) for w in windows(p)))
def strings(obj):
    if isinstance(obj,str):
        if obj.strip(): yield obj
    elif isinstance(obj,dict):
        for v in obj.values(): yield from strings(v)
    elif isinstance(obj,list):
        for v in obj: yield from strings(v)
def records(path):
    text=path.read_text(encoding='utf-8-sig')
    if path.suffix=='.jsonl': return [list(strings(json.loads(line))) for line in text.splitlines() if line.strip()]
    if path.suffix=='.json':
        obj=json.loads(text); return [list(strings(obj))] if not isinstance(obj,list) else [list(strings(x)) for x in obj]
    if path.suffix.lower() not in ('.py','.md','.log','.ps1','.txt'): raise ValueError('unclassified format')
    return [[text]]
def protected(root,inv):
    texts=[]; groups=[]; mapping={}; stats=collections.Counter()
    for rel,meta in sorted(inv.items()):
        for i,parts in enumerate(records(root/rel)):
            # Include all string values, plus adjacent joined representation; no silent drops.
            raw=list(dict.fromkeys(p.strip() for p in parts if p.strip()))
            pieces=list(dict.fromkeys(w for p in raw+(['\n'.join(raw)] if len(raw)>1 else []) for w in windows(p)))
            if not pieces: continue
            gid=len(mapping); mapping[gid]={'artifact':rel,'record_index':i,'class':meta['class']}
            texts.extend(pieces); groups.extend([gid]*len(pieces)); stats[meta['class']]+=len(pieces)
    if not texts: raise ValueError('empty protected corpus')
    return texts,np.array(groups),mapping,dict(stats)
def load_drafts(root):
    manifest.checked(root/DRAFT,DRAFT_HASH); rows=lex.load(root/DRAFT)
    if len(rows)!=929 or len({x['example_id'] for x in rows})!=929: raise ValueError('draft count')
    for r in rows:
        if not re.fullmatch('draft-[0-9a-f]{64}',r['example_id']): raise ValueError('draft id')
        lex.draft_parts(r)
    return rows
def cache_key(text): return c.sha(c.canonical({'model':c.DIGEST,'version':c.VERSION,'policy':POLICY,'context':c.CONTEXT,'text':text}))
class Cache:
    def __init__(self,path): self.path=path; path.mkdir(parents=True,exist_ok=True); self.calls=0; self.generated=0
    def many(self,texts):
        vals={}; missing=[]
        for t in dict.fromkeys(texts):
            p=self.path/(cache_key(t)+'.npy')
            if p.exists(): vals[t]=c.normalize_vectors(np.load(p,allow_pickle=False)[None,:],1)[0]
            else: missing.append(t)
        for i in range(0,len(missing),c.BATCH):
            batch=missing[i:i+c.BATCH]; r=api('/api/embed',{'model':c.MODEL,'input':batch,'truncate':False,'keep_alive':'10m','options':{'num_ctx':c.CONTEXT}})
            if r.get('model')!=c.MODEL: raise ValueError('model mismatch')
            vectors=c.normalize_vectors(r['embeddings'],len(batch)); self.calls+=1; self.generated+=len(batch)
            for t,v in zip(batch,vectors):
                p=self.path/(cache_key(t)+'.npy')
                with tempfile.NamedTemporaryFile(dir=self.path,delete=False) as f:
                    np.save(f,v,allow_pickle=False); tmp=Path(f.name)
                os.replace(tmp,p); vals[t]=v
            if self.calls%25==0: print('Embedded uncached inputs:',self.generated,flush=True)
        return np.stack([vals[t] for t in texts])
def ast_keys(text):
    blocks=re.findall(r'```(?:python|py)\s*\n(.*?)```',text,re.S|re.I)
    if len(text)<=10000: blocks.append(text)
    return {s for b in blocks if (s:=c.ast_signature('```python\n'+b+'\n```')) is not None}
def index(texts):
    exact=collections.defaultdict(set); postings=collections.defaultdict(set); asts=collections.defaultdict(set); fs=[]
    for i,t in enumerate(texts):
        f=c.lex_features(t); fs.append(f)
        if f[0]: exact[f[0]].add(i)
        for token in f[1]: postings[token].add(i)
        for s in ast_keys(t): asts[s].add(i)
    return exact,postings,asts,fs
def deterministic(parts,idx,groups):
    exact,postings,asts,fs=idx; matches=collections.defaultdict(set)
    for t in parts:
        f=c.lex_features(t); ids=set(exact.get(f[0],()))
        for token in f[1]: ids.update(postings.get(token,()))
        for i in ids:
            if c.lexical(f,fs[i]): matches[int(groups[i])].add('lexical')
        for s in ast_keys(t):
            for i in asts.get(s,()): matches[int(groups[i])].add('ast')
    return matches
def rank(q,d,groups,n):
    maxima=np.full(n,-1.,dtype=np.float32)
    for start in range(0,len(d),2048):
        score=np.clip(q@d[start:start+2048].T,-1,1).max(axis=0)
        np.maximum.at(maxima,groups[start:start+2048],score)
    order=np.argsort(-maxima,kind='stable')[:5]
    return [(int(i),float(maxima[i])) for i in order]
def run(root,phase):
    inv=manifest.inventory(root); rows=load_drafts(root); texts,groups,mapping,stats=protected(root,inv)
    previous=json.loads((root/lex.OUT).read_text(encoding='utf-8-sig'))
    expected={DRAFT:DRAFT_HASH,**manifest.TRUSTED}
    if previous.get('fingerprints')!=expected or previous.get('draft_count')!=929 or previous.get('flagged_count')!=0 or previous.get('flags')!=[] or previous.get('training_approved')!=0: raise ValueError('previous lexical report differs from expected zero-flag baseline')
    summary={'artifacts':len(inv),'drafts':len(rows),'reference_groups':len(mapping),'reference_segments':len(texts),'segments_by_class':stats,'training_approved':0,'policy':POLICY,'inventory_sha256':manifest.SNAP_HASH,'draft_sha256':DRAFT_HASH,'previous_lexical_flags':0,'threshold':THRESHOLD,'status':'offline_check_passed'}
    if phase=='check': return summary
    if shutil.disk_usage(root).free<30*1024**3: raise ValueError('storage reserve')
    c.api=api; identity=c.identity(); out=root/OUT; out.mkdir(parents=True,exist_ok=True)
    report=out/(phase+'.json'); queue=out/(phase+'_review.jsonl')
    if report.exists() or queue.exists(): raise ValueError('refusing overwrite')
    cache=Cache(out/'private_embedding_cache'); dv=cache.many(texts); idx=index(texts)
    # Deterministic ID-hash sample, not a representative statistical sample of domains.
    selected=sorted(rows,key=lambda r:hashlib.sha256(r['example_id'].encode()).digest())[:24]
    results=[]
    for row in selected:
        raw=lex.draft_parts(row); parts=list(dict.fromkeys(w for t in raw for w in query_parts(t)))
        if not parts: raise ValueError('empty candidate')
        q=cache.many([c.instruct(t) for t in parts]); top=rank(q,dv,groups,len(mapping)); det=deterministic(raw+parts,idx,groups)
        flags=set(det)
        if top[0][1]>=THRESHOLD: flags.add(top[0][0])
        def ref(g): return mapping[g]
        results.append({'example_id':row['example_id'],'disposition':'hold_for_review' if flags else 'unflagged_not_approved','flags':[{'reference':ref(g),'signals':sorted(det.get(g,set())|({'semantic'} if g==top[0][0] and top[0][1]>=THRESHOLD else set()))} for g in sorted(flags)],'diagnostic_top5':[{'reference':ref(g),'score':round(s,6)} for g,s in top]})
    if manifest.inventory(root)!=inv: raise ValueError('inventory changed')
    manifest.checked(root/DRAFT,DRAFT_HASH); c.identity()
    summary.update(status='pilot_completed_no_approval',model_identity=identity,processed=len(results),flagged=sum(bool(r['flags']) for r in results),review_pairs=sum(len(r['flags']) for r in results),new_embeddings=cache.generated,api_calls=cache.calls,limitations=['Production segmentation and reference grouping differ from calibration; threshold provisional.','All inventory text included conservatively; non-text values and external artifacts not screened.','AST limited to simple Python functions; no guarantee of code equivalence.','Final unseen questions unavailable.','Local queue and cache are sensitive; never share or ingest into RAG.','No adjudication or training approval.'])
    with queue.open('x',encoding='utf-8') as f:
        for r in results: f.write(json.dumps(r,allow_nan=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2,allow_nan=False)
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['check','pilot']); a=p.parse_args()
    try: print(json.dumps(run(Path.cwd(),a.phase),indent=2))
    except Exception as e: print('FAIL: '+type(e).__name__+'; no approval issued'); raise SystemExit(1)
