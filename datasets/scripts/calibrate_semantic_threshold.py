"""HDP-V2 synthetic calibration only. Never reads training or protected evaluation files."""
import argparse
import ast
import collections
import hashlib
import json
import math
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

MODEL = 'qwen3-embedding:8b-q8_0'
DIGEST = '9704fd987c12aa746934ea9f99dc85527c83c6e4b98b3a10b94689332ee866bb'
VERSION = '0.40.17'
DIM = 4096
CONTEXT = 4096
BATCH = 8
INSTRUCTION = 'Retrieve examples that reproduce or substantially rephrase the same technical task, distinguishing constraints, scenario, or solution, rather than merely discussing the same topic.'
CONFIG = {'version':'hdp-v2-calibration-1','model':MODEL,'digest':DIGEST,'ollama_version':VERSION,'dimensions':DIM,'context':CONTEXT,'batch':BATCH,'truncate':False,'instruction':INSTRUCTION,'chunking':'blank-line passages; preserve fenced code as a unit','lexical':'exact+normalized; Jaccard 1-3 >=0.72; 5-gram containment >=0.80 with >=8 shingles; contiguous 12-token match','ast':'alpha-renamed simple Python function, preserve builtins, attributes, literals; >=12 AST nodes; limited scope handling','deterministic_union':'always retain all exact, lexical and AST flags','thresholds':[i/100 for i in range(30,96)],'top_k':[1,3,5,10],'target_recall':0.98,'target_unrelated_fpr':0.05}
COUNTS = {'exact':10,'close':20,'deep':20,'equivalent':20,'code_clone':20,'related':25,'contradiction':15,'unrelated':20}
FINGERPRINTS = {'selection': 'ac2b64fee322f8e3669c2f990ecf09c365703f34cf3d20069a1e6fe8b2d36892', 'holdout': '291d89585c8c60b0fecc40afec689d3010ac550c23192395ae38bced737b1f66'}


def sha(data): return hashlib.sha256(data).hexdigest()
def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':')).encode('utf-8')
def file_sha(path): return sha(path.read_bytes())
def write_new(path,value):
    with path.open('x',encoding='utf-8') as f: json.dump(value,f,indent=2,allow_nan=False)


def read_split(base,split):
    path=base/(split+'.jsonl')
    if file_sha(path)!=FINGERPRINTS[split]: raise ValueError('Calibration dataset fingerprint mismatch: '+split)
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    if len(rows)!=150 or len({x['pair_id'] for x in rows})!=150: raise ValueError('Unexpected pair count or duplicate IDs')
    if collections.Counter(x['category'] for x in rows)!=COUNTS: raise ValueError('Category count mismatch')
    families={x['family_id'] for x in rows}
    if len(families)!=20: raise ValueError('Expected 20 distinct families')
    if any(x['split']!=split or x['origin']!='synthetic_calibration_only' or type(x['contamination']) is not bool or not x['candidate'].strip() or not x['reference'].strip() for x in rows): raise ValueError('Unexpected calibration row')
    if sum(x['contamination'] for x in rows)!=98: raise ValueError('Unexpected positive count')
    return rows


def refs(rows):
    documents={}
    for row in rows:
        key=row['reference_id']; value=row['reference']
        if key in documents and documents[key]!=value: raise ValueError('Conflicting reference ID')
        documents[key]=value
    if len(documents)!=40: raise ValueError('Unexpected reference count')
    return documents


def api(path,payload=None):
    # Explicit local address only; disable environment proxies.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request('http://127.0.0.1:11434'+path, data=None if payload is None else canonical(payload),headers={'Content-Type':'application/json'})
    with opener.open(req,timeout=180) as response: return json.load(response)


def identity():
    version=api('/api/version')['version']
    models=api('/api/tags')['models']
    matches=[x for x in models if x['name']==MODEL]
    if version!=VERSION or len(matches)!=1 or matches[0]['digest'].removeprefix('sha256:')!=DIGEST:
        raise ValueError('Pinned model or Ollama version changed; stop and review')
    return {'model':MODEL,'digest':DIGEST,'version':version}


def normalize_vectors(arr,n):
    arr=np.asarray(arr,dtype=np.float32)
    if arr.shape!=(n,DIM) or not np.isfinite(arr).all(): raise ValueError('Invalid embedding shape or values')
    norms=np.linalg.norm(arr,axis=1,keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms<=0): raise ValueError('Invalid embedding norms')
    return arr/norms


class Embedder:
    def __init__(self,cache): self.cache=cache; self.cache.mkdir(exist_ok=True); self.calls=0; self.generated=0
    def key(self,text): return sha(canonical({'config':CONFIG,'text':text}))
    def many(self,texts):
        unique=list(dict.fromkeys(texts)); values={}; missing=[]
        for text in unique:
            path=self.cache/(self.key(text)+'.npy')
            if path.exists(): values[text]=normalize_vectors(np.load(path,allow_pickle=False)[None,:],1)[0]
            else: missing.append(text)
        for start in range(0,len(missing),BATCH):
            batch=missing[start:start+BATCH]
            result=api('/api/embed',{'model':MODEL,'input':batch,'truncate':False,'keep_alive':'10m','options':{'num_ctx':CONTEXT}})
            if result.get('model')!=MODEL: raise ValueError('Unexpected embedding model in API response')
            vectors=normalize_vectors(result['embeddings'],len(batch))
            self.calls+=1; self.generated+=len(batch)
            for text,vector in zip(batch,vectors):
                path=self.cache/(self.key(text)+'.npy')
                with path.open('xb') as f: np.save(f,vector,allow_pickle=False)
                values[text]=vector
            if self.calls%5==0: print(f'Embedded {self.generated} uncached inputs',flush=True)
        return np.stack([values[t] for t in texts])


def instruct(text): return 'Instruct: '+INSTRUCTION+'\nQuery: '+text

def passages(text):
    if '```' in text: return [text]
    return list(dict.fromkeys(p.strip() for p in re.split(r'\n\s*\n',text) if p.strip()))

def norm(text): return ' '.join(re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',text).lower()).split())
def shingles(tokens,n): return {tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)}

def lex_features(text):
    normalized=norm(text); t=normalized.split()
    return normalized, set().union(*(shingles(t,n) for n in (1,2,3))), shingles(t,5), shingles(t,12)

def lexical(a,b):
    if a[0] and a[0]==b[0]: return True
    if a[3]&b[3]: return True
    if min(len(a[2]),len(b[2]))>=8 and len(a[2]&b[2])/min(len(a[2]),len(b[2]))>=.80: return True
    return min(len(a[1]),len(b[1]))>=8 and len(a[1]&b[1])/len(a[1]|b[1])>=.72


class AlphaRename(ast.NodeTransformer):
    # Calibration snippets contain a single function and no nested function definitions.
    def __init__(self): self.names={}
    def name(self,n):
        if n not in self.names: self.names[n]=f'local_{len(self.names)}'
        return self.names[n]
    def visit_FunctionDef(self,node): node.name='function'; return self.generic_visit(node)
    def visit_arg(self,node): node.arg=self.name(node.arg); return self.generic_visit(node)
    def visit_Name(self,node):
        if node.id in self.names or isinstance(node.ctx,ast.Store): node.id=self.name(node.id)
        return node
    def visit_comprehension(self,node):
        node.iter=self.visit(node.iter); node.target=self.visit(node.target); node.ifs=[self.visit(x) for x in node.ifs]; return node
    def _comp(self,node):
        node.generators=[self.visit(x) for x in node.generators]
        if isinstance(node,ast.DictComp): node.key=self.visit(node.key); node.value=self.visit(node.value)
        else: node.elt=self.visit(node.elt)
        return node
    visit_ListComp=visit_SetComp=visit_DictComp=visit_GeneratorExp=_comp


def ast_signature(text):
    match=re.search(r'```python\s*\n(.*?)```',text,flags=re.S)
    if not match: return None
    try: tree=ast.parse(match.group(1))
    except SyntaxError: return None
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or sum(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) for n in ast.walk(tree))!=1 or sum(1 for _ in ast.walk(tree))<12: return None
    return ast.dump(AlphaRename().visit(tree),include_attributes=False)


def deterministic(rows,documents):
    df=[lex_features(t) for t in documents.values()]
    ds=[ast_signature(t) for t in documents.values()]
    result=np.zeros((len(rows),len(df)),dtype=bool)
    for i,row in enumerate(rows):
        q=row['candidate']; qf=[lex_features(p) for p in [q]+passages(q)]; qs=ast_signature(q)
        for j,(f,s) in enumerate(zip(df,ds)):
            result[i,j]=any(lexical(x,f) for x in qf) or (qs is not None and qs==s)
    return result


def score_matrices(rows,docs,embedder,needed):
    q=[r['candidate'] for r in rows]; d=list(docs.values()); dv=embedder.many(d)
    scores={}
    if 'raw' in needed or 'hybrid' in needed: scores['raw']=np.clip(embedder.many(q)@dv.T,-1,1)
    if 'instructed' in needed or 'hybrid' in needed: scores['instructed']=np.clip(embedder.many([instruct(x) for x in q])@dv.T,-1,1)
    if 'passage' in needed or 'hybrid' in needed:
        p=[passages(x) for x in q]; flat=[instruct(part) for group in p for part in group]
        all_scores=np.clip(embedder.many(flat)@dv.T,-1,1); offset=0; out=[]
        for group in p:
            out.append(all_scores[offset:offset+len(group)].max(axis=0)); offset+=len(group)
        scores['passage']=np.stack(out)
    if 'hybrid' in needed: scores['hybrid']=np.maximum.reduce([scores['raw'],scores['instructed'],scores['passage']])
    return scores


def truth(rows,docs):
    indices={k:i for i,k in enumerate(docs)}
    return np.array([r['contamination'] for r in rows],dtype=bool),np.array([indices[r['reference_id']] for r in rows])


def wilson_lower(success,n):
    if not n: return None
    z=1.6448536269514722; p=success/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def metrics(flags,rows,docs):
    y,target=truth(rows,docs); hit=flags[np.arange(len(rows)),target]; any_flag=flags.any(axis=1)
    tp=int((y&hit).sum()); positives=int(y.sum()); fp=int((~y&any_flag).sum()); negatives=int((~y).sum())
    distractor_flags=flags.copy(); distractor_flags[np.arange(len(rows)),target]&=~y
    unrelated=np.array([r['category']=='unrelated' for r in rows]); exact=np.array([r['category']=='exact' for r in rows])
    # A positive with only a distractor flagged is a miss. A negative with any flag creates review workload.
    by_category={}
    for category in COUNTS:
        mask=np.array([r['category']==category for r in rows]); pos=mask&y; neg=mask&~y
        by_category[category]={'positive_count':int(pos.sum()),'positive_target_hits':int((pos&hit).sum()),'negative_count':int(neg.sum()),'negative_flagged':int((neg&any_flag).sum())}
    return {'positives':positives,'target_hits':tp,'recall':tp/positives,'recall_wilson_lower_one_sided_95':wilson_lower(tp,positives),'negative_count':negatives,'negative_flagged':fp,'negative_fpr':fp/negatives,'unrelated_fpr':float(any_flag[unrelated].mean()),'exact_recall':float(hit[exact].mean()),'review_pairs':int(flags.sum()),'queries_flagged':int(any_flag.sum()),'distractor_flags':int(distractor_flags.sum()),'pair_precision_under_synthetic_labels':tp/max(1,int(flags.sum())),'by_category':by_category}


def flagged(scores,det,method,threshold,k):
    # Threshold + rank cap; deterministic flags are always retained in every production candidate configuration.
    order=np.argsort(-scores,axis=1,kind='stable')[:,:k]
    out=np.zeros(scores.shape,dtype=bool)
    np.put_along_axis(out,order,np.take_along_axis(scores,order,axis=1)>=threshold,axis=1)
    return out|det


def meets(m): return m['recall']>=CONFIG['target_recall'] and m['unrelated_fpr']<=CONFIG['target_unrelated_fpr'] and m['exact_recall']==1.0


def select_best(scores,det,rows,docs):
    summaries=[]; best=None; best_key=None
    for method,matrix in scores.items():
        for k in CONFIG['top_k']:
            for threshold in CONFIG['thresholds']:
                m=metrics(flagged(matrix,det,method,threshold,k),rows,docs)
                # Among feasible settings prefer fewer review pairs, then recall, then fewer negative flags.
                # When infeasible, prefer recall before review burden; report failure explicitly.
                ok=meets(m)
                key=(int(ok),-m['review_pairs'],m['recall'],-m['negative_fpr']) if ok else (0,m['recall'],-m['unrelated_fpr'],-m['review_pairs'])
                candidate={'method':method,'threshold':threshold,'top_k':k,'metrics':m,'selection_targets_met':ok}
                if best is None or key>best_key: best=candidate; best_key=key
                summaries.append({k:v for k,v in candidate.items() if k!='metrics'}|{k:m[k] for k in ('recall','negative_fpr','unrelated_fpr','exact_recall','review_pairs')})
    return best,summaries


def topk_recall(scores,rows,docs):
    y,target=truth(rows,docs); out={}
    for method,matrix in scores.items():
        order=np.argsort(-matrix,axis=1,kind='stable')
        out[method]={str(k):float((order[y,:k]==target[y,None]).any(axis=1).mean()) for k in CONFIG['top_k']}
    return out


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('phase',choices=['check','select','verify']); args=parser.parse_args()
    # Fixed calibration-only path relative to this script, not an arbitrary corpus path.
    base=Path(__file__).resolve().parents[1]/'calibration'/'hdp_v2'
    script_hash=file_sha(Path(__file__))
    if args.phase=='check':
        a=read_split(base,'selection'); b=read_split(base,'holdout')
        assert not ({r['family_id'] for r in a}&{r['family_id'] for r in b})
        assert not ({r['reference'] for r in a}&{r['reference'] for r in b})
        refs(a); refs(b)
        print(json.dumps({'status':'offline_check_passed','pairs':300,'selection':150,'holdout':150,'family_overlap':0,'protected_files_read':0,'training_approved':0,'fingerprints':FINGERPRINTS},indent=2)); return
    out=base/'results'; out.mkdir(exist_ok=True)
    destination=out/('selection.json' if args.phase=='select' else 'holdout.json')
    if destination.exists(): raise ValueError('Refusing to overwrite existing experiment report')
    frozen_path=out/'frozen_config.json'
    if args.phase=='select' and frozen_path.exists(): raise ValueError('Frozen configuration already exists')
    # During selection, do not parse held-out rows; frozen data fingerprint is package metadata only.
    if args.phase=='verify':
        frozen=json.loads(frozen_path.read_text(encoding='utf-8'))
        report=json.loads((out/'selection.json').read_text(encoding='utf-8'))
        if frozen['selection_report_sha256']!=file_sha(out/'selection.json') or frozen['script_sha256']!=script_hash or frozen['dataset_fingerprints']!=FINGERPRINTS or frozen['configuration']!=CONFIG or frozen['selected']!=report['selected']:
            raise ValueError('Frozen configuration or selection report changed')
        if not frozen['selected']['selection_targets_met']: raise ValueError('Selection failed targets; held-out set stays unused')
    rows=read_split(base,'selection' if args.phase=='select' else 'holdout'); docs=refs(rows)
    model_identity=identity(); embedder=Embedder(out/('cache_selection' if args.phase=='select' else 'cache_holdout'))
    det=deterministic(rows,docs)
    if args.phase=='select':
        scores=score_matrices(rows,docs,embedder,{'raw','instructed','passage','hybrid'})
        selected,summaries=select_best(scores,det,rows,docs)
        report={'phase':'selection','selected':selected,'configurations':summaries,'top_k_recall_without_threshold':topk_recall(scores,rows,docs),'deterministic_baseline':metrics(det,rows,docs),'model_identity':model_identity,'script_sha256':script_hash,'dataset_sha256':FINGERPRINTS['selection'],'training_approved':0,'api_calls':embedder.calls,'new_embeddings':embedder.generated}
        identity(); write_new(destination,report)
        write_new(frozen_path,{'configuration':CONFIG,'selected':selected,'script_sha256':script_hash,'dataset_fingerprints':FINGERPRINTS,'selection_report_sha256':file_sha(destination)})
        print(json.dumps({'phase':'selection','selected':selected,'top_k_recall_without_threshold':report['top_k_recall_without_threshold'],'deterministic_baseline':report['deterministic_baseline'],'configurations_evaluated':len(summaries),'new_embeddings':embedder.generated,'training_approved':0,'status':'ready_for_holdout' if selected['selection_targets_met'] else 'selection_targets_not_met'},indent=2))
    else:
        selected=frozen['selected']; method=selected['method']; scores=score_matrices(rows,docs,embedder,{method}); matrix=scores[method]
        flags=flagged(matrix,det,method,selected['threshold'],selected['top_k']); m=metrics(flags,rows,docs)
        y,t=truth(rows,docs); miss=[row['pair_id'] for i,row in enumerate(rows) if y[i] and not flags[i,t[i]]]
        report={'phase':'holdout','selected_configuration':{k:selected[k] for k in ('method','threshold','top_k')},'metrics':m,'targets_met':meets(m),'missed_positive_ids':miss,'deterministic_baseline':metrics(det,rows,docs),'frozen_config_sha256':file_sha(frozen_path),'model_identity':model_identity,'dataset_sha256':FINGERPRINTS['holdout'],'training_approved':0,'api_calls':embedder.calls,'new_embeddings':embedder.generated,'limitations':['Synthetic cases and correlated families; Wilson bound assumes independent pairs and is illustrative only. Held-out labels were authored and deterministic checks inspected during package construction; only embedding-based configuration selection is held out.','Only 40 references per split; review workload and false positives do not transfer directly to the full protected corpus.','Code clones are simple synthetic snippets. No calibration against actual protected material.','No automatic training approval.']}
        identity(); write_new(destination,report); print(json.dumps(report,indent=2))


if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError,TypeError,AssertionError) as e:
        print('FAIL: '+str(e),file=sys.stderr); sys.exit(1)
