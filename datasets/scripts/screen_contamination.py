"""Isolated CPU-only preliminary lexical screening. No training approval."""
import argparse
import hashlib
import html
import json
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DRAFT = 'datasets/processed/candidates_draft_v3.jsonl'
DRAFT_HASH = '12b908c2f21341ba41adfbb4d58ffa31fbe8a69dd4866a38d398e8193828466b'
SUITES = {
    'general': ('evaluation/benchmarks/benchmark_v1.jsonl', '07930c6cb0278deab6be213cce5b216663e8f11783b0d6c0bc438cf06702e22c', 100),
    'architect': ('evaluation/architect_suite/architect_benchmark_v1.jsonl', None, 50),
    'development': ('evaluation/v3/development/development_v1.jsonl', 'f528253f61a80b7749ddb08b420c138f6ea2a098132b31ffc8b26704c7bcf03a', 80),
    'sealed': ('evaluation/v3/sealed_validation/sealed_validation_v1.jsonl', '28b0f744760c940ddfae6402155e27d38e3a3d354577288a062fa2cbc552690b', 48),
}
OUT = 'datasets/validation/lexical_screen_v3.json'
JACCARD = .72
CONTAINMENT = .80
MIN_SHINGLES = 8
SKIP = {'id','task_id','example_id','role','domain','category','difficulty','schema_version','version','sha256','source_id','split','status','tags','skill_tags'}

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def checked(path, expected):
    if not re.fullmatch(r'[0-9a-f]{64}', expected or '') or digest(path) != expected:
        raise ValueError('Fingerprint mismatch or missing trusted fingerprint')

def load(path):
    with path.open(encoding='utf-8') as f:
        result = [json.loads(line) for line in f if line.strip()]
    if not all(isinstance(x,dict) for x in result): raise ValueError('Invalid JSONL record')
    return result

def normalize(s):
    return ' '.join(re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',html.unescape(s)).lower()).split())

def shingles(words,n):
    return frozenset(tuple(words[i:i+n]) for i in range(len(words)-n+1))

def text_fields(obj):
    if isinstance(obj,str):
        if obj.strip(): yield obj
    elif isinstance(obj,list):
        for x in obj: yield from text_fields(x)
    elif isinstance(obj,dict):
        for key,val in obj.items():
            if key.lower() not in SKIP: yield from text_fields(val)

def segments(parts):
    parts = list(dict.fromkeys(x.strip() for x in parts if x.strip()))
    if len(parts)>1: parts.append('\n'.join(parts))
    return parts

def features(s):
    norm=normalize(s); words=norm.split()
    return s, norm, frozenset().union(*(shingles(words,n) for n in (1,2,3))), shingles(words,5)

def compare(a,b):
    if a[0]==b[0]: return 'exact',1.0
    if a[1] and a[1]==b[1]: return 'normalized',1.0
    if not a[1] or not b[1]: return None
    common=len(a[3]&b[3]); smaller=min(len(a[3]),len(b[3]))
    if smaller>=MIN_SHINGLES and common/smaller>=CONTAINMENT: return 'containment',common/smaller
    # Ignore very short generic fragments for fuzzy matching only.
    if min(len(a[2]),len(b[2]))>=MIN_SHINGLES:
        common=len(a[2]&b[2]); union=len(a[2])+len(b[2])-common
        if common/union>=JACCARD: return 'lexical',common/union
    return None

def draft_parts(row):
    if row.get('status')!='draft' or not isinstance(row.get('messages'),list) or not row['messages']:
        raise ValueError('Invalid draft boundary')
    parts=[]
    for m in row['messages']:
        if not isinstance(m,dict) or not isinstance(m.get('content'),str) or not m['content'].strip(): raise ValueError('Invalid message')
        parts.append(m['content'])
    return segments(parts)

def scan(root, architect_hash):
    root=root.resolve(); paths={}; counts={}; protected=[]
    if shutil.disk_usage(root).free<30*1024**3: raise ValueError('Storage reserve breached')
    paths[DRAFT]=DRAFT_HASH; checked(root/DRAFT,DRAFT_HASH)
    drafts=load(root/DRAFT)
    if len(drafts)!=929 or len({r.get('example_id') for r in drafts})!=929 or any(not re.fullmatch(r'draft-[0-9a-f]{64}',str(r.get('example_id',''))) for r in drafts): raise ValueError('Unexpected draft count or IDs')
    for suite,(rel,expected,count) in SUITES.items():
        expected=expected or architect_hash; checked(root/rel,expected); paths[rel]=expected
        records=load(root/rel)
        if len(records)!=count: raise ValueError('Unexpected protected count: '+suite)
        counts[suite]=count
        for row in records:
            parts=segments(text_fields(row))
            if not parts or not any(normalize(p) for p in parts): raise ValueError('Missing protected text: '+suite)
            protected.extend((suite,features(p)) for p in parts)
    # Index exact/normalized matches and token postings; no protected text leaves process.
    exact=defaultdict(set); normalized=defaultdict(set); postings=defaultdict(set)
    for i,(suite,f) in enumerate(protected):
        exact[f[0]].add(i)
        if f[1]: normalized[f[1]].add(i)
        for token in f[2]: postings[token].add(i)
    flags=[]; by_kind=Counter()
    for row in drafts:
        matches={}
        for part in draft_parts(row):
            a=features(part)
            indices=exact.get(a[0],set()) | normalized.get(a[1],set())
            for token in a[2]: indices.update(postings.get(token,()))
            for i in indices:
                suite,b=protected[i]; match=compare(a,b)
                if match:
                    kind,score=match; k=(suite,kind); matches[k]=max(matches.get(k,0),score)
        if matches:
            kinds={kind for _,kind in matches}; by_kind.update(kinds)
            flags.append({'example_id':row['example_id'],'disposition':'hold_for_review','signals':[{'suite':suite,'kind':kind,'score':round(score,6)} for (suite,kind),score in sorted(matches.items())]})
    for rel,h in paths.items(): checked(root/rel,h)
    return {'scanner_version':'lexical-preflight-v1','draft_count':len(drafts),'protected_task_counts':counts,'protected_segment_count':len(protected),'fingerprints':paths,'thresholds':{'jaccard_1_to_3_grams':JACCARD,'containment_5_grams':CONTAINMENT,'minimum_shingles':MIN_SHINGLES,'calibration':'provisional_not_empirically_calibrated'},'flagged_count':len(flags),'no_lexical_flag_count':len(drafts)-len(flags),'flagged_by_kind':dict(by_kind),'flags':flags,'training_approved':0,'status':'preliminary_lexical_only','limitations':['Four task files only; separate rubrics, baseline responses, derivatives and other protected material not comprehensively scanned.','No semantic embedding or code-specific AST scan performed.','No quality, privacy, rights, or masking approval.','Unflagged does not establish absence of contamination.','Final unseen not available; future check required.']}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--architect-frozen-sha256',required=True,help='Hash independently verified against pre-existing frozen metadata'); a=p.parse_args()
    try:
        out=a.root/OUT
        if out.exists(): raise ValueError('Refusing to overwrite report')
        report=scan(a.root,a.architect_frozen_sha256.lower())
        with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2)
        print(json.dumps({k:v for k,v in report.items() if k not in ('flags','fingerprints')},indent=2))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        # Do not print arbitrary exception text (could contain protected content).
        print('FAIL: scanner aborted; no approval issued. Error type: '+type(exc).__name__)
        return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
