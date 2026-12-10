"""Local inventory validation; no evaluation content emitted."""
import hashlib,json,re,os
from pathlib import Path
SNAP='datasets/validation/protected_inventory_snapshot_v1.json'
SNAP_HASH='a59c7cdf7bfa3cf82c383d1b714002f5a36a2709fa8636da9f6b2696cce7cf69'
TRUSTED={
'evaluation/benchmarks/benchmark_v1.jsonl':'07930c6cb0278deab6be213cce5b216663e8f11783b0d6c0bc438cf06702e22c',
'evaluation/architect_suite/architect_benchmark_v1.jsonl':'af00b11a993afe1512209da402aec57e94fee77918087be78cb4e78fbb1e80fd',
'evaluation/v3/development/development_v1.jsonl':'f528253f61a80b7749ddb08b420c138f6ea2a098132b31ffc8b26704c7bcf03a',
'evaluation/v3/sealed_validation/sealed_validation_v1.jsonl':'28b0f744760c940ddfae6402155e27d38e3a3d354577288a062fa2cbc552690b'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(p,h):
    if not re.fullmatch('[0-9a-f]{64}',h) or sha(p)!=h: raise ValueError('fingerprint mismatch')
def classify(rel):
    if rel in TRUSTED or rel.endswith('benchmark_pilot_v1.jsonl'): return 'task'
    if '/baseline/' in rel or '/architect_baseline/' in rel: return 'historical'
    if '/reports/' in rel: return 'derivative'
    return 'ancillary'
def safe(root,rel):
    p=root/rel
    if not p.resolve().is_relative_to(root) or any(x.is_symlink() for x in [p,*p.parents] if x!=root and x.is_relative_to(root)): raise ValueError('unsafe path')
    return p
def inventory(root):
    root=root.resolve(); checked(root/SNAP,SNAP_HASH)
    rows=json.loads((root/SNAP).read_text(encoding='utf-8-sig')); out={}
    if len(rows)!=73: raise ValueError('inventory count')
    for r in rows:
        rel=r['RelativePath'].replace('\\','/'); h=r['SHA256'].lower()
        if not rel.startswith('evaluation/') or '..' in rel.split('/') or rel in out or ':' in rel: raise ValueError('inventory path')
        p=safe(root,rel); checked(p,h)
        if p.stat().st_size!=r['Bytes']: raise ValueError('size mismatch')
        out[rel]={'sha256':h,'bytes':r['Bytes'],'class':classify(rel)}
    actual={p.relative_to(root).as_posix() for p in (root/'evaluation').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix.lower()!='.pyc'}
    if actual!=set(out): raise ValueError('inventory drift')
    for rel,h in TRUSTED.items():
        if out[rel]['sha256']!=h: raise ValueError('historical integrity mismatch')
    return out
if __name__=='__main__':
    try:
        from collections import Counter
        rows=inventory(Path.cwd()); print(json.dumps({'status':'inventory_verified','artifacts':len(rows),'classes':dict(Counter(x['class'] for x in rows.values())),'training_approved':0},indent=2))
    except Exception as e:
        print('FAIL: '+type(e).__name__); raise SystemExit(1)
