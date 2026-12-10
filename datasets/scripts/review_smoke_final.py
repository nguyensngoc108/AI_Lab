"""CPU-only record ledger, split proximity, and provenance checks."""
import ast,hashlib,json,re,unicodedata
from collections import Counter,defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[2]
v2=[json.loads(s) for s in (root/'datasets/processed/ai_lab_smoke_draft_v2.jsonl').read_text(encoding='utf-8').splitlines()]
path=root/'datasets/processed/ai_lab_smoke_final_candidate_v3.jsonl'
rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
assert len(rows)==len(v2)==64
changed=[]; moved=[];ledger=[];issues=[]
for n,(a,b) in enumerate(zip(v2,rows),1):
    if a['messages'][1]!=b['messages'][1]:changed.append(n)
    if a['split']!=b['split']:moved.append(n)
    if a['messages'][0]!=b['messages'][0] or a['original_example_id']!=b['original_example_id']:issues.append(f'{n}: source prompt/id changed')
    src=b['source_records'][0]
    if src.get('license_spdx') not in ('CC-BY-SA-2.5','CC-BY-SA-3.0','CC-BY-SA-4.0','Apache-2.0','MIT'):issues.append(f'{n}: unrecognized license')
    text='\n'.join(m['content'] for m in b['messages'])
    flags=[]
    for label,pattern in [('email',r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b'),('private_key',r'-----BEGIN (?:RSA|OPENSSH|EC) PRIVATE KEY-----'),('credential',r'\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b')]:
        if re.search(pattern,text):flags.append(label)
    if flags:issues.append(f'{n}: privacy flags {flags}')
    blocks=re.findall(r'```python\s*\n(.*?)```',b['messages'][1]['content'],re.S|re.I)
    for block in blocks:ast.parse(block)
    ledger.append({'record':n,'original_example_id':b['original_example_id'],'source_group_id':src['source_group_id'],'source_uri':src['uri'],'license':src['license_spdx'],'question_license':src.get('question_license'),'answer_license':src.get('answer_license'),'author':src.get('author_name'),'usage':src['used_as'],'split':b['split'],'privacy_safety_findings':flags,'rights_status':src['license_review_status'],'manual_disposition':'no_obvious_blocker_for_private_local_research; third_party_and_distribution_review_pending' if src['source_id']=='stackexchange-engineering-select' else 'dataset_terms_recorded; independent_rights_review_pending'})
assert changed==[36,41,54] and moved==[25,30]
assert Counter(r['split'] for r in rows)=={'train':57,'dataset_validation':7}
assert len({r['example_id'] for r in rows})==64
assert len({r['original_example_id'] for r in rows})==64
groups=defaultdict(set)
for r in rows:groups[r['source_records'][0]['source_group_id']].add(r['split'])
assert all(len(v)==1 for v in groups.values())
def words(s):return set(re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKC',s).lower()))
proximity=[]
for i,r in enumerate(rows):
    if r['split']!='dataset_validation':continue
    a=words(r['messages'][0]['content']);best=(0,None)
    for j,t in enumerate(rows):
        if t['split']!='train':continue
        b=words(t['messages'][0]['content']);score=len(a&b)/len(a|b) if a|b else 0
        if score>best[0]:best=(score,j+1)
    proximity.append({'validation_record':i+1,'nearest_train_record':best[1],'word_jaccard':round(best[0],4)})
report={'result':'passed_with_pending_rights_review' if not issues else 'failed','candidate_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'changed_answers':changed,'moved_split_records':moved,'license_counts':dict(Counter(r['source_records'][0]['license_spdx'] for r in rows)),'split_counts':dict(Counter(r['split'] for r in rows)),'source_group_crossings':0,'validation_question_nearest_train':proximity,'issues':issues,'records':ledger}
out=root/'datasets/validation/ai_lab_smoke_final_review_v3.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))
if issues:raise SystemExit(1)
