"""CPU-only structural and static validation of versioned smoke draft."""
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[2]
base=root/'datasets/processed/ai_lab_smoke_draft_v1.jsonl'
new=root/'datasets/processed/ai_lab_smoke_draft_v2.jsonl'
report_path=root/'datasets/validation/ai_lab_smoke_static_v2.json'
old=[json.loads(s) for s in base.read_text(encoding='utf-8').splitlines()]
rows=[json.loads(s) for s in new.read_text(encoding='utf-8').splitlines()]
fail=[]
assert len(old)==len(rows)==64
corrected={36,37,38,41,42,54}
blocks=0
for n,(a,b) in enumerate(zip(old,rows),1):
    for field in ('original_example_id','domain','scenario_origin'):
        if a[field]!=b[field]:fail.append(f'{n}: changed {field}')
    original_source=dict(a['source_records'][0]); enriched_source=dict(b['source_records'][0])
    for field,value in original_source.items():
        if enriched_source.get(field)!=value and value is not None:fail.append(f'{n}: changed provenance {field}')
    if a['messages'][0]!=b['messages'][0]:fail.append(f'{n}: changed user prompt')
    if n not in corrected and a['messages'][1]!=b['messages'][1]:fail.append(f'{n}: unsolicited answer change')
    if n in corrected and a['messages'][1]==b['messages'][1]:fail.append(f'{n}: correction absent')
    if [m['role'] for m in b['messages']]!=['user','assistant']:fail.append(f'{n}: invalid roles')
    if b['training_approved'] or b['status']!='draft':fail.append(f'{n}: approved')
    if not b['source_records'][0].get('uri') or not b['source_records'][0].get('license_spdx') or not b['source_records'][0].get('attribution') or not b['source_records'][0].get('used_as'):fail.append(f'{n}: incomplete source terms')
    if not b['skill_tags'] or not b['difficulty'] or not b['answer_contract']:fail.append(f'{n}: incomplete pedagogical metadata')
    for code in re.findall(r'```python\s*\n(.*?)```',b['messages'][1]['content'],re.S|re.I):
        blocks+=1
        try:ast.parse(code)
        except SyntaxError as e:fail.append(f'{n}: syntax {e}')
assert len({r['example_id'] for r in rows})==64
assert len({r['original_example_id'] for r in rows})==64
assert Counter(r['split'] for r in rows)=={'train':57,'dataset_validation':7}
assert blocks==8
report={'result':'passed_with_pending_gates' if not fail else 'failed','records':64,'targeted_corrections':sorted(corrected),'python_ast_blocks_passed':blocks,'failures':fail,'sha256':hashlib.sha256(new.read_bytes()).hexdigest(),'limits':['AST is not execution','No protected corpus read','Independent quality, rights, privacy, contamination, and masking remain pending']}
report_path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
if fail:raise SystemExit(1)
