"""Apply the three accepted refinements and semantic-family split correction."""
import hashlib, json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[2]
source=root/'datasets/processed/ai_lab_smoke_draft_v2.jsonl'
target=root/'datasets/processed/ai_lab_smoke_final_candidate_v3.jsonl'
rows=[json.loads(x) for x in source.read_text(encoding='utf-8').splitlines()]
assert len(rows)==64
def amend(n,old,new):
    text=rows[n-1]['messages'][1]['content'];assert old in text
    rows[n-1]['messages'][1]['content']=text.replace(old,new)
amend(36,'Python integers do not overflow, though extremely large untrusted inputs still need request-size limits.', 'Python integers do not overflow, but Python may enforce a configurable maximum decimal digit count for integer string conversion. Thus even a syntactically valid, extremely long token can raise `ValueError`; also limit input size before parsing.')
amend(41,'The explicit order makes selection deterministic among currently visible, unlocked rows.', 'The `ORDER BY` provides a local selection preference for rows visible to this statement; concurrent workers using `SKIP LOCKED` have no globally deterministic priority order. Locked rows are skipped, priorities may change, and observed claim order depends on transaction timing.')
amend(54,'It indicates that the Deployment controller currently has fewer available replicas than the Deployment requires.', 'It indicates that available replicas have fallen below the Deployment strategy’s minimum availability, generally desired replicas minus `maxUnavailable` during a rolling update. This condition can be healthy while fewer than the full desired count are available; check desired and available counts separately.')
assert rows[24]['split']=='dataset_validation' and rows[27]['split']=='train' and rows[29]['split']=='train'
rows[24]['split']='train'
rows[29]['split']='dataset_validation' # branch maintenance, distinct from service ownership
for n in (36,41,54):
    row=rows[n-1]
    content=json.dumps({'id':row['original_example_id'],'messages':row['messages'],'version':3},sort_keys=True,ensure_ascii=False).encode()
    row['example_id']='revision-v3-'+hashlib.sha256(content).hexdigest()
for row in rows:
    row['transformation']['quality_version']=3
    row['status']='draft';row['training_approved']=False
assert Counter(r['split'] for r in rows)=={'train':57,'dataset_validation':7}
assert len({r['example_id'] for r in rows})==64
assert len({r['original_example_id'] for r in rows})==64
target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8',newline='\n')
print(hashlib.sha256(target.read_bytes()).hexdigest())
