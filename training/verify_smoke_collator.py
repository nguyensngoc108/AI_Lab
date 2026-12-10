"""CPU verification of actual smoke collator on frozen V3."""
import hashlib,json,statistics,sys
from pathlib import Path
from transformers import AutoTokenizer

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'training'))
from smoke_collator import encode_pair,pad_batch

path=root/'datasets/processed/ai_lab_smoke_final_candidate_v3.jsonl'
expected='07b8566b36647964f4f6c754105272f7691ce5dcc9aa53ee1b574e7c2326c4fb'
if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise SystemExit('dataset fingerprint mismatch')
rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
tokenizer=AutoTokenizer.from_pretrained(str(root/'training/adapters/gemma-4-12b-coding-smoke-v1'),local_files_only=True)
compiled=[encode_pair(tokenizer,row['messages'],1024) for row in rows]
lengths=[len(r['input_ids']) for r in compiled]
supervised=[r['supervised_tokens'] for r in compiled]
assert all(n>0 for n in supervised)
assert all(len(r['input_ids'])==len(r['labels'])==len(r['attention_mask']) for r in compiled)
assert all(any(label==-100 for label in r['labels']) for r in compiled)
for start in range(0,len(compiled),4):
    batch=pad_batch(compiled[start:start+4],tokenizer.pad_token_id)
    for example in batch:
        assert len(set(map(len,example.values())))==1
        assert all(label==-100 for label,attention in zip(example['labels'],example['attention_mask']) if attention==0)
        assert all(token==tokenizer.pad_token_id for token,attention in zip(example['input_ids'],example['attention_mask']) if attention==0)
try:
    encode_pair(tokenizer,rows[0]['messages'],1)
except ValueError as exc:
    assert 'no silent truncation' in str(exc)
else:raise AssertionError('truncation accepted')
try:
    encode_pair(tokenizer,[rows[0]['messages'][0],{'role':'assistant','content':''}],1024)
except ValueError:pass
else:raise AssertionError('empty supervised span accepted')
report={'dataset_sha256':expected,'tokenizer_config_sha256':hashlib.sha256((root/'training/adapters/gemma-4-12b-coding-smoke-v1/tokenizer_config.json').read_bytes()).hexdigest(),'records':len(rows),'verified':len(compiled),'max_length':1024,'length_min':min(lengths),'length_median':statistics.median(lengths),'length_p90':sorted(lengths)[int(.9*(len(lengths)-1))],'length_max':max(lengths),'supervised_min':min(supervised),'supervised_median':statistics.median(supervised),'supervised_max':max(supervised),'over_1024':sum(x>1024 for x in lengths),'padding':'passed','special_token_mask':'passed','truncation_rejected':'passed','empty_span_rejected':'passed','status':'cpu_collator_passed'}
out=root/'datasets/validation/ai_lab_smoke_collator_v3.json';out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
