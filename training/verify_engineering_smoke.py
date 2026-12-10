"""CPU-only static and actual-collator checks for synthetic engineering smoke v2."""
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'training'))
from smoke_collator import encode_pair, pad_batch

path = root / 'datasets/processed/engineering_smoke_synthetic_v2.jsonl'
expected = 'c9413ea2620f809b48b92c64eeed8305893ddf26aa04072a6423de6813458d89'
assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
assert len(rows) == 16 and len({r['example_id'] for r in rows}) == 16
assert sum(r['split'] == 'train' for r in rows) == 12
assert sum(r['split'] == 'dataset_validation' for r in rows) == 4
families = defaultdict(set)
for row in rows:
    families[row['provenance']['family_id']].add(row['split'])
    assert row['status'] == 'draft' and row['training_approved'] is False
    assert not row['source_records'] and row['provenance']['external_source_used'] is False
    assert row['rights']['third_party_source'] is False
    assert [m['role'] for m in row['messages']] == ['user', 'assistant']
    assert all(m['content'].strip() and '```' not in m['content'] for m in row['messages'])
    assert not any(s in json.dumps(row).lower() for s in ('@gmail.', 'api_key=', 'private key', 'password='))
assert len(families) == 8 and all(len(splits) == 1 for splits in families.values())

answers = {r['example_id']: r['messages'][1]['content'] for r in rows}
expected_calculations = {
    'capacity-1': '5×3=15', 'capacity-2': '30/3=10',
    'replicas-1': '3−1=2', 'replicas-2': '2×40=80',
    'inventory-1': '18−5=13', 'inventory-2': '13−15=−2',
    'pagination-1': 'ceiling(23/10)=3', 'pagination-2': '2×10=20',
    'budgets-1': '200−30−90=80', 'budgets-2': '30+90+100=220',
    'classification-1': '18/20=0.90', 'classification-2': '18/24=0.75',
}
for suffix, expression in expected_calculations.items():
    assert expression in answers['eng-smoke-v1-' + suffix]
assert 5 * 3 > 12 and 4 * 3 == 12
assert (30 / (5 * 3 - 12)) == 10
assert 3 - 1 == 2 and (3 - 1) * 40 == 80
assert 18 - 5 == 13 and 13 - 15 < 0
assert (23 + 10 - 1) // 10 == 3 and 2 * 10 == 20
assert 200 - 30 - 90 == 80 and 30 + 90 + 100 > 200
assert 18 / 20 == .9 and 18 / 24 == .75

tokenizer_dir = root / 'training/adapters/gemma-4-12b-coding-smoke-v1'
tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
compiled = [encode_pair(tokenizer, r['messages'], 1024) for r in rows]
lengths = [len(r['input_ids']) for r in compiled]
supervised = [r['supervised_tokens'] for r in compiled]
assert all(n > 0 and n <= 1024 for n in lengths)
assert all(n > 0 for n in supervised)
assert all(len(r['input_ids']) == len(r['labels']) == len(r['attention_mask']) for r in compiled)
assert all(any(label == -100 for label in r['labels']) for r in compiled)
for start in range(0, len(compiled), 4):
    batch = pad_batch(compiled[start:start + 4], tokenizer.pad_token_id)
    for example in batch:
        assert len(set(map(len, example.values()))) == 1
        assert all(label == -100 for label, mask in zip(example['labels'], example['attention_mask']) if mask == 0)
        assert all(token == tokenizer.pad_token_id for token, mask in zip(example['input_ids'], example['attention_mask']) if mask == 0)
try:
    encode_pair(tokenizer, rows[0]['messages'], 1)
except ValueError as exc:
    assert 'no silent truncation' in str(exc)
else:
    raise AssertionError('truncation accepted')
try:
    encode_pair(tokenizer, [rows[0]['messages'][0], {'role': 'assistant', 'content': ''}], 1024)
except ValueError:
    pass
else:
    raise AssertionError('empty supervised span accepted')

report = {
    'dataset_sha256': expected, 'records': len(rows), 'train': 12, 'validation': 4,
    'scenario_families': len(families), 'family_crossings': 0,
    'static_calculations_checked': len(expected_calculations), 'static_calculations_passed': len(expected_calculations),
    'privacy_safety_pattern_flags': 0, 'executable_code_blocks': 0,
    'tokenizer_config_sha256': hashlib.sha256((tokenizer_dir / 'tokenizer_config.json').read_bytes()).hexdigest(),
    'collator_verified': len(compiled), 'length_min': min(lengths), 'length_median': statistics.median(lengths),
    'length_p90': sorted(lengths)[int(.9 * (len(lengths) - 1))], 'length_max': max(lengths),
    'supervised_min': min(supervised), 'supervised_max': max(supervised),
    'padding': 'passed', 'special_token_mask': 'passed', 'truncation_rejected': 'passed',
    'empty_span_rejected': 'passed', 'training_approved': False,
}
out = root / 'datasets/validation/engineering_smoke_v2_cpu_validation.json'
out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
