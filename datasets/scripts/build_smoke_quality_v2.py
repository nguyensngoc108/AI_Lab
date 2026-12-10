"""Version the smoke draft with targeted corrections and CPU review metadata."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'datasets/processed/ai_lab_smoke_draft_v1.jsonl'
OUT = ROOT / 'datasets/processed/ai_lab_smoke_draft_v2.jsonl'
REPORT = ROOT / 'datasets/validation/ai_lab_smoke_quality_v2.json'
rows = [json.loads(x) for x in BASE.read_text(encoding='utf-8').splitlines()]
assert len(rows) == 64

def replace(n, old, new):
    answer = rows[n-1]['messages'][1]['content']
    assert old in answer, (n, old)
    rows[n-1]['messages'][1]['content'] = answer.replace(old, new)

replace(36, '    total = 0', '    # Grammar per token: optional ASCII sign, then one or more ASCII digits.\n    import re\n    total = 0')
replace(36, '        try:\n            value = int(token, 10)', '        if re.fullmatch(r"[+-]?[0-9]+", token) is None:\n            raise ValueError(f"token {position} violates ASCII integer grammar: {token!r}")\n        try:\n            value = int(token, 10)')
replace(36, 'Python integers do not overflow', 'Python `int(token, 10)` alone also accepts single underscores between digits and Unicode decimal digits; the full-match check intentionally rejects both. Python integers do not overflow')
replace(37, 'This function deliberately lets those informative exceptions propagate', 'Python JSON decoding accepts `NaN`, `Infinity`, and `-Infinity` by default and silently keeps the last value when an object repeats a name. Therefore this example validates the top-level type but is not a strict RFC JSON validator. For strict input, pass a `parse_constant` callback that raises `ValueError` and an `object_pairs_hook` that rejects duplicate keys at every object level; test both paths. This function deliberately lets those informative exceptions propagate')
replace(38, 'expected connection memory, and a safety margin', 'other MySQL global allocations (including caches and replication structures), measured peak concurrent connection memory including per-session and per-operation buffers, and a safety margin')
replace(41, 'The explicit order makes selection deterministic among currently visible, unlocked rows.', 'Assume short READ COMMITTED claim transactions and a stable primary key. The order is deterministic only for the visible, unlocked snapshot: concurrent changes to mutable priority can reorder eligibility, and stronger isolation can produce serialization failures requiring whole-transaction retry. The explicit order makes selection deterministic among currently visible, unlocked rows.')
replace(41, 'Define lease expiry and recovery for workers that crash after claiming.', 'Define a lease deadline and a monotonically increasing claim generation. A reclaimer may return expired jobs to pending, but a stale worker must include its generation in completion writes so it cannot commit after reassignment. Clock and renewal policy require testing.')
replace(41, 'a database claim alone cannot guarantee exactly-once external side effects.', 'a database claim alone cannot guarantee exactly-once external side effects; an outbox only makes the database state and event record atomic, while delivery consumers still need deduplication or idempotency.')
replace(42, 'On PostgreSQL versions that support it,', 'On PostgreSQL 15 or later,')
replace(42, 'a partial unique index can enforce that subset, for example a unique index on `tenant_id` with `WHERE external_code IS NULL`, alongside the ordinary unique constraint for non-null codes.', 'a partial unique index can enforce that subset, for example a unique index on `tenant_id` with `WHERE external_code IS NULL`, alongside the ordinary unique constraint for non-null codes. This alternative assumes `tenant_id` is NOT NULL; otherwise PostgreSQL default unique semantics allow multiple NULL tenant keys, so enforce tenant non-nullness or use an explicit policy for that case.')
replace(54, 'progress deadlines, disruption budgets, and cluster headroom.', 'progress deadlines and cluster headroom. PodDisruptionBudgets constrain applicable voluntary eviction operations; they do not constrain Deployment-controlled rolling upgrades. Inspect them only when diagnosing an eviction path such as node draining.')

terms = {
 'oasst1-ready-en': ('Apache-2.0', 'https://huggingface.co/datasets/OpenAssistant/oasst1', 'OpenAssistant OASST1 contributors; retain Apache-2.0 license and NOTICE', 'fact_reference'),
 'dolly-15k-v1': ('CC-BY-SA-3.0', 'https://huggingface.co/datasets/databricks/databricks-dolly-15k', 'Databricks, Inc. (2023); CC BY-SA 3.0; preserve attribution and ShareAlike obligations', 'fact_reference'),
 'gsm8k-train': ('MIT', 'https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data', 'OpenAI (2021), GSM8K; retain repository MIT notice; train split only', 'structure_reference'),
}
validation_ids = {3, 12, 25, 36, 42, 51, 58}
privacy_flags = []
for n, row in enumerate(rows, 1):
    src = row['source_records'][0]
    sid = src['source_id']
    if sid == 'stackexchange-engineering-select':
        ql, al = src.get('question_license'), src.get('answer_license')
        assert ql and al and src.get('question_link') and src.get('author_name')
        src['license_spdx'] = al
        src['uri'] = src['question_link']
        src['attribution'] = f"Question: {src['question_link']} ({ql}); answer {src['answer_id']} by {src['author_name']} ({src.get('author_link')}); answer {al}. Preserve both versioned licenses and ShareAlike terms."
        src['used_as'] = 'fact_reference'
        src['license_review_status'] = 'metadata_verified_third_party_content_pending'
    else:
        license_id, uri, attribution, usage = terms[sid]
        src.update(license_spdx=license_id, uri=uri, attribution=attribution, used_as=usage)
        src['license_review_status'] = 'dataset_terms_verified_record_rights_pending'
    row['skill_tags'] = [row['domain'], 'technical_reasoning']
    if row['domain'] in ('database', 'cloud_devops', 'architecture', 'backend'):
        row['skill_tags'].append('engineering_tradeoffs')
    if row['domain'] == 'general_reasoning':
        row['skill_tags'].append('worked_calculation')
    row['difficulty'] = 'introductory' if row['domain'] == 'general_reasoning' else ('advanced' if row['domain'] in ('database','cloud_devops') else 'intermediate')
    row['answer_contract'] = {'assumptions': [], 'reasoning_summary_required': True, 'alternatives_required': 0, 'failure_modes_required': [], 'verification_type': 'calculation' if row['domain']=='general_reasoning' else 'review', 'uncertainty_expected': row['domain'] != 'general_reasoning'}
    row['split'] = 'dataset_validation' if n in validation_ids else 'train'
    row['transformation']['quality_version'] = 2
    row['quality']['privacy_safety_review'] = 'manual_screen_no_obvious_PII_secret_or_actionable_harm; independent_review_pending'
    row['pending_review'] = list(dict.fromkeys(row['pending_review'] + ['per_record_rights_and_attribution_disposition', 'independent_privacy_safety_review']))
    text = '\n'.join(m['content'] for m in row['messages'])
    if re.search(r'-----BEGIN (?:RSA|OPENSSH|EC) PRIVATE KEY-----|\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b', text):
        privacy_flags.append(n)
    payload = json.dumps({'id':row['original_example_id'],'messages':row['messages'],'version':2}, sort_keys=True, ensure_ascii=False).encode()
    row['example_id'] = 'revision-v2-' + hashlib.sha256(payload).hexdigest()

assert not privacy_flags, privacy_flags
assert len({r['example_id'] for r in rows}) == 64
assert len({r['original_example_id'] for r in rows}) == 64
assert all(r['training_approved'] is False and r['status']=='draft' for r in rows)
groups=defaultdict(set)
for row in rows: groups[row['source_records'][0]['source_group_id']].add(row['split'])
assert all(len(v)==1 for v in groups.values())
OUT.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8', newline='\n')
hash_file=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report={'status':'draft_pending_gates','base_sha256':hash_file(BASE),'v2_sha256':hash_file(OUT),'records':64,'corrections':[36,37,38,41,42,54],'split_counts':dict(Counter(r['split'] for r in rows)),'source_counts':dict(Counter(r['source_records'][0]['source_id'] for r in rows)),'privacy_pattern_flags':privacy_flags,'source_family_split_violations':0,'training_approved':False,'limits':['Per-record third-party rights and ShareAlike disposition pending','Independent privacy and technical review pending','Contamination and masking pending','Execution tests pending restricted Docker']}
REPORT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
