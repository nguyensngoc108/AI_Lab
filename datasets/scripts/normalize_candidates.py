"""Read quarantined candidates; create non-training draft records, never promote."""
import argparse
import gzip
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
from collections import Counter

EXPECTED = {'dolly-15k-v1':250,'gsm8k-train':250,'oasst1-ready-en':300,'stackexchange-engineering-select':134}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()

def rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

class Plain(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.parts=[]; self.skip=0
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style'): self.skip+=1
        if tag in ('p','div','li','br','pre','h1','h2','h3','tr','blockquote'): self.parts.append('\n')
        if tag=='pre': self.parts.append('```\n')
        if tag=='img': self.parts.append('[image omitted]')
    def handle_endtag(self,tag):
        if tag in ('script','style'): self.skip=max(0,self.skip-1)
        if tag=='pre': self.parts.append('\n```\n')
        if tag in ('p','div','li','tr','blockquote'): self.parts.append('\n')
    def handle_data(self,data):
        if not self.skip: self.parts.append(data)

def plain(text):
    p=Plain(); p.feed(text); p.close(); return ''.join(p.parts).strip()

def msg(role,text):
    if not isinstance(text,str) or not text.strip(): raise ValueError('empty or invalid message')
    return {'role':role,'content':text.strip()}

def chain_for(record_id, messages):
    chain=[]; seen=set(); current=record_id
    while current is not None:
        if current in seen or current not in messages: raise ValueError('missing parent or cycle')
        seen.add(current); m=messages[current]; chain.append(m); current=m.get('parent_id')
    chain.reverse()
    if len(chain)%2 or not chain: raise ValueError('invalid conversation length')
    for i,m in enumerate(chain):
        if m.get('role')!=('prompter' if i%2==0 else 'assistant'): raise ValueError('invalid role sequence')
        if m.get('deleted') or m.get('lang')!='en' or m.get('synthetic'): raise ValueError('ineligible conversation message')
        if m.get('review_result') is False: raise ValueError('negative source review')
    return chain

def normalize(source,row,messages=None):
    flags=['license_and_provenance_review_pending','technical_quality_review_pending','contamination_review_pending','privacy_review_pending','masking_review_pending']
    if source=='dolly-15k-v1':
        user=row['instruction']; context=row.get('context','')
        if context: user+='\n\nContext:\n'+context
        turns=[msg('user',user),msg('assistant',row['response'])]
    elif source=='gsm8k-train':
        turns=[msg('user',row['question']),msg('assistant',row['answer'])]
    elif source=='oasst1-ready-en':
        chain=chain_for(row['record_id'],messages)
        if any(m.get('review_result') is None for m in chain): flags.append('missing_source_review')
        turns=[msg('user' if m['role']=='prompter' else 'assistant',m['text']) for m in chain]
    elif source=='stackexchange-engineering-select':
        turns=[msg('user',row['question_title']+'\n\n'+plain(row['question_body'])),msg('assistant',plain(row['answer_body']))]
        flags.extend(['question_and_answer_rights_review','html_conversion_review'])
        if not row.get('answer_link'): flags.append('answer_permalink_missing')
        if not row.get('question_author_name'): flags.append('question_author_not_in_candidate')
        if any(x in row['answer_body'] for x in ('â','ðŸ','ï»','\ufffd')): flags.append('possible_encoding_issue')
    else: raise ValueError('unexpected source')
    return turns,flags

def candidate_identity(source, row, seen):
    """Only known Dolly instruction-ID reuse is allowed; preserve full content identity."""
    rid = row.get('record_id')
    if not isinstance(rid, str) or not rid or row.get('source_id') != source:
        raise ValueError('Missing or mismatched record ID')
    content = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    fingerprint = hashlib.sha256(content.encode('utf-8')).hexdigest()
    key = (source, rid)
    previous = seen.setdefault(key, set())
    if source == 'dolly-15k-v1':
        instruction = row.get('instruction')
        if not isinstance(instruction, str) or hashlib.sha256(instruction.encode('utf-8')).hexdigest()[:20] != rid:
            raise ValueError('Dolly legacy instruction ID mismatch')
    elif previous:
        raise ValueError('Unexpected repeated record ID outside Dolly')
    duplicate = fingerprint in previous
    reused = bool(previous) and not duplicate
    previous.add(fingerprint)
    return fingerprint, duplicate, reused


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path.cwd()); a=p.parse_args(); root=a.root.resolve()
    q=root/'datasets/quarantine'; out=root/'datasets/processed/candidates_draft_v3.jsonl'; report=root/'datasets/validation/normalization_report_v3.json'
    if out.exists() or report.exists(): raise SystemExit('Refusing to overwrite existing outputs')
    if shutil.disk_usage(root).free < 31*1024**3: raise SystemExit('Insufficient storage reserve')
    paths=list(q.glob('*/*/candidate_index.jsonl'))
    if len(paths)!=4 or {x.parent.parent.name for x in paths}!=set(EXPECTED): raise SystemExit('Unexpected source coverage')
    drafts=[]; rejects=[]; counts=Counter(); fingerprints={}; ids={}; duplicate_count=0; reused_count=0
    for path in sorted(paths):
        source=path.parent.parent.name; revision=path.parent.name
        records=list(rows(path)); fingerprints[str(path.relative_to(root))]=digest(path)
        if len(records)!=EXPECTED[source]: raise SystemExit(f'Unexpected count: {source}')
        receipt=path.parent/'acquisition_receipt.json'; fingerprints[str(receipt.relative_to(root))]=digest(receipt)
        receipt_data=json.loads(receipt.read_text(encoding='utf-8'))
        if receipt_data.get('training_approved') is not False or receipt_data.get('source_id')!=source or receipt_data.get('revision')!=revision: raise SystemExit('Receipt boundary mismatch')
        if receipt_data['candidate_index']['sha256']!=digest(path): raise SystemExit('Candidate fingerprint mismatch')
        for item in receipt_data['files']:
            raw=path.parent/item['filename']
            if raw.resolve().parent!=path.parent.resolve() or not raw.is_file() or raw.stat().st_size!=int(item['bytes']) or digest(raw)!=item['sha256']: raise SystemExit('Raw artifact mismatch')
            fingerprints[str(raw.relative_to(root))]=digest(raw)
        messages=None
        if source=='oasst1-ready-en':
            raw=path.parent/'oasst1_ready.messages.jsonl.gz'; messages={m['message_id']:m for m in rows(raw)}
        for ordinal, row in enumerate(records, 1):
            rid=row.get('record_id')
            try: content_hash, duplicate, reused = candidate_identity(source, row, ids)
            except ValueError as exc: raise SystemExit(f'{source} record {ordinal}: {exc}')
            if duplicate:
                duplicate_count += 1
                rejects.append({'source_id':source,'record_id':rid,'candidate_ordinal':ordinal,'content_sha256':content_hash,'reason':'exact_duplicate_candidate'})
                continue
            reused_count += int(reused)
            try: turns,flags=normalize(source,row,messages)
            except (ValueError,KeyError,TypeError) as e:
                rejects.append({'source_id':source,'record_id':rid,'reason':str(e)}); continue
            provenance={'source_id':source,'revision':revision,'record_id':rid,'candidate_ordinal':ordinal,'content_sha256':content_hash,'source_group_id':source+':'+rid,'uri':None,'license_spdx':None,'attribution':None,'used_as':None,'candidate_index_sha256':fingerprints[str(path.relative_to(root))],'receipt_sha256':fingerprints[str(receipt.relative_to(root))]}
            if source=='stackexchange-engineering-select':
                provenance.update({k:row.get(k) for k in ('question_id','answer_id','question_link','answer_link','question_license','answer_license','author_name','author_link','site')})
            if messages is not None: provenance['message_ids']=[m['message_id'] for m in chain_for(rid,messages)]
            drafts.append({'schema_version':'ai-lab-training-v1','example_id':'draft-'+content_hash,'status':'draft','split':None,'domain':None,'skill_tags':[],'difficulty':None,'scenario_origin':'public_source','source_records':[provenance],'messages':turns,'answer_contract':None,'verification':None,'contamination':{'exact_match':None,'normalized_match':None,'semantic_max_similarity':None,'nearest_holdout_id':None,'scanner_version':None},'quality':{'rubric_version':'training-quality-v1','score':None,'hard_failures':[],'reviewers':[]},'pending_review':flags})
            counts[source]+=1
    for rel,h in fingerprints.items():
        if digest(root/rel)!=h: raise SystemExit('Input changed during processing')
    if len(drafts)+len(rejects)!=934: raise SystemExit('Accounting mismatch')
    out.parent.mkdir(parents=True,exist_ok=True); report.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as f:
        for d in drafts: f.write(json.dumps(d,ensure_ascii=False)+'\n')
    payload={'input_candidates':934,'draft_count':len(drafts),'excluded_count':len(rejects),'exact_duplicate_exclusions':duplicate_count,'additional_distinct_records_with_reused_ids':reused_count,'legacy_id_reuse_groups':sum(len(v)>1 for v in ids.values()),'drafts_by_source':dict(counts),'exclusions':rejects,'input_sha256':fingerprints,'draft_sha256':digest(out),'training_approved':0,'status':'draft_only','limitations':['Draft placeholders intentionally do not satisfy approval schema.','No rights, technical quality, privacy, semantic contamination or masking approval performed.','Protected evaluation content not read.']}
    with report.open('x',encoding='utf-8') as f: json.dump(payload,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in payload.items() if k not in ('input_sha256','exclusions')},indent=2))

if __name__=='__main__': main()
