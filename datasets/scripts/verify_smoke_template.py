"""CPU-only Gemma template and assistant-span preflight; does not load a model."""
import hashlib,json
from pathlib import Path
from transformers import AutoTokenizer

root=Path(__file__).resolve().parents[2]
dataset=root/'datasets/processed/ai_lab_smoke_final_candidate_v3.jsonl'
tokenizer_path=root/'training/adapters/gemma-4-12b-coding-smoke-v1'
rows=[json.loads(s) for s in dataset.read_text(encoding='utf-8').splitlines()]
tok=AutoTokenizer.from_pretrained(str(tokenizer_path),local_files_only=True)
fail=[]; supervised=[]
for i,row in enumerate(rows,1):
    user,assistant=row['messages']
    user_render=tok.apply_chat_template([user],tokenize=False,add_generation_prompt=False)
    full=tok.apply_chat_template([user,assistant],tokenize=False,add_generation_prompt=False)
    prefix=user_render+'<|turn>model\n'
    if not full.startswith(prefix):fail.append(f'{i}: rendered prefix mismatch');continue
    if not full[len(prefix):].startswith(assistant['content']):fail.append(f'{i}: assistant content mismatch');continue
    content_end=prefix+assistant['content']
    prefix_ids=tok(prefix,add_special_tokens=False)['input_ids']
    content_ids=tok(content_end,add_special_tokens=False)['input_ids']
    full_ids=tok(full,add_special_tokens=False)['input_ids']
    if full_ids[:len(prefix_ids)]!=prefix_ids:fail.append(f'{i}: token prefix mismatch');continue
    if full_ids[:len(content_ids)]!=content_ids:fail.append(f'{i}: content token boundary mismatch');continue
    labels=[-100]*len(prefix_ids)+full_ids[len(prefix_ids):len(content_ids)]+[-100]*(len(full_ids)-len(content_ids))
    if not any(x!=-100 for x in labels):fail.append(f'{i}: no assistant tokens')
    supervised.append(len(content_ids)-len(prefix_ids))
report={'dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),'tokenizer_config_sha256':hashlib.sha256((tokenizer_path/'tokenizer_config.json').read_bytes()).hexdigest(),'records':len(rows),'passed':len(rows)-len(fail),'failures':fail,'supervised_token_min':min(supervised) if supervised else None,'supervised_token_max':max(supervised) if supervised else None,'scope':'CPU template render and prefix masking only; training collator integration pending'}
path=root/'datasets/validation/ai_lab_smoke_template_v3.json';path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
if fail:raise SystemExit(1)
