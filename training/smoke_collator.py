"""Gemma smoke dataset compiler and assistant-only padding collator."""
from __future__ import annotations

def encode_pair(tokenizer, messages, max_length: int):
    if [m['role'] for m in messages] != ['user', 'assistant']:
        raise ValueError('expected one user and one assistant turn')
    user, assistant = messages
    user_render = tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=False)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prefix = user_render + '<|turn>model\n'
    content = prefix + assistant['content']
    if not full.startswith(content):
        raise ValueError('unexpected template assistant boundary')
    prefix_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    content_ids = tokenizer(content, add_special_tokens=False)['input_ids']
    full_ids = tokenizer(full, add_special_tokens=False)['input_ids']
    if full_ids[:len(prefix_ids)] != prefix_ids or full_ids[:len(content_ids)] != content_ids:
        raise ValueError('token boundary mismatch')
    if len(full_ids) > max_length:
        raise ValueError(f'input length {len(full_ids)} exceeds {max_length}; no silent truncation')
    if len(content_ids) <= len(prefix_ids):
        raise ValueError('empty supervised content')
    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):len(content_ids)] + [-100] * (len(full_ids)-len(content_ids))
    assert len(labels) == len(full_ids)
    return {'input_ids':full_ids,'labels':labels,'attention_mask':[1]*len(full_ids),'supervised_tokens':len(content_ids)-len(prefix_ids)}

def pad_batch(examples, pad_token_id: int):
    if not examples or pad_token_id is None:
        raise ValueError('nonempty batch and pad token required')
    longest=max(len(x['input_ids']) for x in examples)
    result=[]
    for row in examples:
        gap=longest-len(row['input_ids'])
        result.append({'input_ids':row['input_ids']+[pad_token_id]*gap,'labels':row['labels']+[-100]*gap,'attention_mask':row['attention_mask']+[0]*gap})
    return result
