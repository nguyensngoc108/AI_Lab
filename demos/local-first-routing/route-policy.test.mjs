import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {copyFileSync,mkdirSync,mkdtempSync,readdirSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {baseSha256,compileProposal,fixtureProposal,task} from './pipeline/proposal.mjs';

function fixture() {
  const dir=mkdtempSync(join(tmpdir(),'claire-policy-'));
  mkdirSync(join(dir,'pipeline'));
  for(const f of ['route.mjs','pipeline/proposal.mjs']) copyFileSync(join(import.meta.dirname,f),join(dir,f));
  return { dir, cli(args,code=0) {
    const p=spawnSync(process.execPath,[join(dir,'route.mjs'),...args],{encoding:'utf8',timeout:10000});
    assert.ifError(p.error);assert.equal(p.status,code,p.stderr);
    return p.stdout?JSON.parse(p.stdout):null;
  }};
}
test('readiness block and wrong-job approval never dispatch either model',()=>{
  const {dir,cli}=fixture();
  const a=cli(['run','one','memory_block']),b=cli(['run','two','offline']);
  assert.equal(a.status,'awaiting_codex_approval');assert.notEqual(a.scope,b.scope);
  assert.deepEqual(a.calls,{qwen:0,codex:0});
  assert.equal(cli(['approve','two',a.scope]).status,'approval_denied');
  assert.deepEqual(cli(['status','two']),b);
  assert(!readdirSync(dir).some(f=>f.startsWith('job-')));
});
test('uncertain local attempt stays pending and cannot offer the cloud',()=>{
  const {cli}=fixture();cli(['run','one','uncertain'],77);
  const first=cli(['recover','one']);
  assert.equal(first.status,'pending_qwen');assert.equal(first.scope,null);
  assert.deepEqual(first.calls,{qwen:1,codex:0});
  assert.deepEqual(cli(['run','one','uncertain']),first);
});
test('the proposal contract rejects wrong source, extra keys and duplicate keys',()=>{
  const good=fixtureProposal('multiply');
  assert.equal(compileProposal(good).expression,'unit * quantity');
  for(const raw of [good.replace(baseSha256,'0'.repeat(64)),good.replace(task,'other'),
    good.replace('}',',"path":"other.mjs"}'),good.replace('}',',"operation":"multiply"}')])assert.throws(()=>compileProposal(raw));
});
