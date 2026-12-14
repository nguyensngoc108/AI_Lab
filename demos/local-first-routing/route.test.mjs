import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {cpSync,copyFileSync,mkdtempSync,readdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const root=import.meta.dirname;
function fixture(){
 const cwd=mkdtempSync(join(root,'test-'));copyFileSync(join(root,'route.mjs'),join(cwd,'route.mjs'));cpSync(join(root,'pipeline'),join(cwd,'pipeline'),{recursive:true});
 return {cwd,run(args,code=0){const p=spawnSync(process.execPath,[join(cwd,'route.mjs'),...args],{cwd,encoding:'utf8',timeout:25000});
  assert.ifError(p.error);assert.equal(p.status,code,p.stderr);return p.stdout?JSON.parse(p.stdout):null;}};
}
test('Qwen preflight -> scoped approval -> isolated grade -> same receipt in fresh processes',()=>{
 const s=fixture(),a=s.run(['run','job','memory_block']);
 assert.equal(a.status,'awaiting_codex_approval');assert.deepEqual(a.calls,{qwen:0,codex:0});
 assert(!readdirSync(s.cwd).some(n=>n.startsWith('job-')));
 const r=s.run(['approve','job',a.scope]);assert.equal(r.status,'verified');assert.equal(r.receipt.route,'codex-stub');
 assert.equal(r.receipt.checks.length,4);assert(r.receipt.checks.every(c=>c.pass));assert.deepEqual(r.calls,{qwen:0,codex:1});
 assert.deepEqual(s.run(['recover','job']),r);assert.deepEqual(s.run(['approve','job',a.scope]),r);
});
test('crash after Docker grading can recover from receipt without a worker or grader',()=>{
 const s=fixture(),a=s.run(['run','job','crash_after_grade']);s.run(['approve','job',a.scope],78);
 const pending=s.run(['status','job']);assert.equal(pending.status,'pending_codex');
 const dir=join(s.cwd,readdirSync(s.cwd).find(n=>n.startsWith('job-')));
 for(const f of ['stub-worker.mjs','grade.mjs'])writeFileSync(join(dir,f),'throw new Error("must not be loaded on recovery");');
 const r=s.run(['recover','job']);assert.equal(r.status,'verified');assert.deepEqual(r.calls,{qwen:0,codex:1});
 assert.deepEqual(s.run(['recover','job']),r);
});
test('uncertain local dispatch has no recoverable receipt and no cloud approval',()=>{
 const s=fixture();s.run(['run','job','uncertain'],77);
 const r=s.run(['recover','job']);assert.equal(r.status,'pending_qwen');assert.equal(r.scope,null);
 assert.deepEqual(r.calls,{qwen:1,codex:0});assert.equal(r.receipt,null);
});
