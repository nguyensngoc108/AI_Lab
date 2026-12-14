import assert from 'node:assert/strict';
import {cpSync,mkdtempSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';

const cwd=mkdtempSync(join(tmpdir(),'claire-demo-'));
const root=import.meta.dirname;
for(const item of ['route.mjs','pipeline']) cpSync(join(root,item),join(cwd,item),{recursive:true});
function run(status,args,code=0) {
 const r=spawnSync(process.execPath,[join(cwd,'route.mjs'),...args],{cwd,encoding:'utf8',timeout:30000,windowsHide:true});
 assert.ifError(r.error);assert.equal(r.status,code,r.stderr);
 const row=r.stdout ? JSON.parse(r.stdout) : null;
 if(status!==null) assert.equal(row.status,status);
 return row;
}
const local=run('verified',['run','ready','local_ready']);
const waiting=run('awaiting_codex_approval',['run','fallback','memory_block']);
assert.deepEqual(waiting.calls,{qwen:0,codex:0});
const cloud=run('verified',['approve','fallback',waiting.scope]);
assert.deepEqual(local.calls,{qwen:1,codex:0});
assert.deepEqual(cloud.calls,{qwen:0,codex:1});
assert.equal(local.receipt.patchSha256,cloud.receipt.patchSha256);
assert.deepEqual(run('verified',['recover','ready']),local);
assert.deepEqual(run('verified',['recover','fallback']),cloud);
const before=run('awaiting_codex_approval',['run','crash','crash_after_grade']);
run(null,['approve','crash',before.scope],78);
const resumed=run('verified',['recover','crash']);
assert.deepEqual(resumed.calls,{qwen:0,codex:1});
assert.deepEqual(run('verified',['recover','crash']),resumed);
console.log(JSON.stringify({
 label:'OFFLINE: both workers and approval are simulated',
 localReady:local.calls, beforeApproval:waiting.calls, fallback:cloud.calls,
 samePatch:local.receipt.patchSha256, checks:cloud.receipt.checks, replay:'unchanged',
 crashRecovery:'recovered the saved Docker receipt; no additional worker call'
},null,2));
