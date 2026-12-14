import assert from 'node:assert/strict';
import {base, compileProposal} from './proposal.mjs';
import {requestProposal} from './worker-client.mjs';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, writeFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const root = import.meta.dirname;
const [action, type, crash] = process.argv.slice(2);
assert(['run','replay'].includes(action) && ['good','wrong','worker-error','invalid'].includes(type)
  && (!crash || (action === 'run' && crash === 'interrupt-after-save')) && process.argv.length <= 5);
const sha = x => createHash('sha256').update(x).digest('hex');
const gate = Buffer.concat(['grade.mjs','container.mjs','proposal.mjs'].map(f=>readFileSync(join(root,f))));
const state = new DatabaseSync(join(root,'jobs.sqlite'));
state.exec('PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, status TEXT NOT NULL, patch TEXT, patch_sha TEXT, receipt TEXT)');
const key = 'invoice-total-v1:' + type;
const load = () => state.prepare('SELECT * FROM runs WHERE id=?').get(key);
const gitCommand=process.platform==='win32'?'git.exe':'git';
const env = {SystemRoot: process.env.SystemRoot, PATH: process.env.PATH, GIT_CONFIG_NOSYSTEM:'1',
  GIT_CONFIG_GLOBAL:process.platform==='win32'?'NUL':'/dev/null', GIT_TERMINAL_PROMPT:'0', GIT_AUTHOR_DATE:'2020-01-01T00:00:00Z',
  GIT_COMMITTER_DATE:'2020-01-01T00:00:00Z'};
function run(cmd,args,cwd,input) {
  const p = spawnSync(cmd,args,{cwd,input,env,encoding:'utf8',timeout:10000,windowsHide:true});
  if (p.error) throw p.error;
  return p;
}
function git(dir,...args) {
  const p=run(gitCommand,['-c','core.autocrlf=false',...args],dir);
  assert.equal(p.status,0,p.stderr);
  return p.stdout.trim();
}
try {
  let row=load();
  if (action==='replay' || row?.receipt) {
    console.log(row?.receipt ?? JSON.stringify({status:row?.status ?? 'no_job'}));
  } else {
    if (!row) {
      const won=state.prepare("INSERT INTO runs(id,status) VALUES (?,'pending_worker') ON CONFLICT DO NOTHING").run(key);
      if (won.changes===1) {
        let choice;
        try { choice=compileProposal(requestProposal(type)); }
        catch { console.log(JSON.stringify({status:'pending_worker'})); process.exitCode=1; }
        if (choice) {
        const patch='diff --git a/total.mjs b/total.mjs\n--- a/total.mjs\n+++ b/total.mjs\n@@ -1 +1 @@\n-'+base+'+export const total = (unit, quantity) => '+choice.expression+';\n';
        state.prepare("UPDATE runs SET status='patch_saved',patch=?,patch_sha=? WHERE id=? AND status='pending_worker'").run(patch,sha(patch),key);
        if (crash) process.exit(77);
        }
      }
      row=load();
    }
    if (row.status !== 'patch_saved') {
      if (process.exitCode!==1) console.log(row.receipt ?? JSON.stringify({status:row.status}));
    } else {
      assert.equal(sha(row.patch),row.patch_sha);
      const work=mkdtempSync(join(root,'work-'));
      git(work,'init','--quiet','--template=');
      writeFileSync(join(work,'total.mjs'),base,{flag:'wx'});
      git(work,'add','--','total.mjs');
      git(work,'-c','user.name=Claire Fixture','-c','user.email=fixture@example.invalid','commit','--quiet','--no-gpg-sign','-m','Synthetic base');
      const baseCommit=git(work,'rev-parse','HEAD');
      const applied=run(gitCommand,['apply','--whitespace=error','--include=total.mjs','-'],work,row.patch);
      assert.equal(applied.status,0,applied.stderr);
      assert.equal(git(work,'diff','--name-only'),'total.mjs');
      const {grade,imageId}=await import('./grade.mjs');
      const checks=grade(readFileSync(join(work,'total.mjs'),'utf8'));
      const passed=checks.every(c=>c.pass);
      const receipt=JSON.stringify({task:key,status:passed?'verified':'rejected',baseCommit,
        patchSha256:row.patch_sha,verifierSha256:sha(gate),imageId,checks});
      state.prepare("UPDATE runs SET status=?,receipt=? WHERE id=? AND status='patch_saved' AND patch_sha=?")
        .run(passed?'verified':'rejected',receipt,key,row.patch_sha);
      console.log(load().receipt);
    }
  }
} finally { state.close(); }
