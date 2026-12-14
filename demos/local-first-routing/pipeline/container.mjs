import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { chmodSync, mkdtempSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const root=import.meta.dirname;
function docker(args,input,timeout=20000) {
  return spawnSync(process.platform === 'win32' ? 'docker.exe' : 'docker',args,{input,timeout,encoding:'utf8',maxBuffer:65536,windowsHide:true});
}
const digest='node@sha256:32e57b5784e8875d2cc0112dcaf13f9100f2d0d9446187808738e99aee29a5a2';
const img=docker(['image','inspect',digest]);
assert.equal(img.status,0,'Pull the pinned image in README before running integration tests.');
export const imageId=digest.split('@')[1];

export const mathRunner = 'const fs=await import("node:fs"); const fn=(await import("file:///input/total.mjs")).total; const cases=JSON.parse(fs.readFileSync(0,"utf8")); console.log(JSON.stringify(cases.map(([a,b])=>fn(a,b))));';
export function evaluate(source,runner,inputs) {
  const dir=mkdtempSync(join(root,'isolation-input-'));
  if(process.platform!=='win32')chmodSync(dir,0o755);
  writeFileSync(join(dir,'total.mjs'),source,{flag:'wx',mode:0o644});
  if(process.platform!=='win32')chmodSync(join(dir,'total.mjs'),0o644);
  const name='claire-proof-'+randomUUID();
  try {
    const p=docker(['run','--rm','-i','--pull=never','--name',name,
      '--network','none','--read-only','--user','65532:65532',
      '--cap-drop','ALL','--security-opt','no-new-privileges',
      '--memory','128m','--memory-swap','128m','--pids-limit','64','--cpus','0.5',
      '--mount','type=bind,source='+dir+',target=/input,readonly',
      '--entrypoint','node',digest,'--input-type=module','-e',runner],JSON.stringify(inputs));
    assert.ifError(p.error);
    assert.equal(p.status,0,p.stderr);
    assert.equal(p.stderr,'');
    return JSON.parse(p.stdout);
  } finally {
    // Only this invocation’s randomly named container, including after timeout.
    docker(['rm','-f',name],undefined,5000);
  }
}