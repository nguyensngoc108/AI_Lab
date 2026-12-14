import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const root=import.meta.dirname;
function docker(args,input,timeout=20000) {
  return spawnSync('docker.exe',args,{input,timeout,encoding:'utf8',maxBuffer:65536,windowsHide:true});
}
const img=docker(['image','inspect','--format','{{.Id}}','node:24-slim']);
assert.equal(img.status,0,img.stderr);
export const imageId=img.stdout.trim();
const digest=imageId;
assert.match(digest,/^sha256:32e57b5784e8[a-f0-9]{52}$/);

export const mathRunner = 'const fs=await import("node:fs"); const fn=(await import("file:///input/total.mjs")).total; const cases=JSON.parse(fs.readFileSync(0,"utf8")); console.log(JSON.stringify(cases.map(([a,b])=>fn(a,b))));';
const boundaryRunner = 'const fs=await import("node:fs"), os=await import("node:os"); const denied=p=>{try{fs.writeFileSync(p,"canary",{flag:"wx"});return false;}catch(e){return ["EROFS","EACCES","EPERM"].includes(e.code);}}; console.log(JSON.stringify({nonRoot:process.getuid()!==0,rootReadonly:denied("/claire-canary"),inputReadonly:denied("/input/claire-canary"),networkIsolated:Object.values(os.networkInterfaces()).flat().every(x=>x.internal),noDockerSocket:!fs.existsSync("/var/run/docker.sock"),noHostEnv:!process.env.CLAIRE_ISOLATION_CANARY}));';
export function evaluate(source,runner,inputs) {
  const dir=mkdtempSync(join(root,'isolation-input-'));
  writeFileSync(join(dir,'total.mjs'),source,{flag:'wx'});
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