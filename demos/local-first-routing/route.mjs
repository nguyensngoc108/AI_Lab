import {createHash} from 'node:crypto';
import {DatabaseSync} from 'node:sqlite';
import {join} from 'node:path';
import {copyFileSync,mkdirSync,lstatSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {baseSha256} from './pipeline/proposal.mjs';

const [action,id,option]=process.argv.slice(2);
const fixtures=new Set(['local_ready','memory_block','offline','uncertain','invalid','cloud_uncertain','crash_after_grade']);
if (!['run','approve','status','recover'].includes(action)||!(/^[a-z0-9-]{1,32}$/.test(id??''))
    ||(action==='run'&&!fixtures.has(option))||(action==='approve'&&!(/^[a-f0-9]{64}$/.test(option??'')))
    ||(['status','recover'].includes(action)&&option!==undefined)||process.argv.length>(action==='status'?4:5)) {
  console.log('{"status":"denied"}');process.exit(2);
}
const db=new DatabaseSync(join(import.meta.dirname,'fallback.sqlite'),{timeout:10000});
db.exec('PRAGMA busy_timeout=10000; PRAGMA synchronous=FULL');
db.exec("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,fixture TEXT NOT NULL,status TEXT NOT NULL,scope TEXT,reason TEXT,route TEXT,receipt TEXT); CREATE TABLE IF NOT EXISTS attempts(id TEXT, model TEXT, PRIMARY KEY(id,model));");
const get=()=>db.prepare('SELECT * FROM jobs WHERE id=?').get(id);
const hash=o=>createHash('sha256').update(JSON.stringify(o)).digest('hex');
const scope=(fixture)=>hash([id,fixture,'invoice-total-v1',baseSha256,'codex','one-text-only-no-tools-offline']);
function status(){
 const r=get();if(!r)return {status:'no_job',calls:{qwen:0,codex:0}};
 const calls={qwen:0,codex:0};
 for(const a of db.prepare('SELECT model FROM attempts WHERE id=?').all(id))calls[a.model]++;
 return {status:r.status,reason:r.reason,route:r.route,scope:r.scope,receipt:r.receipt?JSON.parse(r.receipt):null,calls};
}
const pipelineFiles=['patch.mjs','grade.mjs','container.mjs','proposal.mjs','worker-client.mjs','stub-worker.mjs'];
const bench=(model)=>join(import.meta.dirname,'job-'+hash([id,model]).slice(0,32));
const typeOf=(kind)=>kind==='invalid'?'wrong':'good';
function patchCall(dir,action,type) {
 const p=spawnSync(process.execPath,[join(dir,'patch.mjs'),action,type],{cwd:dir,timeout:60000,encoding:'utf8',windowsHide:true,maxBuffer:8192});
 if(p.error||p.status!==0||p.stderr)return null;
 try{return JSON.parse(p.stdout)}catch{return null}
}
function accept(model,kind,r) {
 if(!r||!['verified','rejected'].includes(r.status)||r.task!=='invoice-total-v1:'+typeOf(kind)
  ||!(/^[a-f0-9]{40}$/.test(r.baseCommit))||!(/^[a-f0-9]{64}$/.test(r.patchSha256))
  ||!(/^[a-f0-9]{64}$/.test(r.verifierSha256))||!Array.isArray(r.checks)||r.checks.length!==4||
  r.checks.some(c=>typeof c.pass!=='boolean')||(r.status==='verified')!==r.checks.every(c=>c.pass))return status();
 const receipt={...r,route:model+'-stub',job:id};
 db.prepare('UPDATE jobs SET status=?,receipt=? WHERE id=? AND status=?')
  .run(r.status,JSON.stringify(receipt),id,'pending_'+model);
 return status();
}
function invoke(model,kind){
 db.prepare('INSERT INTO attempts VALUES (?,?)').run(id,model);
 if((model==='qwen'&&kind==='uncertain')||(model==='codex'&&kind==='cloud_uncertain'))process.exit(77);
 const dir=bench(model);mkdirSync(dir);
 for(const f of pipelineFiles)copyFileSync(join(import.meta.dirname,'pipeline',f),join(dir,f));
 const r=patchCall(dir,'run',typeOf(kind));
 if(kind==='crash_after_grade'&&r?.status==='verified')process.exit(78);
 return accept(model,kind,r);
}
function recover(){
 const row=get(),model=row?.route;
 if(!['qwen','codex'].includes(model)||row.status!=='pending_'+model)return status();
 const dir=bench(model),receiptFile=join(dir,'jobs.sqlite');
 if(!lstatSync(dir,{throwIfNoEntry:false})?.isDirectory()
  ||!lstatSync(receiptFile,{throwIfNoEntry:false})?.isFile())return status();
 return accept(model,row.fixture,patchCall(dir,'replay',typeOf(row.fixture)));
}
function open(){
 const prev=get();
 if(prev)return prev.fixture===option?status():{status:'conflict'};
 // Only trusted local readiness checks may choose this path; not a worker error message.
 const blocked=['memory_block','offline','cloud_uncertain','crash_after_grade'].includes(option);
 const reason=option==='offline'?'qwen_offline':'ram_preflight';
 const claim=db.prepare('INSERT INTO jobs(id,fixture,status,scope,reason,route) VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING')
  .run(id,option,blocked?'awaiting_codex_approval':'pending_qwen',blocked?scope(option):null,blocked?reason:null,blocked?null:'qwen');
 if(!claim.changes)return get().fixture===option?status():{status:'conflict'};
 return blocked?status():invoke('qwen',option);
}
function approve(){
 const job=get();
 if(!job||job.scope!==option)return {status:'approval_denied'};
 if(job.status!=='awaiting_codex_approval')return status();
 const claim=db.prepare("UPDATE jobs SET status='pending_codex',route='codex' WHERE id=? AND status='awaiting_codex_approval' AND scope=?").run(id,option);
 return claim.changes?invoke('codex',job.fixture):status();
}
try{console.log(JSON.stringify(action==='run'?open():action==='approve'?approve():action==='recover'?recover():status()));}
finally{db.close();}
