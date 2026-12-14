import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import {task,baseSha256} from './proposal.mjs';
export function requestProposal(type){
  if(!['good','wrong','worker-error','invalid'].includes(type))throw new Error('Unknown fixture');
  const input=JSON.stringify({task,baseSha256});
  const child=spawnSync(process.execPath,[join(import.meta.dirname,'stub-worker.mjs'),type],
    {input,encoding:'utf8',env:{},shell:false,windowsHide:true,timeout:5000,maxBuffer:1024});
  if(child.error || child.status!==0 || child.stderr || Buffer.byteLength(child.stdout)>512)
    throw new Error('Worker did not return a bounded proposal');
  return child.stdout;
}
