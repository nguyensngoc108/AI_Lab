import {readFileSync} from 'node:fs';
import {task,baseSha256,fixtureProposal} from './proposal.mjs';
if(readFileSync(0,'utf8')!==JSON.stringify({task,baseSha256}))process.exit(2);
switch(process.argv[2]){
  case 'good': process.stdout.write(fixtureProposal('multiply')); break;
  case 'wrong': process.stdout.write(fixtureProposal('subtract')); break;
  case 'invalid': process.stdout.write('not JSON'); break;
  default: process.exit(1);
}
