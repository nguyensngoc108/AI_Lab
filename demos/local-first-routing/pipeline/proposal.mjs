import {createHash} from 'node:crypto';
export const task='invoice-total-v1';
export const base='export const total = (unit, quantity) => unit + quantity;\n';
export const baseSha256=createHash('sha256').update(base).digest('hex');
const expressions=new Map([['add','unit + quantity'],['multiply','unit * quantity'],['subtract','unit - quantity']]);
export function compileProposal(raw){
  if(typeof raw!=='string'||Buffer.byteLength(raw)>512) throw new Error('Invalid proposal size or type');
  const p=JSON.parse(raw.trim());
  if(p===null||typeof p!=='object'||Array.isArray(p)||Object.keys(p).sort().join(',')!=='baseSha256,operation,task'
    ||p.task!==task||p.baseSha256!==baseSha256||!expressions.has(p.operation))
    throw new Error('Proposal outside task contract');
  // Require canonical JSON to reject duplicate keys and other ambiguous encodings.
  if(raw.trim()!==JSON.stringify({task:p.task,baseSha256:p.baseSha256,operation:p.operation}))
    throw new Error('Noncanonical proposal');
  return {operation:p.operation,expression:expressions.get(p.operation)};
}
export function fixtureProposal(operation){
  return JSON.stringify({task,baseSha256,operation});
}
