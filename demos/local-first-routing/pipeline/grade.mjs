import {evaluate,mathRunner,imageId} from './container.mjs';
export {imageId};
const checks=[['normal',199,3,597],['zero quantity',199,0,0],['zero price',0,4,0],['single unit',23,1,23]];
export function grade(source){
  const output=evaluate(source,mathRunner,checks.map(([,a,b])=>[a,b]));
  if(!Array.isArray(output)||output.length!==checks.length||!output.every(Number.isFinite)) throw new Error('Invalid candidate output');
  return checks.map(([name,,,want],i)=>({name,pass:output[i]===want}));
}
