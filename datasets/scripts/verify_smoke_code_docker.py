"""Run eight version-pinned dataset snippets only in the restricted evaluator."""
import hashlib,json,re,sys
from pathlib import Path

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'evaluation'))
import evaluate_python as sandbox

path=root/'datasets/processed/ai_lab_smoke_final_candidate_v3.jsonl'
expected='07b8566b36647964f4f6c754105272f7691ce5dcc9aa53ee1b574e7c2326c4fb'
if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise SystemExit('dataset hash mismatch')
if sandbox.DOCKER is None:raise SystemExit('Docker CLI unavailable; no dataset code executed')
rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
tests={
9:"f=Fenwick(4); f.add(1,3); f.add(4,-2); assert f.prefix(0)==0 and f.prefix(4)==1",
13:"class N:\n def __init__(self): self.next=None\na=N();b=N();c=N();a.next=b;b.next=c;c.next=b;assert cycle_entry(a) is b;assert cycle_entry(N()) is None",
17:"assert convert_digits([1,2,3],4,6)==[4,3];assert convert_digits([0],2,10)==[0]",
20:"assert bubble_sort([3,1,2,1])==[1,1,2,3];assert bubble_sort([])==[]",
21:"assert all(karatsuba(a,b)==a*b for a in (-100000,0,17,2**70) for b in (-33,0,2**65))",
24:"assert primes_up_to(1)==[];assert primes_up_to(49)==[2,3,5,7,11,13,17,19,23,29,31,37,41,43,47]",
36:"assert sum_even_integers('1 2 -4 7')==-2;assert sum_even_integers('')==0;assert sum_even_integers('1_0') is None",
37:"import io,unittest.mock as mock,json\nwith mock.patch('builtins.open',return_value=io.StringIO('{\"a\":1}')): assert load('x')=={'a':1}",
}
# Record 36 intentionally rejects underscore spelling.
tests[36]="assert sum_even_integers('1 2 -4 7')==-2;assert sum_even_integers('')==0\ntry: sum_even_integers('1_0')\nexcept ValueError: pass\nelse: raise AssertionError('underscore accepted')"
results=[]
for n,test in tests.items():
    match=re.search(r'```python\s*\n(.*?)```',rows[n-1]['messages'][1]['content'],re.S|re.I)
    if not match:raise SystemExit(f'missing Python block {n}')
    result=sandbox.run_test(match.group(1),{'name':f'smoke-{n}','test_code':test},10)
    results.append({'record':n,'status':result['status'],'passed':result['passed']})
    if result['status']=='infrastructure_error':break
report={'dataset_sha256':expected,'image':sandbox.IMAGE,'security_flags':sandbox.SECURITY_FLAGS,'results':results,'passed':sum(r['passed'] for r in results)}
out=root/'datasets/validation/ai_lab_smoke_code_docker_v3.json';out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
if len(results)!=8 or report['passed']!=8:raise SystemExit(1)
