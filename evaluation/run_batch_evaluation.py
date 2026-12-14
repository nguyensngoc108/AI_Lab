"""Batch execution scoring using the existing Claire Lab evaluators."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import evaluate_python as py
import evaluate_javascript as js

ROOT = Path(__file__).resolve().parents[1]
ENGINES = {'python': py, 'javascript': js}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def indexed(path, key):
    rows = [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {key}: {path}')
    return result

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT/'evaluation/benchmarks/benchmark_v1.jsonl')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--references-only', action='store_true')
    mode.add_argument('--results', type=Path)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    tasks = indexed(a.dataset, 'id')
    selected = [t for t in tasks.values() if t['evaluation_method'] in ('execution','hybrid')]
    if not selected:
        raise ValueError('No executable tasks')
    dataset_hash = digest(a.dataset)
    responses = {}
    run_id = None
    if a.results:
        responses = indexed(a.results, 'task_id')
        meta = json.loads(a.results.with_name(a.results.stem+'_metadata.json').read_text(encoding='utf-8'))
        if meta['dataset_sha256'] != dataset_hash:
            raise ValueError('Dataset fingerprint mismatch')
        run_id = meta['run_id']
        if set(responses) != set(tasks) or any(r['run_id'] != run_id for r in responses.values()):
            raise ValueError('Incomplete or mismatched generation results')
    for t in selected:
        if t['language'] not in ENGINES or not t['evaluation']['test_cases']:
            raise ValueError(f"Unsupported task: {t['id']}")
    identity = dict(dataset_sha256=dataset_hash, results_sha256=digest(a.results) if a.results else None,
                    run_id=run_id, references_only=a.references_only,
                    runner_sha256=digest(Path(__file__)), engines={k:dict(sha256=digest(Path(v.__file__)), image=v.IMAGE, flags=v.SECURITY_FLAGS) for k,v in ENGINES.items()})
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    path = ROOT/'evaluation/reports'/f'batch_{key}.json'
    report = dict(identity=identity, tasks={})
    if path.exists():
        if not a.resume:
            raise ValueError(f'Report exists: {path}. Use --resume or move report to rerun.')
        report = json.loads(path.read_text(encoding='utf-8'))
        if report['identity'] != identity:
            raise ValueError('Resume identity mismatch')
    if not py.DOCKER:
        raise RuntimeError('Docker not found')
    subprocess.run([py.DOCKER,'info'],check=True,stdout=subprocess.DEVNULL,timeout=20)
    for engine in ENGINES.values():
        subprocess.run([py.DOCKER,'image','inspect',engine.IMAGE],check=True,stdout=subprocess.DEVNULL,timeout=20)
    for t in selected:
        tid = t['id']
        old = report['tasks'].get(tid,{})
        if old.get('status') == 'complete':
            print('RESUME skip',tid); continue
        e = ENGINES[t['language']]; ev = t['evaluation']; tests = ev['test_cases']; timeout = ev.get('timeout_seconds',15)
        print('\nTASK',tid,'REFERENCE',flush=True)
        item = dict(language=t['language'], total_tests=len(tests), status='reference_failed', scoreable=False)
        ref = e.evaluate_solution(ev['reference_solution'],tests,timeout)
        item['reference_evaluation'] = ref
        if ref['all_tests_passed']:
            if a.references_only:
                item['status'] = 'complete'
            else:
                r = responses[tid]
                item['token_limit_reached'] = r.get('token_limit_reached')
                if r['status'] != 'success':
                    item['status'] = 'generation_failed'
                else:
                    print('MODEL',flush=True)
                    try:
                        code = e.extract_code(r['response'])
                    except (ValueError,SyntaxError) as exc:
                        item['source_extraction_error'] = str(exc)
                        model = dict(tests=[],passed_tests=0,total_tests=len(tests),infrastructure_ok=True,all_tests_passed=False)
                    else:
                        model = e.evaluate_solution(code,tests,timeout)
                    item['model_evaluation'] = model
                    item['scoreable'] = model['infrastructure_ok']
                    item['status'] = 'complete' if item['scoreable'] else 'infrastructure_error'
                    if item['scoreable']:
                        item['pass_at_1'] = int(model['all_tests_passed'])
                        item['test_pass_percentage'] = round(100*model['passed_tests']/len(tests),2)
        report['tasks'][tid] = item
        save(path,report)
    items = list(report['tasks'].values())
    ref_ok = sum(x['reference_evaluation']['all_tests_passed'] for x in items)
    ref_tests = sum(x['reference_evaluation']['passed_tests'] for x in items)
    scoreable = [x for x in items if x['scoreable']]
    summary = dict(total_tasks=len(selected), reference_tasks_passed=ref_ok, reference_tests_passed=ref_tests,
                   total_hidden_tests=sum(len(t['evaluation']['test_cases']) for t in selected),
                   scoreable_tasks=len(scoreable), model_tasks_passed=sum(x['pass_at_1'] for x in scoreable),
                   model_tests_passed=sum(x['model_evaluation']['passed_tests'] for x in scoreable),
                   scoreable_hidden_tests=sum(x['total_tests'] for x in scoreable))
    report['summary'] = summary
    save(path,report)
    print('\nBATCH SUMMARY\n'+json.dumps(summary,indent=2)); print('Report:',path)
    return 0 if ref_ok==len(selected) and (a.references_only or len(scoreable)==len(selected)) else 1

if __name__ == '__main__':
    raise SystemExit(main())
