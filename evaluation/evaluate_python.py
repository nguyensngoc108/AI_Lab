import argparse
import ast
import hashlib
import json
import re
import secrets
import shutil
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / 'evaluation' / 'benchmarks' / 'benchmark_pilot_v1.jsonl'
REPORT_DIR = ROOT / 'evaluation' / 'reports'
IMAGE = 'python@sha256:37fc60d303cb9294d3718b5b48998a0210bb1c73611c1399ef5eb7964c0536e5'
DOCKER = shutil.which('docker')
MAX_CODE_BYTES = 65536
SECURITY_FLAGS = [
    '--pull', 'never', '--rm', '--network', 'none',
    '--memory', '256m', '--memory-swap', '256m', '--cpus', '1',
    '--pids-limit', '64', '--read-only', '--cap-drop', 'ALL',
    '--security-opt', 'no-new-privileges=true', '--user', '1000:1000',
    '--log-driver', 'none',
]


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_code(response):
    if len(response.encode('utf-8')) > MAX_CODE_BYTES:
        raise ValueError('Response exceeds source size limit.')
    blocks = re.findall(r'```(?:python|py)?[ \t]*\r?\n(.*?)```', response, re.DOTALL | re.IGNORECASE)
    if len(blocks) > 1:
        raise ValueError('Multiple Python code blocks found.')
    code = (blocks[0] if blocks else response).strip()
    if not code:
        raise ValueError('No Python source code found.')
    ast.parse(code, mode='exec')
    return code


def cleanup_container(name):
    try:
        subprocess.run([DOCKER, 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        check = subprocess.run([DOCKER, 'ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}'], capture_output=True, text=True, timeout=15, check=True)
        return not check.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False


def build_harness(code, test_code, marker):
    marker_bytes = (marker + '\n').encode('utf-8')
    return f'''
import os
import sys
completion_fd = os.dup(1)
null_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(null_fd, 1)
os.dup2(null_fd, 2)
os.close(null_fd)
namespace = {{"__name__": "__candidate__"}}
try:
    exec(compile({code!r}, "<candidate>", "exec"), namespace)
    exec(compile({test_code!r}, "<hidden_test>", "exec"), namespace)
except BaseException:
    sys.exit(1)
else:
    os.write(completion_fd, {marker_bytes!r})
'''


def run_test(code, test_case, timeout):
    if DOCKER is None:
        raise RuntimeError('Docker executable not found.')
    name = f'ai-lab-eval-{uuid.uuid4().hex[:12]}'
    marker = 'AI_LAB_TEST_COMPLETED_' + secrets.token_hex(16)
    source = build_harness(code, test_case['test_code'], marker)
    command = [DOCKER, 'run', *SECURITY_FLAGS, '--name', name, '-i', IMAGE, 'python', '-I', '-B', '-']
    start = time.perf_counter()
    result = {'test_name': test_case['name'], 'container_name': name, 'passed': False, 'completion_verified': False}
    try:
        process = subprocess.run(command, input=source, encoding='utf-8', errors='replace', stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout)
        result['exit_code'] = process.returncode
        if process.returncode == 0:
            result['completion_verified'] = process.stdout.strip() == marker
            result['passed'] = result['completion_verified']
            result['status'] = 'passed' if result['passed'] else 'execution_failed'
            if not result['passed']:
                result['error'] = 'Process exited without confirmed test completion.'
        elif process.returncode in (125, 126, 127):
            result['status'] = 'infrastructure_error'
        elif process.returncode == 137:
            result['status'] = 'killed'
        else:
            result['status'] = 'execution_failed'
    except subprocess.TimeoutExpired:
        result['status'] = 'timeout'
    except OSError as error:
        result.update(status='infrastructure_error', error=str(error))
    finally:
        if not cleanup_container(name):
            result.update(status='infrastructure_error', passed=False, error='Container cleanup could not be confirmed.')
    result['duration_seconds'] = round(time.perf_counter() - start, 4)
    return result


def evaluate_solution(code, tests, timeout):
    results = []
    for case in tests:
        result = run_test(code, case, timeout)
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL':5s} {case['name']:20s} {result['duration_seconds']:.3f}s [{result['status']}]")
        if result['status'] == 'infrastructure_error':
            break
    passed = sum(r['passed'] for r in results)
    ok = not any(r['status'] == 'infrastructure_error' for r in results)
    return dict(tests=results, passed_tests=passed, total_tests=len(tests), infrastructure_ok=ok, all_tests_passed=ok and len(results)==len(tests) and passed==len(tests))


def main():
    parser = argparse.ArgumentParser(description='Claire Lab Python correctness evaluator')
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--task-id', default='PY-001')
    args = parser.parse_args()
    if DOCKER is None:
        raise RuntimeError('Docker executable not found.')
    subprocess.run([DOCKER, 'info'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=True)
    task = next(t for t in load_jsonl(BENCHMARK_PATH) if t['id']==args.task_id)
    response = next(r for r in load_jsonl(args.results) if r['task_id']==args.task_id)
    if task['language'] != 'python' or task['evaluation_method'] not in ('execution','hybrid'):
        raise ValueError('Task does not support Python execution scoring.')
    if response['status'] != 'success':
        raise ValueError('Model generation was unsuccessful.')
    evaluation = task['evaluation']
    tests = evaluation['test_cases']
    timeout = evaluation.get('timeout_seconds', 15)
    if not tests:
        raise ValueError('No hidden tests available.')
    print('='*65, '\nCLAIRE LAB - PYTHON CORRECTNESS EVALUATION\n'+'='*65, sep='')
    print('Task:', task['id'])
    print('Model run:', response['run_id'])
    print('Image:', IMAGE)
    print('Tests:', len(tests))
    print('Timeout per test:', timeout, 'seconds')
    print('\nREFERENCE SOLUTION\n'+'-'*65)
    reference = evaluation['reference_solution']
    ast.parse(reference)
    reference_result = evaluate_solution(reference, tests, timeout)
    if not reference_result['all_tests_passed']:
        print('REFERENCE VALIDATION FAILED')
        return 1
    print('\nMODEL SOLUTION\n'+'-'*65)
    extraction_error = None
    try:
        code = extract_code(response['response'])
    except (ValueError, SyntaxError) as error:
        extraction_error = str(error)
        print('SOURCE EXTRACTION FAILED:', error)
        model_result = dict(tests=[], passed_tests=0, total_tests=len(tests), infrastructure_ok=True, all_tests_passed=False)
    else:
        model_result = evaluate_solution(code, tests, timeout)
    passed = model_result['passed_tests']
    scoreable = model_result['infrastructure_ok']
    pass_at_1 = int(model_result['all_tests_passed']) if scoreable else None
    score = round(100*passed/len(tests),2) if scoreable else None
    report = dict(evaluator_version='1.1.0', task_id=task['id'], model_run_id=response['run_id'], image=IMAGE, benchmark_sha256=file_hash(BENCHMARK_PATH), response_file_sha256=file_hash(args.results), security_flags=SECURITY_FLAGS, timeout_seconds=timeout, reference_evaluation=reference_result, model_evaluation=model_result, source_extraction_error=extraction_error, scoreable=scoreable, test_pass_percentage=score, pass_at_1=pass_at_1, generation_seconds=response.get('generation_seconds'), tokens_per_second=response.get('tokens_per_second'), peak_vram_gib=response.get('peak_vram_gib'))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"correctness_{task['id']}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    print('\n'+'='*65+'\nFINAL EVALUATION REPORT\n'+'='*65)
    print('Reference solution: PASS')
    print(f'Model tests passed: {passed}/{len(tests)}')
    print('Test pass percentage:', score)
    print('Pass@1:', pass_at_1)
    print('Scoreable:', scoreable)
    print('Report:', path)
    print('EVALUATION COMPLETED' if scoreable else 'INFRASTRUCTURE ERROR - SCORE INVALID')
    return 0 if scoreable else 1


if __name__ == '__main__':
    raise SystemExit(main())
