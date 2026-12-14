import subprocess
from evaluate_javascript import extract_code, run_test, DOCKER


def main():
    if DOCKER is None:
        raise RuntimeError('Docker executable not found.')
    case = {'name': 'addition_test', 'test_code': "require('node:assert/strict').equal(add(2, 3), 5);"}
    execution_tests = [
        ('Invalid JavaScript syntax', 'function add( {', 'execution_failed', 15),
        ('Correct implementation', 'function add(a,b) { return a+b; }', 'passed', 15),
        ('Incorrect implementation', 'function add(a,b) { return a-b; }', 'execution_failed', 15),
        ('Runtime exception', "function add(a,b) { throw new Error('test'); }", 'execution_failed', 15),
        ('Undefined function', 'function unrelated() { return 5; }', 'execution_failed', 15),
        ('Infinite loop', 'function add(a,b) { while(true) {} }', 'timeout', 3),
        ('Premature process exit', 'process.exit(0);', 'execution_failed', 15),
        ('Premature exit inside function', 'function add(a,b) { process.exit(0); }', 'execution_failed', 15),
        ('Successful solution with print output', "function add(a,b) { console.log('debug'); return a+b; }", 'passed', 15),
    ]
    passed = failed = 0
    print('='*65+'\nCLAIRE LAB - JAVASCRIPT EVALUATOR TEST SUITE\n'+'='*65)
    for name, source, expected, timeout in execution_tests:
        actual = run_test(source, case, timeout)['status']
        success = actual == expected
        print(f"{'PASS' if success else 'FAIL':5s} {name}\n      Expected: {expected} | Actual: {actual}")
        passed += int(success)
        failed += int(not success)
    extraction_tests = [
        ('Raw JavaScript source', 'function add(a,b) { return a+b; }', True),
        ('Markdown JavaScript block', '```javascript\nfunction add(a,b) { return a+b; }\n```', True),
        ('Empty response', '', False),
        ('Multiple code blocks', '```javascript\nx = 1\n```\n```javascript\ny = 2\n```', False),
    ]
    print('\nSOURCE EXTRACTION TESTS\n'+'-'*65)
    for name, source, expected in extraction_tests:
        try:
            extract_code(source)
            actual = True
        except (ValueError, SyntaxError):
            actual = False
        success = actual == expected
        print(f"{'PASS' if success else 'FAIL':5s} {name}")
        passed += int(success)
        failed += int(not success)
    print('\nCONTAINER CLEANUP\n'+'-'*65)
    remaining = subprocess.check_output([DOCKER, 'ps', '-a', '--filter', 'name=ai-lab-eval-', '--format', '{{.Names}}'], text=True, timeout=15).strip()
    if remaining:
        print('FAIL  Remaining containers:', remaining)
        failed += 1
    else:
        print('PASS  No leftover evaluation containers')
        passed += 1
    print('\n'+'='*65+'\nTEST SUMMARY\n'+'='*65)
    print('Passed:', passed)
    print('Failed:', failed)
    print('Total:', passed+failed)
    print('EVALUATOR HARDENING TESTS PASSED' if not failed else 'EVALUATOR TEST SUITE FAILED')
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
