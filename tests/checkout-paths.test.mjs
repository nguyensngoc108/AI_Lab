import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';

const root = resolve(import.meta.dirname, '..');
const read = file => readFileSync(join(root, file), 'utf8');

test('Gemma diagnostics use the checkout and agree on the saved adapter', () => {
  const dir = 'research/gemma/diagnostics';
  const scripts = readdirSync(join(root, dir)).filter(name => name.endsWith('.py'));
  const adapters = [];
  for (const name of scripts) {
    const source = read(join(dir, name));
    assert.doesNotMatch(source, /\b[A-Za-z]:[\\/]/, name);
    if (!source.includes('MODEL_PATH')) continue;
    assert.match(source, /^from pathlib import Path$/m, name);
    assert.match(source, /^ROOT = Path\(__file__\)\.resolve\(\)\.parents\[3\]$/m, name);
    assert.ok(source.includes('MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")'), name);
    if (source.includes('ADAPTER_PATH')) {
      assert.ok(source.includes('ADAPTER_PATH = ROOT / "training" / "adapters" / "gemma-4-12b-coding-smoke-v1"'), name);
      adapters.push(name);
    }
  }
  assert.deepEqual(adapters.sort(), ['check_gemma_reload.py', 'check_gemma_save.py']);
});

test('architect preflight uses the checkout and checks the output volume', () => {
  const launch = read('evaluation/launch_architect_benchmark.ps1');
  assert.doesNotMatch(launch, /\b[A-Za-z]:[\\/]/);
  assert.ok(launch.includes('$root = Split-Path -Parent $PSScriptRoot'));
  assert.ok(launch.includes('GetPathRoot($outputDir)'));
  assert.ok(launch.includes('-WorkingDirectory $root'));
});

test('monitor finds a synthetic receipt from an unrelated working directory', t => {
  const temp = mkdtempSync(join(tmpdir(), 'Claire Lab fixture '));
  assert.equal(dirname(resolve(temp)), resolve(tmpdir()));
  t.after(() => rmSync(temp, { recursive: true, force: true }));
  const dir = join(temp, 'evaluation');
  const receipts = join(dir, 'architect_baseline');
  mkdirSync(receipts, { recursive: true });
  const script = 'monitor_architect_benchmark.ps1';
  const monitor = join(dir, script);
  const source = read(join('evaluation', script));
  assert.ok(source.includes("$root = Join-Path $PSScriptRoot 'architect_baseline'"));
  copyFileSync(join(root, 'evaluation', script), monitor);
  const results = join(receipts, 'rows.jsonl');
  writeFileSync(results, '{}\n{}\n');
  writeFileSync(join(receipts, 'architect_baseline_sample.launch.json'), JSON.stringify({
    run_id: 'sample', pid: process.pid, results, status: join(receipts, 'absent.json'),
  }));

  const shell = process.platform === 'win32' ? 'powershell.exe' : 'pwsh';
  for (const args of [[], ['-RunId', 'sample']]) {
    const output = execFileSync(shell, ['-NoProfile', '-NonInteractive', '-File', monitor, ...args],
      { cwd: temp, encoding: 'utf8', timeout: 15000 });
    const report = JSON.parse(output);
    assert.equal(report.run_id, 'sample');
    assert.equal(report.completed_tasks, 2);
  }
});
