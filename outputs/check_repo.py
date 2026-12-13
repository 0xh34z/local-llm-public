#!/usr/bin/env python3
"""Cross-platform runner for all local repository checks (Linux, macOS, Windows).

Usage:
    python3 outputs/check_repo.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_check(name: str, cmd: list[str] | None, *, optional_tool: bool = False, skip_reason: str | None = None) -> bool:
    print(f'\n=== {name} ===')
    if skip_reason or cmd is None:
        print(f'Skipped ({skip_reason}).')
        return True
    if not shutil.which(cmd[0]) and not Path(cmd[0]).is_file():
        if optional_tool:
            print(f'Skipped ({cmd[0]} not installed on this host).')
            return True
        print(f'Missing required tool: {cmd[0]}')
        return False
    res = subprocess.run(cmd, cwd=ROOT)
    return res.returncode == 0


def main() -> int:
    py = sys.executable
    has_gguf = subprocess.run([py, '-c', 'import numpy, gguf'], capture_output=True).returncode == 0
    ws_modules = ROOT / 'outputs' / 'pi-extensions' / 'websearch' / 'node_modules'
    ps_shell = shutil.which('pwsh') or shutil.which('powershell')

    checks: list[tuple[str, list[str] | None, bool, str | None]] = [
        ('Python compile (llm.py)', [py, '-m', 'py_compile', 'llm.py'], False, None),
        ('Python compile (outputs/)', [py, '-m', 'compileall', '-q', 'outputs'], False, None),
        ('JSON validation', [py, 'outputs/check_json.py'], False, None),
        ('SHA-256 validation', [py, 'outputs/check_hashes.py'], False, None),
        ('Markdown links (--all)', [py, 'outputs/check_links.py', '--all'], False, None),
        ('Core unit tests', [py, 'outputs/test_core.py'], False, None),
        (
            'byte_budget unit tests',
            [py, 'outputs/test_byte_budget.py'] if has_gguf else None,
            False,
            None if has_gguf else 'install outputs/requirements.txt to run',
        ),
        ('Pi performance extension tests', ['node', '--test', 'outputs/pi-extensions/performance/performance.test.mjs'], True, None),
        (
            'Pi websearch extension tests',
            ['node', '--test', 'outputs/pi-extensions/websearch/websearch.test.mjs'] if ws_modules.is_dir() else None,
            True,
            None if ws_modules.is_dir() else 'run `npm ci --prefix outputs/pi-extensions/websearch` first',
        ),
    ]

    if ps_shell:
        ps_cmd = (
            "$failed = $false; "
            "Get-ChildItem -Path . -Recurse -Filter *.ps1 | "
            "Where-Object { $_.FullName -notmatch '([/\\\\])(work|node_modules)\\1' } | "
            "ForEach-Object { $t=$null; $e=$null; "
            "[System.Management.Automation.Language.Parser]::ParseFile($_.FullName, [ref]$t, [ref]$e) | Out-Null; "
            "if ($e.Count -gt 0) { $failed=$true; Write-Host \"Parse errors: $($_.FullName)\"; "
            "$e | ForEach-Object { Write-Host \"  line $($_.Extent.StartLineNumber): $($_.Message)\" } } }; "
            "if ($failed) { exit 1 }"
        )
        checks.append(('PowerShell syntax parse', [ps_shell, '-NoProfile', '-Command', ps_cmd], True, None))

    checks.append(('Working tree whitespace', ['git', 'diff', '--check'], True, None))

    failures = [
        name for name, cmd, opt, reason in checks
        if not run_check(name, cmd, optional_tool=opt, skip_reason=reason)
    ]
    print()
    if failures:
        print('FAILED:')
        for f in failures:
            print(f'  - {f}')
        return 1
    print('All repository checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
