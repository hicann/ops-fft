# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Verify that HostUT budgets both regression suites together."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
ENTRY = Path("scripts/ci/run_host_ut.sh")


@pytest.fixture
def host_ut(tmp_path):
    if not shutil.which("timeout") or not shutil.which("bash"):
        pytest.skip("the host gate requires bash and GNU timeout")
    for directory in (ENTRY.parent, "tests/host", "tests/python", "tests/scripts"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / ENTRY).write_bytes((ROOT / ENTRY).read_bytes().replace(b"\r\n", b"\n"))
    (tmp_path / ENTRY).chmod(0o755)
    return tmp_path


def run_gate(root, timeout, test_body, shell_body):
    (root / "tests/host/test_sample.py").write_text(test_body, encoding="utf-8")
    (root / "tests/scripts/run_bash_tests.sh").write_text(shell_body, encoding="utf-8")
    return subprocess.run(
        [str(root / ENTRY), "--skip-install"],
        cwd=root,
        env=dict(os.environ, PYTHON=sys.executable, UT_TIMEOUT_SECONDS=str(timeout)),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_suites_share_a_wall_clock_deadline(host_ut):
    outcome = run_gate(
        host_ut,
        4,
        "import time\ndef test_slow():\n    time.sleep(2)\n",
        "sleep 3\ntouch bash-done\n",
    )
    assert outcome.returncode != 0, outcome.stdout
    assert "Host UT exceeded 4s" in outcome.stderr
    assert not (host_ut / "bash-done").exists()


def test_pytest_failure_still_runs_bash(host_ut):
    outcome = run_gate(
        host_ut, 15, "def test_fail():\n    assert False\n", "touch bash-done\n"
    )
    assert outcome.returncode != 0
    assert "Host pytest failed with exit code 1" in outcome.stderr
    assert (host_ut / "bash-done").is_file()
