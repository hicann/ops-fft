# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Smoke selection must treat tests/ci host self-tests as host-only changes."""

from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "select_ops.py"


def run_selector(tmp_path, paths):
    for op in ("fft1_d", "irfft1_d"):
        header = tmp_path / "src" / op / "tests" / f"{op}_test.h"
        header.parent.mkdir(parents=True, exist_ok=True)
        header.touch()
    changes = tmp_path / "changed.txt"
    changes.write_text(paths, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(changes), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout.splitlines()


@pytest.mark.parametrize(
    "paths",
    [
        "tests/ci/test_ci_deadline_range.sh\n",
        "tests/ci/test_smoke_device_selection.sh\n",
        "tests/ci/test_smoke_soc_query.sh\n",
    ],
)
def test_ci_host_selftests_need_no_device_smoke(tmp_path, paths):
    assert run_selector(tmp_path, paths) == ["reason=none", "ops="]


def test_ci_host_selftest_does_not_widen_selected_operator(tmp_path):
    paths = "src/irfft1_d/tests/test.cpp\ntests/ci/test_smoke_soc_query.sh\n"
    assert run_selector(tmp_path, paths) == ["reason=selected", "ops=irfft1_d"]
