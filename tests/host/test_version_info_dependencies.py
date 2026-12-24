# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression tests for dependency fields in version.info."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/generate_version_info.py"


def test_dependency_key_cannot_contain_assignment_delimiter(tmp_path):
    output = tmp_path / "version.info"
    output.write_text("previous", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output), "9.0.0", "runtime=extra", ">=8.5"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert output.read_text(encoding="utf-8") == "previous"


@pytest.mark.parametrize("version", [">=8.5", ">=8.6"])
def test_duplicate_dependency_preserves_version_info(tmp_path, version):
    output = tmp_path / "version.info"
    output.write_text("Version=9.0.0", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output), "9.0.0",
         "runtime", ">=8.5", "runtime", version],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "runtime" in result.stderr
    assert output.read_text(encoding="utf-8") == "Version=9.0.0"


@pytest.mark.parametrize("constraint", [">=8.5,", ",9.0", ">=8.5,  ,<10", ">", ">=", "8.5, <", ">=8.5, <= "])
def test_empty_clause_preserves_version_info(tmp_path, constraint):
    output = tmp_path / "version.info"
    output.write_bytes(b"previous")
    cmd = [sys.executable, str(SCRIPT), "--output", str(output), "9.0.0", "runtime"]
    result = subprocess.run([*cmd, constraint], capture_output=True, check=False)
    assert result.returncode != 0
    assert b"runtime" in result.stderr
    assert output.read_bytes() == b"previous"
    subprocess.run([*cmd, ">=8.5,<10"], check=True)
    assert b">=8.5,<10" in output.read_bytes()


def test_gen_version_info_content_rejects_odd_deps():
    import importlib.util

    spec = importlib.util.spec_from_file_location("generate_version_info_mod", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(ValueError, match="even number"):
        list(module.gen_version_info_content("9.0.0", iter(["runtime"])))

    lines = list(module.gen_version_info_content("9.0.0", ["runtime", ">=8.5"]))
    assert 'required_package_runtime_version=">=8.5"' in lines
