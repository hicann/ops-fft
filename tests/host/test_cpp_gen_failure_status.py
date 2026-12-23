# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BatchGenAllData must report the generator's real exit status, not the raw wait status."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for this C++ diagnostic test")
    directory = tmp_path_factory.mktemp("gen_status")
    include = directory / "include/acl"
    include.mkdir(parents=True)
    (include / "acl.h").write_text(
        "#pragma once\nusing aclrtStream = void*;\n", encoding="utf-8"
    )
    source = directory / "probe.cpp"
    source.write_text(
        '#include "test_common.h"\n'
        "namespace OpsFftTest { TestStats g_global_stats; std::vector<std::string> g_failed_cases; }\n"
        'int main(int argc, char**) {\n'
        '    if (argc > 1) {\n'
        '        auto result = OpsFftTest::BatchCompareAllData(OpsFftTest::GetDataRoot("op"));\n'
        '        return result.cases.at("empty").detail.empty() && result.cases.at("next").detail == "ok" ? 0 : 1;\n'
        '    }\n'
        '    OpsFftTest::BatchGenAllData(OpsFftTest::GetDataRoot("op"), ""); return 0; }\n',
        encoding="utf-8",
    )
    executable = directory / "probe"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I" + str(include.parent),
            "-I" + str(ROOT / "tests"),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return executable


def test_gen_failure_reports_real_exit_status(probe, tmp_path):
    data = tmp_path / "op/tests/op_data"
    data.mkdir(parents=True)
    (data / "gen_data.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path))
    run = subprocess.run(
        [str(probe)], env=env, text=True, capture_output=True, check=False
    )
    assert "[ERROR] gen_data.py failed (exit=3)" in run.stderr, run.stderr


def test_compare_accepts_empty_and_unspaced_details(probe, tmp_path):
    data = tmp_path / "op/tests/op_data"
    data.mkdir(parents=True)
    (data / "compare_data.py").write_text(
        'print("[FAIL] empty:")\nprint("[PASS] next:ok")\n', encoding="utf-8"
    )
    env = dict(os.environ, OPS_FFT_TEST_DATA_ROOT=str(tmp_path))
    subprocess.run([str(probe), "compare"], env=env, check=True)
