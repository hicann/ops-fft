# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check smoke selection for mixed changes via the CI entry point."""

from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "select_ops.py"


def run_selector(tmp_path, paths, encoding="utf-8"):
    for op in ("fft1_d", "irfft1_d"):
        header = tmp_path / "src" / op / "tests" / f"{op}_test.h"
        header.parent.mkdir(parents=True)
        header.touch()
    changes = tmp_path / "changed.txt"
    changes.write_text(paths, encoding=encoding)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(changes), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout.splitlines()


@pytest.mark.parametrize(
    "other", ["src/irfft1_d/tests/test.cpp", "scripts/ci/select_ops.py"]
)
def test_unmapped_change_keeps_full_smoke(tmp_path, other):
    paths = f"scripts/check_build_dependencies.py\n{other}\n"
    assert run_selector(tmp_path, paths) == ["reason=all", "ops=fft1_d,irfft1_d"]


@pytest.mark.parametrize(
    "changed",
    [
        "src/CMakeLists.txt\n",
        "lib/CMakeLists.txt\n",
        "src/CMakeLists.txt\nsrc/fft1_d/tests/fft1_d_test_arch32.cpp\n",
    ],
)
def test_build_entry_cmake_lists_keep_full_smoke(tmp_path, changed):
    for op in ("fft1_d", "fft2_d", "irfft1_d", "rfft1_d"):
        header = tmp_path / "src" / op / "tests" / f"{op}_test.h"
        header.parent.mkdir(parents=True)
        header.touch()
    changes = tmp_path / "changed.txt"
    changes.write_text(changed, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(changes), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == [
        "reason=all",
        "ops=fft1_d,fft2_d,irfft1_d,rfft1_d",
    ]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_first_operator_is_selected_with_or_without_bom(tmp_path, encoding):
    paths = "src/irfft1_d/tests/test.cpp\n"
    assert run_selector(tmp_path, paths, encoding) == [
        "reason=selected",
        "ops=irfft1_d",
    ]


@pytest.mark.parametrize(
    "paths",
    [
        "tests/./all_tests.cpp.in\n",
        "tests//all_tests.cpp.in\n",
        "src/./common/host/test_helper.py\nsrc/irfft1_d/tests/test.cpp\n",
    ],
)
def test_equivalent_shared_paths_keep_full_smoke(tmp_path, paths):
    assert run_selector(tmp_path, paths) == ["reason=all", "ops=fft1_d,irfft1_d"]


@pytest.mark.parametrize("content", ["", " \t\n", "\u3000"])
def test_bom_without_a_changed_path_is_not_a_documentation_change(tmp_path, content):
    changes = tmp_path / "changes.txt"
    changes.write_text(content, encoding="utf-8-sig")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(changes), "--root", str(tmp_path)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 2
    assert "PR changed-file list is empty" in result.stderr
    assert "reason=none" not in result.stdout


@pytest.mark.parametrize("path", [
    "docs/../src/common/host/test_helper.py",
    "src/fft1_d/../common/host/test_helper.py",
    "tests/host/../../include/cann_ops_fft.h",
])
def test_parent_components_cannot_hide_shared_changes(tmp_path, path):
    assert run_selector(tmp_path, path) == ["reason=all", "ops=fft1_d,irfft1_d"]


@pytest.mark.parametrize(
    "changed",
    [
        "src/rfft1_d/arch32/dft/rfft1_d_dft.cpp",
        "src/rfft1_d/arch32/r2c_fft/rfft1_d_r2c_fft.cpp",
        "src/irfft1_d/arch32/dft/irfft1_d_dft.cpp",
        "src/irfft1_d/arch32/c2r_fft/irfft1_d_c2r_fft.cpp",
        "src/rfft1_d/arch35/fft/rfft1_d_fft.cpp",
        "src/irfft1_d/arch35/fft/irfft1_d_fft.cpp",
        "src/rfft1_d/arch35/fast_dft/rfft1_d_fast_dft.cpp",
    ],
)
def test_real_fft_entry_selects_fft1_d_checks(tmp_path, changed):
    owner = changed.split("/")[1]
    for op in ("fft1_d", owner, "fft2_d"):
        header = tmp_path / "src" / op / "tests" / f"{op}_test.h"
        header.parent.mkdir(parents=True)
        header.touch()
    changes = tmp_path / "changed.txt"
    changes.write_text(changed + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(changes), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == ["reason=selected", f"ops=fft1_d,{owner}"]


def test_windows_manifest_cannot_skip_shared_smoke_template(tmp_path):
    assert run_selector(tmp_path, "tests\\all_tests.cpp.in\n") == [
        "reason=all", "ops=fft1_d,irfft1_d",
    ]
    assert run_selector(tmp_path / "single", "src\\irfft1_d\\tests\\test.cpp\n") == [
        "reason=selected", "ops=irfft1_d",
    ]
