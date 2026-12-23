#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""Check actual CLI options and current XML package naming on the Host."""

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/package"))
SPEC = importlib.util.spec_from_file_location("actual_package_tool", ROOT / "scripts/package/package.py")
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)
XML = ROOT / "scripts/package/ops_fft/ops_fft.xml"
CURRENT_INFO = {item.tag: item.text for item in ET.parse(XML).getroot().find("package_info")}

CASES = [
    ([], "common", "cann-950-ops-fft_9.0.0_linux-aarch64.run"),
    ([], "underline", "cann_950_ops-fft_9.0.0_linux-aarch64.run"),
    (["--chip_name=ascend910_93", "--os_arch=linux-x86_64"], "common",
     "cann-A3-ops-fft_9.0.0_linux-x86_64.run"),
    (["--chip_name=ascend910_93", "--os_arch=linux-x86_64"], "underline",
     "cann_A3_ops-fft_9.0.0_linux-x86_64.run"),
    (["--ext_name=lab"], "common", "cann-950-ops-fft_9.0.0_linux-aarch64-lab.run"),
    (["--ext_name=lab"], "underline", "cann_950_ops-fft_9.0.0_linux-aarch64_lab.run"),
    (["--not_in_name=chip_name,version"], "common", "cann-ops-fft_linux-aarch64.run"),
    (["--not_in_name=chip_name,version"], "underline", "cann_ops-fft_linux-aarch64.run"),
    ([], "other-style-retains-current-fallback", "cann-950-ops-fft_9.0.0_linux-aarch64.run"),
]


def test_independent_package_resolves_paths_before_chdir(tmp_path, monkeypatch):
    import shlex
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(PACKAGE, "TOP_DIR", str(tmp_path))
    (tmp_path / "build").mkdir()
    monkeypatch.setattr(sys, "argv", ["package.py", "--independent_pkg",
                                    "--pkg-output-dir=release dir", "--makeself_dir=tools"])
    args = PACKAGE.args_parse()
    config = SimpleNamespace(package_attr=CURRENT_INFO, version="9.0.0")
    commands = []
    monkeypatch.setattr(PACKAGE, "exec_pack_cmd", lambda cwd, cmd, name: commands.append(shlex.split(cmd)))
    PACKAGE.get_compress_cmd(args.pkg_output_dir, args, config)
    assert str(tmp_path / "release dir") in commands[0]
    assert str(tmp_path / "tools" / "makeself.sh") in commands[0]
    assert str(tmp_path / "tools" / "makeself-header.sh") in commands[0]


@pytest.mark.parametrize("additional,style,expected", CASES)
def test_cli_package_style_and_existing_controls(additional, style, expected, monkeypatch):
    assert CURRENT_INFO["product_name"] == "cann"
    assert CURRENT_INFO["func_name"] == "ops-fft"
    argv = ["package.py", "--os_arch=linux-aarch64", "--pkg-name-style=" + style] + additional
    monkeypatch.setattr(sys, "argv", argv)
    args = PACKAGE.args_parse()
    assert args.pkg_name_style == style
    actual = PACKAGE.PackageName(CURRENT_INFO, args, "9.0.0").getvalue()
    assert actual == expected


@pytest.mark.parametrize("options,expected", [
    ([], ""), (["--check_size"], "True"), (["--check_size=true"], "True"),
    (["--check_size", "True"], "True"), (["--check_size=False"], "False"),
])
def test_size_check_flag_enables_the_repack_gate(monkeypatch, options, expected):
    monkeypatch.setattr(sys, "argv", ["package.py", *options])
    assert PACKAGE.args_parse().check_size == expected


def test_makeself_keeps_quoted_archive_arguments(tmp_path):
    import shutil
    import subprocess

    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    script = (ROOT / "cmake/makeself_built_in.cmake").read_text(encoding="utf-8")
    section = script.split("# makeself打包", 1)[1].split("execute_process(", 1)[0]
    (tmp_path / "makeself.txt").write_text(
        "--cleanup 'clean dir/tool' 'cann demo.run' 'package label'", encoding="utf-8"
    )
    probe = tmp_path / "args.cmake"
    probe.write_text(
        'set(CPACK_CMAKE_BINARY_DIR "${CMAKE_CURRENT_LIST_DIR}")\nset(STAGING_DIR stage)\n'
        + section + '\nmessage("ARGS=${makeself_param_string}")\n', encoding="utf-8"
    )
    result = subprocess.run([cmake, "-P", str(probe)], capture_output=True, check=True)
    assert b"ARGS=--cleanup;clean dir/tool;stage;cann demo.run;package label" in result.stderr


@pytest.mark.parametrize("content", [b"", b"archive"])
def test_packaging_checks_staged_size_before_moving(tmp_path, content):
    import shutil
    import subprocess

    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    source = (ROOT / "cmake/makeself_built_in.cmake").read_text(encoding="utf-8")
    guard = source.split("if(NOT EXEC_RESULT EQUAL 0)", 1)[1].split("# 移动最终包", 1)[0]
    probe = tmp_path / "stage.cmake"
    probe.write_text(
        'set(STAGING_DIR "${CMAKE_CURRENT_LIST_DIR}")\nset(package_name cann.run)\n'
        "if(FALSE)" + guard, encoding="utf-8"
    )
    (tmp_path / "cann.run").write_bytes(content)
    result = subprocess.run([cmake, "-P", str(probe)], capture_output=True, check=False)
    assert (result.returncode == 0) == bool(content)


@pytest.mark.parametrize("missing,expected", [
    ("chip_name", "OPS-FFT_RUN_PACKAGE"),
    ("func_name", "950_RUN_PACKAGE"),
    (None, "950_OPS-FFT_RUN_PACKAGE"),
])
def test_run_comments_allow_optional_name_fields(monkeypatch, missing, expected):
    monkeypatch.setattr(sys, "argv", ["package.py"])
    attrs = dict(CURRENT_INFO)
    attrs.pop(missing, None)
    name = PACKAGE.PackageName(attrs, PACKAGE.args_parse(), "9.0.0")
    assert PACKAGE.get_comments(name) == expected
