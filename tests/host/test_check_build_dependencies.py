# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify scripts/check_build_dependencies.py reports both warnings and errors."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_build_dependencies.py"


def _write_pkg_version(sdk_root: Path, pkg: str, version: str) -> None:
    info = sdk_root / "share" / "info" / pkg / "version.info"
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(f"Version={version}\n", encoding="utf-8")


def _run_check(sdk_root: Path, *deps: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(sdk_root), *deps],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_invalid_versions_identify_each_failing_sdk_package(tmp_path):
    for package in ("runtime", "compiler"):
        _write_pkg_version(tmp_path, package, "8.invalid")
    result = _run_check(tmp_path, "runtime", ">=8.0", "compiler", ">=8.0")
    assert result.returncode != 0
    for package in ("runtime", "compiler"):
        assert f"{package} version is 8.invalid" in result.stderr
    assert "Invalid numeric version: 8.invalid" in result.stderr


def test_matched_alternative_does_not_hide_invalid_requirement(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0")
    for requirement in ("9.0,>=invalid", ">=8.0,<10.0,>=invalid"):
        result = _run_check(tmp_path, "runtime", requirement)
        assert result.returncode != 0
        assert "Check build dependency error!" in result.stderr


def test_multiple_lower_bounds_remain_conjunctive(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0")
    for requirement in (">=9.0,>=9.0.1", ">=9.0.1,>=9.0"):
        assert _run_check(tmp_path, "runtime", requirement).returncode != 0
    assert _run_check(tmp_path, "runtime", ">=7,<8,>=9,<10").returncode == 0


def test_exact_version_is_an_alternative_to_a_lower_bound(tmp_path):
    for version in ("8.5", "9.1"):
        _write_pkg_version(tmp_path, "runtime", version)
        assert _run_check(tmp_path, "runtime", ">=9.0,8.5").returncode == 0


def test_exact_alternative_preserves_both_interval_bounds(tmp_path):
    for version, allowed in [("8.4", False), ("8.5", True), ("9.1", True), ("10.0", False)]:
        _write_pkg_version(tmp_path, "runtime", version)
        result = _run_check(tmp_path, "runtime", ">=9.0,8.5,<10.0")
        assert (result.returncode == 0) == allowed


def test_reports_missing_version_error_alongside_version_warning(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "8.4.0")
    result = _run_check(tmp_path, "runtime", ">=9.0.0", "opbase", ">=9.0.0")
    assert result.returncode != 0
    assert "WARNING:" in result.stderr
    assert "Required runtime version is >=9.0.0, but runtime version is 8.4.0." in result.stderr
    assert "ERROR:" in result.stderr
    assert "opbase" in result.stderr
    assert "does not exist in read_pkg_version!" in result.stderr


def test_reports_parse_error_alongside_version_warning(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "8.4.0")
    _write_pkg_version(tmp_path, "opbase", "9.0.0")
    result = _run_check(tmp_path, "runtime", ">=9.0.0", "opbase", ">=invalid")
    assert result.returncode != 0
    assert "WARNING:" in result.stderr
    assert "runtime version is 8.4.0" in result.stderr
    assert "ERROR:" in result.stderr
    assert "Check build dependency error!" in result.stderr


def test_first_version_field_after_utf8_bom(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0")
    info = tmp_path / "share/info/runtime/version.info"
    info.write_text("Version=9.0\n", encoding="utf-8-sig")
    success = _run_check(tmp_path, "runtime", ">=9.0")
    assert success.returncode == 0, success.stderr
    mismatch = _run_check(tmp_path, "runtime", ">=9.1")
    assert mismatch.returncode != 0
    assert "runtime version is 9.0" in mismatch.stderr


def test_succeeds_when_all_dependencies_match(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0.0")
    _write_pkg_version(tmp_path, "opbase", "9.0.1")
    result = _run_check(tmp_path, "runtime", ">=9.0.0", "opbase", ">=9.0.0")
    assert result.returncode == 0
    assert "WARNING:" not in result.stderr
    assert "ERROR:" not in result.stderr


def test_succeeds_when_version_has_prerelease_suffix(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0.0-alpha")
    result = _run_check(tmp_path, "runtime", ">=9.0.0")
    assert result.returncode == 0
    assert "WARNING:" not in result.stderr
    assert "ERROR:" not in result.stderr


def test_rejects_empty_version_values(tmp_path):
    for idx, raw_ver in enumerate(["", "   ", "-alpha", " -alpha"]):
        sdk_root = tmp_path / f"case_{idx}"
        _write_pkg_version(sdk_root, "runtime", raw_ver)
        result = _run_check(sdk_root, "runtime", ">=9.0.0")
        assert result.returncode != 0
        assert "ERROR:" in result.stderr
        assert "empty" in result.stderr


def test_conflicting_versions_do_not_depend_on_field_order(tmp_path):
    for first, second in [("9.0", "8.0"), ("8.0", "9.0")]:
        _write_pkg_version(tmp_path, "runtime", f"{first}\nVersion={second}")
        result = _run_check(tmp_path, "runtime", ">=9.0", "missing_pkg", "1.0")
        assert "Conflicting Version fields" in result.stderr
        assert "missing_pkg" in result.stderr
        assert _run_check(tmp_path, "runtime", ">=9.0").returncode != 0

    _write_pkg_version(tmp_path, "runtime", "9.0\nVersion=9.0")
    assert _run_check(tmp_path, "runtime", ">=9.0").returncode == 0


def test_unreadable_version_does_not_abort_other_dependency_checks(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0")
    invalid = tmp_path / "share/info/runtime/version.info"
    invalid.write_bytes(b"Version=9.0\xff")
    result = _run_check(tmp_path, "runtime", "9.0", "missing_pkg", "1.0")
    assert result.returncode != 0
    assert str(invalid) in result.stderr
    assert "missing_pkg" in result.stderr
    assert "Traceback" not in result.stderr


def test_numeric_separators_cannot_raise_installed_version(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "8.4_0.0")
    result = _run_check(tmp_path, "runtime", ">=8.5")
    assert result.returncode != 0
    assert "8.4_0.0" in result.stderr


def test_numeric_separators_cannot_raise_upper_bound(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "8.6")
    result = _run_check(tmp_path, "runtime", "<8.4_0")
    assert result.returncode != 0
    assert "<8.4_0" in result.stderr


def test_valid_build_suffix_and_zero_padding(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "8.05.0-build1")
    assert _run_check(tmp_path, "runtime", ">=8.5").returncode == 0


def test_empty_build_suffix_reports_file_and_continues(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0-")
    result = _run_check(tmp_path, "runtime", ">=8.5", "missing_pkg", "1.0")
    assert result.returncode != 0
    assert "runtime" in result.stderr and "version.info" in result.stderr
    assert "empty build suffix" in result.stderr
    assert "missing_pkg" in result.stderr
    assert "Traceback" not in result.stderr


def test_long_decimal_components_compare_without_integer_conversion(tmp_path):
    padded = "0" * 5000 + "5"
    _write_pkg_version(tmp_path, "runtime", "8." + padded)
    assert _run_check(tmp_path, "runtime", "8.5.0").returncode == 0
    assert _run_check(tmp_path, "runtime", ">8.5").returncode != 0
    assert _run_check(tmp_path, "runtime", "<8." + "9" * 5000).returncode == 0


def test_check_build_deps_rejects_odd_length_deps(tmp_path):
    import importlib.util
    import pytest

    spec = importlib.util.spec_from_file_location("check_build_dependencies", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    recv = module.Receiver([], [])
    with pytest.raises(ValueError, match="even number of elements"):
        module.check_build_deps(recv, str(tmp_path), ["runtime"])

    result = _run_check(tmp_path, "runtime")
    assert result.returncode != 0
    assert "even number of elements" in result.stderr


def test_empty_sdk_cannot_resolve_packages_in_working_directory(tmp_path):
    _write_pkg_version(tmp_path, "runtime", "9.0")
    cmd = [sys.executable, str(SCRIPT), "", "runtime", ">=8.5"]
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, check=False)
    assert result.returncode != 0
    assert b"install path" in result.stderr
    cmd[2] = "."
    assert subprocess.run(cmd, cwd=tmp_path, check=False).returncode == 0


def test_dependency_name_cannot_select_metadata_outside_sdk(tmp_path):
    sdk = tmp_path / "sdk"
    _write_pkg_version(sdk, "runtime", "8.0")
    other = tmp_path / "other"
    other.mkdir()
    (other / "version.info").write_text("Version=8.0\n", encoding="utf-8")
    for name in (str(other), "../../../other", r"C:\sdk\runtime", r"..\runtime"):
        result = _run_check(sdk, name, "8.0", "missing", "8.0")
        assert "Invalid package name" in result.stderr
        assert "missing" in result.stderr
        assert _run_check(sdk, name, "8.0").returncode != 0
