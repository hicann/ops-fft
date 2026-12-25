# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Repeated --cases names should be compared once in first-seen order."""

import importlib.util
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src/common/host/test_helper.py"

# Failure classes that may interrupt golden generation mid-write. SystemExit is
# referenced only here at module level: test functions must not raise it directly
# (G.ERR.11 allows SystemExit outside function bodies).
INTERRUPTION_FAILURES = (OSError, KeyboardInterrupt, SystemExit)


def load_case_helper(monkeypatch):
    spec = importlib.util.spec_from_file_location("fft_case_helper", SOURCE)
    helper = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "numpy", ModuleType("numpy"))
        imports.setitem(sys.modules, "torch", ModuleType("torch"))
        spec.loader.exec_module(helper)
    return helper


@pytest.mark.parametrize("options", [[], ["--case", "fft"], ["--cases", "fft"]])
def test_duplicate_generator_names_keep_previous_data(tmp_path, monkeypatch, options):
    helper = load_case_helper(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["generate", *options])
    original = tmp_path / "fft_golden.bin"
    original.write_bytes(b"previous")
    configs = [{"name": "fft", "n": 8}, {"name": "fft", "n": 16}]
    calls = []
    assert helper.gen_main(configs, lambda cfg, seed: calls.append(cfg)) == 1
    assert original.read_bytes() == b"previous"
    assert not calls


@pytest.mark.parametrize("selector", [[], ["--case", "fft"], ["--cases", "fft"]])
@pytest.mark.parametrize("failure", INTERRUPTION_FAILURES)
def test_interrupted_generator_discards_partial_golden(tmp_path, monkeypatch, selector, failure):
    helper = load_case_helper(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["generate", *selector])
    neighbor = tmp_path / "fft_b8_golden.bin"
    neighbor.write_bytes(b"keep")

    def fail_after_write(config, seed):
        (tmp_path / "fft_golden.bin").write_bytes(b"partial")
        raise failure("write failed")

    with pytest.raises(failure, match="write failed"):
        helper.gen_main([{"name": "fft"}], fail_after_write)
    assert not (tmp_path / "fft_golden.bin").exists()
    assert neighbor.read_bytes() == b"keep"


def test_compare_deduplicates_case_filter(tmp_path, monkeypatch, caplog):
    helper = load_case_helper(monkeypatch)
    caplog.set_level(logging.INFO, logger=helper.logger.name)
    compared = []

    def compare(_directory, name, _atol, _rtol):
        compared.append(name)
        return True

    monkeypatch.setattr(helper, "compare_one", compare)
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare", "--cases", "batch_c,batch_a,batch_c,unknown,unknown"],
    )
    configs = {name: {"atol": 0, "rtol": 0} for name in ("batch_a", "batch_c")}
    assert helper.compare_main(str(tmp_path), configs) == 1
    assert compared == ["batch_c", "batch_a"]
    assert caplog.text.count("[FAIL] unknown:") == 1
    assert "总测试数=3, 通过=2, 失败=1" in caplog.text


@pytest.mark.parametrize("command", ["compare", "gen"])
def test_case_and_cases_are_mutually_exclusive(command, tmp_path, monkeypatch, caplog):
    helper = load_case_helper(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", [command, "--case", "batch_a", "--cases", "batch_b"]
    )
    golden = tmp_path / "batch_a_golden.bin"
    golden.write_bytes(b"test artifact")

    def unexpected_call(*args, **kwargs):
        pytest.fail("conflicting options reached case execution")

    monkeypatch.setattr(helper, "compare_one", unexpected_call)
    if command == "compare":
        status = helper.compare_main(str(tmp_path), {"batch_a": {"atol": 0, "rtol": 0}})
    else:
        status = helper.gen_main([{"name": "batch_a"}], unexpected_call)

    assert status == 2
    assert "not allowed with argument --case" in caplog.text
    assert golden.read_bytes() == b"test artifact"


@pytest.mark.parametrize("seed", [-(2**63) - 1, 2**64])
def test_invalid_seed_keeps_previous_generation(tmp_path, seed):
    root = SOURCE.parents[3]
    relative = Path("src/fft2_d/tests/fft2_d_data/gen_data.py")
    script = tmp_path / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(root / relative, script)
    helper = tmp_path / SOURCE.relative_to(root)
    helper.parent.mkdir(parents=True)
    shutil.copyfile(SOURCE, helper)

    case = "dd_32x32_forward"
    golden = script.parent / f"{case}_golden.bin"
    golden.write_bytes(b"previous")
    result = subprocess.run(
        [sys.executable, str(script), "--case", case, "--seed", str(seed)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert "seed out of range" in result.stderr
    assert golden.read_bytes() == b"previous"


@pytest.mark.parametrize("seed", [-(2**63), 2**64 - 1])
def test_generator_accepts_seed_endpoints(tmp_path, monkeypatch, seed):
    helper = load_case_helper(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["generate", "--seed", str(seed)])
    received = []
    assert (
        helper.gen_main([{"name": "selected"}], lambda cfg, n: received.append(n)) == 0
    )
    assert received == [seed]


def test_comparison_requires_independent_artifacts(tmp_path, monkeypatch):
    import os

    helper = load_case_helper(monkeypatch)
    golden = tmp_path / "fft_golden.bin"
    output = tmp_path / "fft_output.bin"
    golden.write_bytes(b"data")
    os.link(golden, output)
    monkeypatch.setattr(helper, "read_comparison_file", lambda path: Path(path).read_bytes())
    monkeypatch.setattr(helper, "comparison_details", lambda a, b, *_: (a == b, "equal"))
    assert not helper.compare_one(tmp_path, "fft", 0, 0)
    output.unlink()
    output.write_bytes(golden.read_bytes())
    assert helper.compare_one(tmp_path, "fft", 0, 0)


@pytest.mark.parametrize("selector", [[], ["--case", "fft"], ["--cases", "fft"]])
def test_generator_reuses_one_shot_configs(tmp_path, monkeypatch, selector):
    helper = load_case_helper(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["generate", *selector])
    received = []
    configs = iter([{"name": "fft"}])
    assert helper.gen_main(configs, lambda cfg, _: received.append(cfg["name"])) == 0
    assert received == ["fft"]
    assert helper.gen_main(iter([]), lambda *_: None) != 0


@pytest.mark.parametrize("name", [r"C:\other", "C:other", r"..\other", "dir/case"])
def test_case_path_checks_are_host_independent(monkeypatch, name):
    helper = load_case_helper(monkeypatch)
    assert not helper.valid_case_name(name)


def test_case_path_is_rejected_before_cleanup_or_comparison(tmp_path, monkeypatch):
    helper = load_case_helper(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "argv", ["generate"])
    outside = tmp_path / "other_output.bin"
    outside.write_bytes(b"previous")
    original = work / "fft_output.bin"
    original.write_bytes(b"keep")
    calls = []
    configs = [{"name": "fft"}, {"name": "../other"}]
    assert helper.gen_main(configs, lambda cfg, seed: calls.append(cfg)) == 1
    assert outside.read_bytes() == b"previous"
    assert original.read_bytes() == b"keep"
    assert not calls
    monkeypatch.setattr(sys, "argv", ["compare", "--case", "../other"])
    (tmp_path / "other_golden.bin").touch()
    monkeypatch.setattr(helper, "compare_one", lambda *args, **kwargs: True)
    assert helper.compare_main(work, {"../other": {"atol": 0, "rtol": 0}}) == 1
    assert outside.read_bytes() == b"previous"
