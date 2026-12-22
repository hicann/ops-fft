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


"""Check package directory coverage against release-relative manifest entries."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/package"))
SPEC = importlib.util.spec_from_file_location(
    "package_manifest_tool", ROOT / "scripts/package/package.py"
)
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


def test_top_level_allowance_does_not_cover_nested_namesake(tmp_path):
    release = tmp_path / "release"
    nested = release / "plugins" / "lib"
    nested.mkdir(parents=True)
    (nested / "extra.so").touch()
    (release / "lib").mkdir()
    (release / "lib" / "listed.so").touch()
    root = str(release) + "/"
    assert not PACKAGE.check_add_dir(root, str(release), ["lib"])
    assert PACKAGE.check_add_dir(root, str(release), ["lib", "plugins/lib"])


def test_root_size_budget_covers_the_release_tree(tmp_path):
    folder = tmp_path / "lib"
    folder.mkdir()
    (folder / "fft.so").write_bytes(b"x" * 1025)
    root = str(tmp_path)
    row = ["fft", ".", "", "", "1", "soc", "product", "release"]
    assert not PACKAGE.checksum_value(row, root)
    row[4] = "2"
    assert PACKAGE.checksum_value(row, root)
    assert PACKAGE.check_add_dir(root, root, ["."])
    assert not PACKAGE.check_add_dir(root, root, ["."], False)


def test_install_parent_walk_stops_at_drive_root(monkeypatch):
    import ntpath
    from itertools import islice
    from types import SimpleNamespace
    from common.py import filelist

    monkeypatch.setattr(filelist, "os", SimpleNamespace(path=ntpath))
    parents = filelist.get_install_path_dirs(r"C:\sdk\bin\fft.dll")
    assert list(islice(parents, 5)) == [r"C:\sdk\bin", r"C:\sdk"]
    assert list(filelist.get_install_path_dirs("lib/fft.so")) == ["lib"]


def test_directory_link_target_is_not_charged_to_package(tmp_path, monkeypatch):
    import os

    folder = tmp_path / "lib"
    folder.mkdir()
    (folder / "fft.so").write_bytes(b"x" * 1025)
    row = ["fft", "lib", "", "", "1", "soc", "product", "release"]
    assert not PACKAGE.checksum_value(row, str(tmp_path))
    original = os.path.islink

    def is_link(path):
        return str(path) == str(folder) or original(path)

    monkeypatch.setattr(PACKAGE.os.path, "islink", is_link)
    assert PACKAGE.checksum_value(row, str(tmp_path))
    row[1] = "lib/"
    assert PACKAGE.checksum_value(row, str(tmp_path))


def test_manifest_selectors_validate_each_token():
    import pytest
    from common.py.utils.pkg_utils import PackageConfigError, config_feature_to_set

    for kind in ("feature", "chip"):
        for value in ("fft; all", "fft;;cpu", "fft; ", "  "):
            with pytest.raises(PackageConfigError):
                config_feature_to_set(value, kind)
        assert config_feature_to_set("fft; cpu", kind) == {"fft", "cpu"}
        assert config_feature_to_set(None, kind) == set()
