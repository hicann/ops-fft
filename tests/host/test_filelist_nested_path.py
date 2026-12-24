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
"""Verify nested path detection in check_nested_path_in_filelist."""

import posixpath
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/package"))

from common.py import filelist  # noqa: E402
from common.py.filelist import (  # noqa: E402
    FileItem,
    check_nested_path_in_filelist,
    transform_nested_path_in_filelist,
)
from common.py.utils.pkg_utils import FilelistError  # noqa: E402


def _make_item(op: str, rel_path: str, is_dir: bool = False) -> FileItem:
    return FileItem(
        module="ops_fft",
        operation=op,
        relative_path_in_pkg=rel_path,
        relative_install_path=rel_path,
        is_in_docker="N",
        permission="644",
        owner_group="root:root",
        install_type="all",
        softlink=[],
        feature=set(),
        is_common_path="N",
        configurable="NA",
        hash_value="",
        block="0",
        pkg_inner_softlink=[],
        chip=set(),
        is_dir=is_dir,
    )


def test_check_nested_path_rejects_parent_child_pairs(monkeypatch):
    monkeypatch.setattr(filelist, "os", SimpleNamespace(path=posixpath))
    parent_copy = _make_item("copy", "opp/dir", is_dir=True)
    child_copy = _make_item("copy", "opp/dir/item.txt")
    with pytest.raises(FilelistError, match="nested paths"):
        check_nested_path_in_filelist([parent_copy, child_copy])

    parent_entity = _make_item("copy_entity", "opp/dir", is_dir=True)
    with pytest.raises(FilelistError, match="nested paths"):
        transform_nested_path_in_filelist([parent_entity, child_copy])


def test_check_nested_path_allows_siblings_and_dedups_copy(monkeypatch):
    monkeypatch.setattr(filelist, "os", SimpleNamespace(path=posixpath))
    sibling_a = _make_item("copy", "opp/dir/a.txt")
    sibling_b = _make_item("copy", "opp/dir/b.txt")
    assert check_nested_path_in_filelist([sibling_a, sibling_b]) is not None

    parent_copy = _make_item("copy", "opp/dir", is_dir=True)
    child_copy = _make_item("copy", "opp/dir/a.txt")
    transformed = transform_nested_path_in_filelist([parent_copy, child_copy])
    assert any(item.operation == "del" and item.relative_install_path == "opp/dir/a.txt" for item in transformed)
