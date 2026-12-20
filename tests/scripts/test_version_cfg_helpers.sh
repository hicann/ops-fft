#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=../../scripts/package/common/sh/version_cfg.inc
source "${repo_root}/scripts/package/common/sh/version_cfg.inc"
# shellcheck source=../../scripts/package/common/sh/common_func_v2.inc
source "${repo_root}/scripts/package/common/sh/common_func_v2.inc"

# issue #823: odd remaining arguments must return instead of spinning on shift 2.
out1=""
__index_list_by_cut "a b c" 0 out1 1
[[ "${out1}" == "a" ]]
out2=""
__index_list "a b c" 0 out2 1
[[ "${out2}" == "a" ]]
out3=""
__index_list_by_cut "a b c" 0 out3 2 out4
[[ "${out3}" == "a" && "${out4}" == "c" ]]

# issue #823: directory paths containing spaces must survive indirect assignment.
dir="/tmp/version cfg dir"
get_version_cfg_path out_path "${dir}"
[[ "${out_path}" == "${dir}/version.cfg" ]]
get_version_cfg_new_path out_new_path "${dir}"
[[ "${out_new_path}" == "${dir}/version.cfg.new" ]]

echo "test_version_cfg_helpers: PASS"
