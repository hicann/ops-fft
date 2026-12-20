#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin="${PYTHON:-python3}"
tmpdir=$(mktemp -d)
trap 'rm -rf "${tmpdir}"' EXIT

gen_timestamp() {
    local tag="$1" out="$2"
    tagInfo="${tag}" "${python_bin}" "${repo_root}/scripts/generate_version_info.py" --output "${out}" 9.0.0
    sed -n 's/^timestamp=//p' "${out}"
}

assert_valid_fallback() {
    local tag="$1" invalid_ts="$2"
    local ts
    ts=$(gen_timestamp "${tag}" "${tmpdir}/invalid.info")
    [[ "${ts}" =~ ^[0-9]{8}_[0-9]{6}([0-9]{3})?$ ]]
    [[ "${ts}" != "${invalid_ts}" ]]
    [[ "${ts}" =~ ^20[0-9]{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])_([01][0-9]|2[0-3])[0-5][0-9][0-5][0-9]([0-9]{3})?$ ]]
}

# issue #778: syntactically formatted but nonexistent dates/times must fall back.
assert_valid_fallback "nightly_20250229_123456_release" 20250229_123456
assert_valid_fallback "nightly_20261231_240000001_release" 20261231_240000001
assert_valid_fallback "nightly_20261231_126000_release" 20261231_126000

# Valid leap day and millisecond timestamps remain unchanged.
[[ "$(gen_timestamp "nightly_20240229_123456_release" "${tmpdir}/leap.info")" == "20240229_123456" ]]
[[ "$(gen_timestamp "nightly_20261231_235959123_release" "${tmpdir}/millis.info")" == "20261231_235959123" ]]

echo "test_generate_version_info: PASS"
