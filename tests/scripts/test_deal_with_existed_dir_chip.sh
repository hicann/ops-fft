#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

sed 's/\r$//' "$repo_root/scripts/package/common/sh/common_func_v2.inc" > "$tmp/cf2.inc"
sed 's/\r$//' "$repo_root/scripts/package/common/sh/common_func.inc" > "$tmp/cf1.inc"
sed 's/\r$//' "$repo_root/scripts/package/common/sh/install_common_parser.sh" > "$tmp/icp.sh"

# shellcheck disable=SC1091
. "$tmp/cf2.inc"
# shellcheck disable=SC1091
. "$tmp/cf1.inc"
eval "$(awk '/^deal_with_existed_dir\(\) \{/{f=1} f{print} f&&/^\}/{exit}' "$tmp/icp.sh")"

mkdir -p "$tmp/inst/include"
cat > "$tmp/fl.csv" <<'EOF'
module,operation,relative_path_in_pkg,relative_install_path,is_in_docker,permission,owner:group,install_type,softlink,feature,is_common_path,configurable,hash,block,pkg_inner_softlink,chip
NA,mkdir,NA,aarch64-linux/include,TRUE,550,r:r,all,include,all,Y,FALSE,NA,OpsFft,NA,910b
NA,copy,include/a.h,aarch64-linux/include/a.h,TRUE,440,r:r,all,NA,all,Y,FALSE,NA,OpsFft,NA,910b
NA,move,include/b.h,aarch64-linux/include/b.h,TRUE,440,r:r,all,NA,all,Y,FALSE,NA,OpsFft,NA,all
EOF

deal_with_existed_dir "$tmp/inst" include "$tmp/fl.csv"

expected_mkdir='NA,mkdir,NA,aarch64-linux/include,TRUE,550,r:r,all,NA,all,Y,FALSE,NA,OpsFft,NA,910b'
expected_copy='NA,copy,include/a.h,aarch64-linux/include/a.h,TRUE,440,r:r,all,include/a.h,all,Y,FALSE,NA,OpsFft,NA,910b'
expected_move='NA,move,include/b.h,aarch64-linux/include/b.h,TRUE,440,r:r,all,include/b.h,all,Y,FALSE,NA,OpsFft,NA,all'

grep -Fxq "$expected_mkdir" "$tmp/fl.csv" || {
    echo "FAIL: mkdir row did not preserve column 16 chip:" >&2
    cat "$tmp/fl.csv" >&2
    exit 1
}
grep -Fxq "$expected_copy" "$tmp/fl.csv" || {
    echo "FAIL: copy row did not preserve column 16 chip:" >&2
    cat "$tmp/fl.csv" >&2
    exit 1
}
grep -Fxq "$expected_move" "$tmp/fl.csv" || {
    echo "FAIL: move row did not preserve column 16 chip:" >&2
    cat "$tmp/fl.csv" >&2
    exit 1
}

filtered_count=$(tail -n +2 "$tmp/fl.csv" | filter_feature_param "all n 910b" | wc -l)
if [ "$filtered_count" -ne 3 ]; then
    echo "FAIL: expected 3 rows after filter_feature_param 'all n 910b', got $filtered_count" >&2
    exit 1
fi

echo "PASS: deal_with_existed_dir preserves column 16 (chip) for downstream filter_feature_param"
