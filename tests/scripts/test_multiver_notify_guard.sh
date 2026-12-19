# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -eo pipefail

# multi_version.inc eval 注入面回归（#846 script_operator.inc 已修的同型面）：
# notify_latest_manager 原以 eval 拼整条 manager.sh 命令行执行，docker_root、
# version.info 派生的 ext_params（--serial 参数等）及 version 等上游入参含
# $( )、反引号、引号等元字符时，在安装/卸载期被 eval 二次解析执行；
# multi_version_uninstall 另有两处 eval "rm -f 临时文件" 同款脆弱拼串。
# 修复后：参数经 set -- 构建、直调 manager.sh，入参一律按数据传递；临时文件直接 rm。
# 红绿：未修复版上用例 2/3 的注入载荷被执行产生标记文件 → FAIL；修复后
# 标记文件不出现，且参数 token 逐一符合预期（含空格路径为单参数、空参不增产、
# operation 居末，用例 1/4 在两个版本上均须通过，防止语义回退）。

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$(mktemp -d)
trap 'rm -rf -- "${root}"' EXIT

# shellcheck source=scripts/package/common/sh/multi_version.inc
. "${repo_root}/scripts/package/common/sh/multi_version.inc"

# 桩：包目录按包名原样返回；USE_SHARE_INFO 固定 n（不走拼接分支）。
get_package_dir() {
    printf -v "${1}" "%s" "${2}"
}
USE_SHARE_INFO="n"

fail() {
    echo "FAIL: $1" >&2
    exit 1
}

var_path="${root}/var"
mkdir -p "${var_path}"
# manager.sh 夹具：把收到的每个参数逐行写入 MANAGER_ARG_DUMP 指定文件
cat > "${var_path}/manager.sh" <<'EOF'
#!/bin/bash
: > "${MANAGER_ARG_DUMP}"
for a in "$@"; do
    printf '%s\n' "$a" >> "${MANAGER_ARG_DUMP}"
done
EOF
chmod +x "${var_path}/manager.sh"

# ---- 用例 1：常规参数按 token 原样抵达（含空格 docker_root 为单参数） ----
export MANAGER_ARG_DUMP="${root}/args1.txt"
notify_latest_manager "${var_path}" "ops_fft" "9.0.0" "9.0.0_dir" "y" \
    "/my path" "--serial 1.0" "package_installed" || fail "notify rc≠0"
printf '%s\n' --version 9.0.0 --version-dir 9.0.0_dir --package ops_fft \
    --package-dir ops_fft --install-for-all --docker-root "/my path" \
    --serial 1.0 package_installed > "${root}/expect1.txt"
diff -u "${root}/expect1.txt" "${MANAGER_ARG_DUMP}" ||
    fail "常规场景参数 token 与预期不符"

# ---- 用例 2：docker_root 含命令替换须按数据抵达（未修复版被 eval 执行产生标记） ----
m2="${root}/pwned2"
export MANAGER_ARG_DUMP="${root}/args2.txt"
notify_latest_manager "${var_path}" "ops_fft" "9.0.0" "vd2" "n" \
    '/x$(touch '"${m2}"')y' "" "package_installed" || fail "notify rc≠0"
[ ! -e "${m2}" ] || fail "docker_root 元字符被 eval 执行（命令注入）"
grep -qFx -- '/x$(touch '"${m2}"')y' "${MANAGER_ARG_DUMP}" ||
    fail "docker_root 未按单参数原样抵达 manager.sh"

# ---- 用例 3：ext_params（version.info 派生的串口参数等）命令替换不得执行 ----
m3="${root}/pwned3"
export MANAGER_ARG_DUMP="${root}/args3.txt"
notify_latest_manager "${var_path}" "ops_fft" "9.0.0" "vd3" "n" "" \
    '--serial $(touch '"${m3}"') 1.0' "package_installed" || fail "notify rc≠0"
[ ! -e "${m3}" ] || fail "ext_params 元字符被 eval 执行（命令注入）"

# ---- 用例 4：空 install_for_all/docker_root/ext_params 不增产词，operation 居末 ----
export MANAGER_ARG_DUMP="${root}/args4.txt"
notify_latest_manager "${var_path}" "ops_fft" "8.6.0" "vd4" "n" "" "" \
    "package_remove_softlink" || fail "notify rc≠0"
printf '%s\n' --version 8.6.0 --version-dir vd4 --package ops_fft \
    --package-dir ops_fft package_remove_softlink > "${root}/expect4.txt"
diff -u "${root}/expect4.txt" "${MANAGER_ARG_DUMP}" ||
    fail "空参场景参数 token 与预期不符（增产了词?）"

echo "test_multiver_notify_guard: PASS"
