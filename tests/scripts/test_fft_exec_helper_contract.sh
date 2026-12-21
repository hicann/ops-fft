# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住七个 exec 入口共享的宿主助手 fft_exec_helper.h：orderedFactorize（升序全质因子+剩余项）、
# deDuplicates（仅相邻）、Support/RADIX 字面表、ChooseRadix 决策矩阵、异常屏障三路径收敛、
# SocVersionToString 映射、入口/类型宏返回码。此前 tests/ 零直接引用，入口级测试仅以固定 n 值
# 间接牵连部分流程；dedup/SoC 字符串/宏 rank 臂/空集落点/异常收敛等面完全无看守，此处一次钉全。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
helper_header="${repo_root}/src/common/host/fft_exec_helper.h"
grep -q 'orderedFactorize(int64_t size)' "$helper_header" || { echo "FAIL: orderedFactorize missing" >&2; exit 1; }
grep -q 'inline int ChooseRadix' "$helper_header" || { echo "FAIL: ChooseRadix missing" >&2; exit 1; }
grep -q 'AclfftExecGuardExceptions' "$helper_header" || { echo "FAIL: exception guard missing" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1; then
    echo "test_fft_exec_helper_contract: SKIP (g++ required)"
    exit 0
fi
tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/stubs/acl" "$tmp_dir/stubs/tiling/platform"
cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
EOF
# SocVersion 枚举按 toolkit 头同名同序镜像：字符串映射契约钉在真实值域上
cat > "$tmp_dir/stubs/tiling/platform/platform_ascendc.h" <<'EOF'
#pragma once
#include <cstdint>
namespace platform_ascendc {
enum class SocVersion {
    ASCEND910 = 0, ASCEND910B, ASCEND310P, ASCEND310B, ASCEND950, ASCEND910_55, AS31XM1,
    ASCEND031, ASCEND035, ASCEND310, ASCEND610, ASCEND610Lite, ASCEND910_93, BS9SX1A,
    BS9SX2A, HI3796CV300CS, HI3796CV300ES, MC61AM21A, MC62CM12A, SD3403, KIRINX90,
    KIRIN9030, RESERVED_VERSION = 99999
};
}
EOF
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>
#include "fft_exec_helper.h"
// 契约字面量独立于头文件常量：常量漂移由 rc=20 单独拦，决策矩阵不受其牵动
static constexpr int64_t LIT_R2 = 2, LIT_MIX = -2, LIT_ANY = -1;
static int g_rc = 0;
#define CHECK(cond, code) do { if (!(cond)) { g_rc = (code); return; } } while (0)
// 独立 oracle：试除法升序全质因子（与实现的 size/factor 界+剩余项路径不同构）
static std::vector<int64_t> oracle_factorize(int64_t n)
{
    std::vector<int64_t> out;
    if (n <= 0) return out;
    for (int64_t d = 2; d * d <= n; ++d)
        while (n % d == 0) { out.push_back(d); n /= d; }
    if (n > 1) out.push_back(n);
    return out;
}
static void CheckFactorize()
{
    for (int64_t n = 1; n <= 8192; ++n)
        CHECK(orderedFactorize(n) == oracle_factorize(n), 21);
    CHECK(orderedFactorize(0).empty() && orderedFactorize(-5).empty(), 21);
    std::vector<int64_t> v2(27, 2), v28_3(28, 2);
    v28_3.push_back(3); // 3*2^28：#187 超界例的分解形态
    const std::pair<int64_t, std::vector<int64_t>> spots[] = {
        {1, {}}, {2, {2}}, {4, {2, 2}}, {6, {2, 3}}, {49, {7, 7}}, {65537, {65537}}, {99991, {99991}},
        {99991LL * 99991, {99991, 99991}}, {1LL << 27, v2}, {3LL * (1LL << 28), v28_3},
        {2147483647LL, {2147483647LL}}, };
    for (const auto& s : spots)
        CHECK(orderedFactorize(s.first) == s.second, 22);
}
static void CheckDedupAndSupport()
{
    CHECK(deDuplicates({}).empty(), 23);
    CHECK((deDuplicates({5}) == std::vector<int64_t>{5}), 23);
    // 仅相邻去重：{1,1,2,2,3,1} -> {1,2,3,1}；全局集合语义会误得 {1,2,3}
    CHECK((deDuplicates({1, 1, 2, 2, 3, 1}) == std::vector<int64_t>{1, 2, 3, 1}), 23);
    CHECK((deDuplicates({2, 3, 2, 3}) == std::vector<int64_t>{2, 3, 2, 3}), 23);
    CHECK((deDuplicates({7, 7, 7}) == std::vector<int64_t>{7}), 23);
    CHECK(Support({2, 3}, {2, 3}) && !Support({2, 5}, {2, 3}) && Support({}, {2, 3}), 24);
    const std::vector<int64_t> mix{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};
    CHECK((RADIX_2 == std::vector<int64_t>{2}) && (RADIX_MIX == mix), 24);
    CHECK(Support({47}, RADIX_MIX) && !Support({53}, RADIX_MIX), 24);
}
static void CheckChooseRadix()
{
    // C2C 专属分支：纯 2 因子（含空集真空真）落 radix-2；域内混合落 mix；域外落 ANY
    CHECK(ChooseRadix(ACLFFT_C2C, {2}) == LIT_R2, 25);
    CHECK(ChooseRadix(ACLFFT_C2C, {2, 2, 2}) == LIT_R2, 25);
    CHECK(ChooseRadix(ACLFFT_C2C, {}) == LIT_R2, 25);
    CHECK(ChooseRadix(ACLFFT_C2C, {3}) == LIT_MIX, 25);
    CHECK(ChooseRadix(ACLFFT_C2C, {2, 3}) == LIT_MIX, 25);
    CHECK(ChooseRadix(ACLFFT_C2C, {47}) == LIT_MIX, 25);
    CHECK(ChooseRadix(ACLFFT_C2C, {53}) == LIT_ANY, 25);
    CHECK(ChooseRadix(ACLFFT_C2C, {2, 53}) == LIT_ANY, 25);
    // 非 C2C 无 radix-2 分支：空集落 mix（与 C2C 空集落 2 不同）
    CHECK(ChooseRadix(ACLFFT_R2C, {2, 2}) == LIT_MIX, 25);
    CHECK(ChooseRadix(ACLFFT_R2C, {}) == LIT_MIX, 25);
    CHECK(ChooseRadix(ACLFFT_R2C, {53}) == LIT_ANY, 25);
    CHECK(ChooseRadix(ACLFFT_C2R, {}) == LIT_MIX && ChooseRadix(ACLFFT_C2R, {3, 5}) == LIT_MIX, 25);
}
static void CheckExceptionGuard()
{
#define THROWER(BODY) []() -> aclfftResult { throw BODY; }
    CHECK(AclfftExecGuardExceptions("e", [] { return ACLFFT_SUCCESS; }) == ACLFFT_SUCCESS, 26);
    CHECK(AclfftExecGuardExceptions("e", THROWER(std::bad_alloc())) == ACLFFT_INTERNAL_ERROR, 26);
    CHECK(AclfftExecGuardExceptions("e", THROWER(std::runtime_error("x"))) == ACLFFT_INTERNAL_ERROR, 26);
    // catch-all 兜底非 std::exception 派生异常（#689 口径）
    CHECK(AclfftExecGuardExceptions("e", THROWER(42)) == ACLFFT_INTERNAL_ERROR, 26);
}
static void CheckSocStrings()
{
    using SV = platform_ascendc::SocVersion;
    const std::pair<SV, const char*> map[] = {
        {SV::ASCEND910, "Ascend910"}, {SV::ASCEND910B, "Ascend910B"}, {SV::ASCEND950, "Ascend950"},
        {SV::ASCEND310P, "Ascend310P"}, {SV::ASCEND310B, "Ascend310B"}, {SV::ASCEND910_93, "Ascend910_93"},
        // 未映射值域一律 Unknown（含 RESERVED 与越界铸造值）
        {SV::ASCEND910_55, "Unknown"}, {SV::ASCEND310, "Unknown"}, {SV::RESERVED_VERSION, "Unknown"},
        {static_cast<SV>(12345), "Unknown"},
    };
    for (const auto& m : map)
        CHECK(std::strcmp(SocVersionToString(m.first), m.second) == 0, 27);
}
static aclfftResult RunEntryChecks(aclfftHandle_t* impl, const void* i, const void* o)
{
    ACLFFT_EXEC_1D_ENTRY_CHECKS(impl, i, o, "contract");
    return ACLFFT_SUCCESS;
}
static aclfftResult RunExpectType(aclfftHandle_t* impl, aclfftType expected)
{
    ACLFFT_EXEC_EXPECT_TYPE(impl, expected, "contract");
    return ACLFFT_SUCCESS;
}
static void CheckMacros()
{
    int dummy = 0;
    aclfftHandle_t impl;
    impl.is_initialized = false; impl.rank = 1; impl.type = ACLFFT_C2C;
    CHECK(RunEntryChecks(nullptr, &dummy, &dummy) == ACLFFT_INVALID_VALUE, 28);
    CHECK(RunEntryChecks(&impl, nullptr, &dummy) == ACLFFT_INVALID_VALUE, 28);
    CHECK(RunEntryChecks(&impl, &dummy, nullptr) == ACLFFT_INVALID_VALUE, 28);
    CHECK(RunEntryChecks(&impl, &dummy, &dummy) == ACLFFT_INVALID_PLAN, 28);
    impl.is_initialized = true; impl.rank = 2;
    CHECK(RunEntryChecks(&impl, &dummy, &dummy) == ACLFFT_INVALID_VALUE, 28);
    impl.rank = 1;
    CHECK(RunEntryChecks(&impl, &dummy, &dummy) == ACLFFT_SUCCESS, 28);
    CHECK(RunExpectType(&impl, ACLFFT_C2C) == ACLFFT_SUCCESS, 29);
    impl.type = ACLFFT_R2C;
    CHECK(RunExpectType(&impl, ACLFFT_C2C) == ACLFFT_INVALID_TYPE, 29);
    CHECK(RunExpectType(&impl, ACLFFT_R2C) == ACLFFT_SUCCESS, 29);
}
static void CheckConstants()
{
    CHECK(K_RADIX_2 == LIT_R2 && K_RADIX_MIX == LIT_MIX && K_RADIX_ANY == LIT_ANY, 20);
    CHECK(K_N_FFT_256 == 256 && K_N_FFT_32768 == 32768, 20);
}
int main()
{
    CheckConstants();
    if (g_rc == 0) CheckFactorize();
    if (g_rc == 0) CheckDedupAndSupport();
    if (g_rc == 0) CheckChooseRadix();
    if (g_rc == 0) CheckExceptionGuard();
    if (g_rc == 0) CheckSocStrings();
    if (g_rc == 0) CheckMacros();
    return g_rc;
}
EOF
g++ -std=c++17 -I"$tmp_dir/stubs" -I"$repo_root/include" -I"$repo_root/lib" \
    -I"$repo_root/src/common/host" "$tmp_dir/driver.cpp" -o "$tmp_dir/helper_contract"
rc=0
"$tmp_dir/helper_contract" 2>/dev/null || rc=$?
case "$rc" in
    0) ;;
    20) echo "FAIL: exec helper constants drifted from pinned contract values" >&2; exit 1 ;;
    21) echo "FAIL: orderedFactorize deviates from independent factorization oracle (scan/edges)" >&2; exit 1 ;;
    22) echo "FAIL: orderedFactorize spot cases regressed (prime/semiprime/2^k/#187 boundary)" >&2; exit 1 ;;
    23) echo "FAIL: deDuplicates no longer adjacent-only dedup" >&2; exit 1 ;;
    24) echo "FAIL: Support subset semantics or RADIX_2/RADIX_MIX literal table regressed" >&2; exit 1 ;;
    25) echo "FAIL: ChooseRadix decision matrix regressed (C2C radix-2 branch / mix / ANY)" >&2; exit 1 ;;
    26) echo "FAIL: exception guard no longer converges all paths to INTERNAL_ERROR" >&2; exit 1 ;;
    27) echo "FAIL: SocVersionToString mapping regressed (product names / Unknown fallback)" >&2; exit 1 ;;
    28) echo "FAIL: ACLFFT_EXEC_1D_ENTRY_CHECKS contract regressed (null/plan/rank)" >&2; exit 1 ;;
    29) echo "FAIL: ACLFFT_EXEC_EXPECT_TYPE contract regressed (#191/#281)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac
echo "test_fft_exec_helper_contract: PASS"
