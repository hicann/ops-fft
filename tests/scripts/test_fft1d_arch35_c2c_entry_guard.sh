# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住 aclfftExecC2C_1D（arch35，Ascend950 主 C2C 通道）：本文件是七算子 exec 入口中
# 目前在 tests/ 下零编译覆盖的唯一一个（arch32 版由 test_fft1d_c2c_entry_guard.sh 钉住）。
# 编译真实入口（桩掉 acl/平台/设备发射），断言守卫链（#73 空指针、#191 未初始化优先于
# rank、#134 方向域、正域防回绕、类型匹配）、#495 平台判空、#75 Ascend950 纵向拒绝、
# 基数分派（K_RADIX_2/K_RADIX_MIX/K_RADIX_ANY→#97 翻译）、SoC 门与 #664 异常屏障。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/fft1_d/arch35/fft1_d_exec_api.cpp"
grep -q 'static aclfftResult AclfftExecC2C1DInner' "$source_file" || { echo "FAIL: inner split missing" >&2; exit 1; }
grep -qF 'AclfftExecGuardExceptions(' "$source_file" || { echo "FAIL: exception wrapper missing" >&2; exit 1; }
grep -q 'aclfftResult aclfftExecC2C_1D(aclfftHandle plan,' "$source_file" \
    || { echo "FAIL: aclfftExecC2C_1D entry signature changed in ${source_file}" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1; then
    echo "test_fft1d_arch35_c2c_entry_guard: SKIP (g++ required)"
    exit 0
fi
tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/stubs/acl" "$tmp_dir/stubs/tiling/platform"
cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
EOF
cat > "$tmp_dir/stubs/tiling/platform/platform_ascendc.h" <<'EOF'
#pragma once
#include <cstdint>
namespace platform_ascendc {
enum class SocVersion { ASCEND910, ASCEND910B, ASCEND950, ASCEND310P, ASCEND310B, ASCEND910_93 };
inline int g_force_null_instance = 0;
inline int g_soc_index = 2; /* 2=ASCEND950（缺省路径），1=ASCEND910B（门拒绝路径） */
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        if (g_force_null_instance) return nullptr;
        static PlatformAscendCManager inst;
        return &inst;
    }
    SocVersion GetSocVersion() {
        return g_soc_index == 1 ? SocVersion::ASCEND910B : SocVersion::ASCEND950;
    }
};
}
EOF
cat > "$tmp_dir/device_stub.cpp" <<'EOF'
#include <cstdint>
#include <new>
#include <stdexcept>
#include "acl/acl.h"
int failureMode = 0, g_stubErr = 0, g_c2c = 0, g_mix = 0;
uint32_t g_n = 0, g_batch = 0;
int32_t g_norm = -9;
int g_fwd = -9;
void* g_stream = nullptr;
struct CustomNonStdError {};
static void MaybeThrow()
{
    if (failureMode == 1) throw std::bad_alloc();
    if (failureMode == 2) throw std::runtime_error("injected");
    if (failureMode == 3) throw CustomNonStdError{};
}
extern "C" aclError aclfftFft1DC2C(float*, float*, uint32_t n, int32_t norm, uint32_t batch, int isForward,
                                   void* stream) {
    MaybeThrow(); ++g_c2c; g_n = n; g_norm = norm; g_batch = batch; g_fwd = isForward; g_stream = stream;
    return g_stubErr;
}
extern "C" aclError aclfftFft1DC2CMix(float*, float*, uint32_t n, int32_t norm, uint32_t batch, int isForward,
                                      void* stream) {
    MaybeThrow(); ++g_mix; g_n = n; g_norm = norm; g_batch = batch; g_fwd = isForward; g_stream = stream;
    return g_stubErr;
}
EOF
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"
#include "tiling/platform/platform_ascendc.h"
extern int failureMode, g_stubErr, g_c2c, g_mix, g_fwd;
extern uint32_t g_n, g_batch; extern int32_t g_norm; extern void* g_stream;
extern "C" aclfftResult aclfftExecC2C_1D(aclfftHandle plan, aclfftComplex* idata,
                                         aclfftComplex* odata, int direction);
#define CHK(cond, code) do { if (!(cond)) { return code; } } while (0)
static void ResetStubs()
{
    failureMode = 0; g_stubErr = 0; g_c2c = 0; g_mix = 0; g_n = 0; g_batch = 0;
    g_norm = -9; g_fwd = -9; g_stream = nullptr;
    platform_ascendc::g_force_null_instance = 0; platform_ascendc::g_soc_index = 2;
}
static aclfftHandle_t MakePlan(int32_t n, int32_t batch, int32_t stride0, int32_t norm)
{
    aclfftHandle_t plan;
    plan.is_initialized = true; plan.rank = 1; plan.lengths[0] = n; plan.batch = batch;
    plan.stride[0] = stride0; plan.type = ACLFFT_C2C; plan.normMode = norm;
    plan.stream = reinterpret_cast<aclrtStream>(0x5eed);
    return plan;
}
int main()
{
    aclfftComplex idata[1536] = {};
    aclfftComplex odata[1536] = {};
    const aclrtStream kSentinel = reinterpret_cast<aclrtStream>(0x5eed);
    aclfftHandle_t p;
    ResetStubs(); p = MakePlan(512, 8, 1, 2);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_SUCCESS && g_c2c == 1 && g_mix == 0
        && g_n == 512 && g_batch == 8 && g_fwd == 1 && g_norm == 2 && g_stream == kSentinel, 1);
    ResetStubs(); p = MakePlan(512, 8, 1, 0);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_BACKWARD) == ACLFFT_SUCCESS && g_c2c == 1 && g_fwd == 0, 2);
    ResetStubs(); p = MakePlan(1536, 8, 1, 0);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_SUCCESS && g_mix == 1 && g_c2c == 0
        && g_n == 1536, 3);
    ResetStubs(); p = MakePlan(53, 8, 1, 0);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_NOT_IMPLEMENTED && g_c2c == 0 && g_mix == 0, 4);
    ResetStubs(); g_stubErr = 500000; p = MakePlan(512, 8, 1, 0);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_EXEC_FAILED, 19);
    ResetStubs(); platform_ascendc::g_soc_index = 1; p = MakePlan(512, 8, 1, 0);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_EXEC_FAILED && g_c2c == 0 && g_mix == 0, 6);
    ResetStubs(); platform_ascendc::g_force_null_instance = 1; p = MakePlan(512, 8, 1, 0);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INTERNAL_ERROR, 7);
    ResetStubs(); p = MakePlan(512, 8, 2, 0);
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_NOT_IMPLEMENTED && g_c2c == 0 && g_mix == 0, 5);
    ResetStubs(); p = MakePlan(512, 8, 1, 0);
    failureMode = 1; CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INTERNAL_ERROR, 20);
    failureMode = 2; CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INTERNAL_ERROR, 21);
    failureMode = 3; CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INTERNAL_ERROR, 22);
    CHK(aclfftExecC2C_1D(nullptr, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 8);
    CHK(aclfftExecC2C_1D(&p, nullptr, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 9);
    CHK(aclfftExecC2C_1D(&p, idata, nullptr, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 10);
    p.is_initialized = false; p.rank = 0;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_PLAN, 11);
    p = MakePlan(512, 8, 1, 0); p.rank = 2;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 12);
    p = MakePlan(512, 8, 1, 0); p.type = ACLFFT_R2C;
    CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_TYPE, 13);
    p = MakePlan(512, 8, 1, 0); CHK(aclfftExecC2C_1D(&p, idata, odata, 0) == ACLFFT_INVALID_VALUE, 14);
    p = MakePlan(0, 8, 1, 0); CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 15);
    p = MakePlan(512, 0, 1, 0); CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 16);
    p = MakePlan(512, 8, 0, 0); CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 17);
    p = MakePlan(-1, 8, 1, 0); CHK(aclfftExecC2C_1D(&p, idata, odata, ACLFFT_FORWARD) == ACLFFT_INVALID_VALUE, 18);
    return 0;
}
EOF
g++ -std=c++17 -I"$tmp_dir/stubs" -I"$repo_root/include" -I"$repo_root/lib" \
    -I"$repo_root/src/common/host" -I"$repo_root/src/fft1_d" \
    "$source_file" "$tmp_dir/device_stub.cpp" "$tmp_dir/driver.cpp" -o "$tmp_dir/entry_guard"
rc=0
"$tmp_dir/entry_guard" 2>/dev/null || rc=$?
case "$rc" in
    0) ;;
    1) echo "FAIL: radix-2 dispatch or norm/stream passthrough regressed" >&2; exit 1 ;;
    2) echo "FAIL: BACKWARD direction mapping regressed" >&2; exit 1 ;;
    3) echo "FAIL: mix-radix dispatch regressed" >&2; exit 1 ;;
    4) echo "FAIL: unsupported-radix NOT_IMPLEMENTED translation (#97) regressed" >&2; exit 1 ;;
    5) echo "FAIL: VERTICAL layout rejection on Ascend950 (#75) regressed" >&2; exit 1 ;;
    6) echo "FAIL: non-Ascend950 SoC not rejected (EXEC_FAILED) regressed" >&2; exit 1 ;;
    7) echo "FAIL: null platform manager not handled (#495)" >&2; exit 1 ;;
    8) echo "FAIL: null plan not rejected (#73)" >&2; exit 1 ;;
    9) echo "FAIL: null idata not rejected (#73)" >&2; exit 1 ;;
    10) echo "FAIL: null odata not rejected (#73)" >&2; exit 1 ;;
    11) echo "FAIL: uninitialized plan priority over rank check regressed (#191)" >&2; exit 1 ;;
    12) echo "FAIL: rank!=1 plan not rejected" >&2; exit 1 ;;
    13) echo "FAIL: wrong plan type not rejected (ACLFFT_INVALID_TYPE)" >&2; exit 1 ;;
    14) echo "FAIL: invalid direction not rejected (#134)" >&2; exit 1 ;;
    15) echo "FAIL: zero length not rejected" >&2; exit 1 ;;
    16) echo "FAIL: zero batch not rejected" >&2; exit 1 ;;
    17) echo "FAIL: zero stride not rejected" >&2; exit 1 ;;
    18) echo "FAIL: negative length not rejected (uint32 wraparound guard)" >&2; exit 1 ;;
    19) echo "FAIL: runtime device error not mapped to EXEC_FAILED (#97)" >&2; exit 1 ;;
    20) echo "FAIL: bad_alloc escaped the entry barrier (#664)" >&2; exit 1 ;;
    21) echo "FAIL: std::exception escaped the entry barrier (#664)" >&2; exit 1 ;;
    22) echo "FAIL: non-std exception escaped the entry barrier (#664)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc} (exception terminated the process?)" >&2; exit 1 ;;
esac
echo "test_fft1d_arch35_c2c_entry_guard: PASS"
