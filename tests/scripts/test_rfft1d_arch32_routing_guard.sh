# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住 aclfftExecR2C_1D（arch32，Ascend910B 主 R2C 通道）：文档公开的 910B R2C 选核表
# （≤128→Fft1、≤16384→Fft2、≤65536→Fft31、≤2^21→Fft32、≤2^25→Fft4、其余→Fft5）、输出
# 容量门禁 batch*(n+2)≤2^31（#218/#219）、n=1 回落 DFT（#216）、norm 拒绝/直传（#89/#224）、
# SoC 门与 #495 平台判空均无宿主断言（既有测试仅钉内核层 n 域与类型/步长次序）。
# 编译真实入口（桩掉 acl/平台/设备发射），设备桩计数+传参捕获断言路由与门禁不回退。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/rfft1_d/arch32/rfft1_d_exec_api.cpp"
grep -q 'static aclError DispatchPowerOfTwoR2C' "$source_file" || { echo "FAIL: pow2 dispatcher missing" >&2; exit 1; }
grep -q 'static aclError DispatchNonPowerOfTwoR2C' "$source_file" \
    || { echo "FAIL: non-pow2 dispatcher missing" >&2; exit 1; }
grep -q 'aclfftResult aclfftExecR2C_1D(aclfftHandle plan,' "$source_file" \
    || { echo "FAIL: entry signature changed" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1; then
    echo "test_rfft1d_arch32_routing_guard: SKIP (g++ required)"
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
inline int g_soc_index = 1; /* 1=ASCEND910B（缺省路径），2=ASCEND950（门拒绝路径） */
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        if (g_force_null_instance) return nullptr;
        static PlatformAscendCManager inst;
        return &inst;
    }
    SocVersion GetSocVersion() {
        return g_soc_index == 2 ? SocVersion::ASCEND950 : SocVersion::ASCEND910B;
    }
};
}
EOF
cat > "$tmp_dir/device_stub.cpp" <<'EOF'
#include <cstdint>
#include "acl/acl.h"
int g_stubErr = 0;
int g_fft1 = 0, g_fft2 = 0, g_fft31 = 0, g_fft32 = 0, g_fft4 = 0, g_fft5 = 0;
int g_dft = 0, g_r2cfft = 0;
uint32_t g_size = 0, g_batch = 0;
int32_t g_norm = -9;
int g_fwd = -9;
void* g_stream = nullptr;
#define R2C_POW_STUB(NAME, CNT) \
    extern "C" aclError NAME(float*, float*, uint32_t n, uint32_t batch, int isForward, void* stream) { \
        ++CNT; g_size = n; g_batch = batch; g_fwd = isForward; g_stream = stream; return g_stubErr; }
#define R2C_NORM_STUB(NAME, CNT) \
    extern "C" aclError NAME(float*, float*, uint32_t n, int32_t norm, uint32_t batch, int isForward, \
                             void* stream) { \
        ++CNT; g_size = n; g_norm = norm; g_batch = batch; g_fwd = isForward; g_stream = stream; \
        return g_stubErr; }
R2C_POW_STUB(aclfftRfft1DR2CFft1, g_fft1)
R2C_POW_STUB(aclfftRfft1DR2CFft2, g_fft2)
R2C_POW_STUB(aclfftRfft1DR2CFft31, g_fft31)
R2C_POW_STUB(aclfftRfft1DR2CFft32, g_fft32)
R2C_POW_STUB(aclfftRfft1DR2CFft4, g_fft4)
R2C_POW_STUB(aclfftRfft1DR2CFft5, g_fft5)
R2C_NORM_STUB(aclfftRfft1DDft, g_dft)
R2C_NORM_STUB(aclfftRfft1DR2CFft, g_r2cfft)
EOF
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include "cann_ops_fft.h"
#include "fft_handle_impl.h"
#include "tiling/platform/platform_ascendc.h"
extern int g_stubErr;
extern int g_fft1, g_fft2, g_fft31, g_fft32, g_fft4, g_fft5, g_dft, g_r2cfft;
extern uint32_t g_size, g_batch;
extern int32_t g_norm;
extern int g_fwd;
extern void* g_stream;
extern "C" aclfftResult aclfftExecR2C_1D(aclfftHandle plan, aclfftReal* idata, aclfftComplex* odata);
#define CHK(cond, code) do { if (!(cond)) { return code; } } while (0)
static void ResetStubs()
{
    g_stubErr = 0; g_fft1 = 0; g_fft2 = 0; g_fft31 = 0; g_fft32 = 0; g_fft4 = 0; g_fft5 = 0;
    g_dft = 0; g_r2cfft = 0; g_size = 0; g_batch = 0; g_norm = -9; g_fwd = -9; g_stream = nullptr;
    platform_ascendc::g_force_null_instance = 0; platform_ascendc::g_soc_index = 1;
}
static aclfftHandle_t MakePlan(int32_t n, int32_t batch, int32_t norm)
{
    aclfftHandle_t plan;
    plan.is_initialized = true; plan.rank = 1; plan.lengths[0] = n; plan.batch = batch;
    plan.stride[0] = 1; plan.type = ACLFFT_R2C; plan.normMode = norm;
    plan.stream = reinterpret_cast<aclrtStream>(0x5eed);
    return plan;
}
int main()
{
    aclfftReal idata[8] = {};
    aclfftComplex odata[8] = {};
    const aclrtStream kSentinel = reinterpret_cast<aclrtStream>(0x5eed);
    int* const counters[6] = {&g_fft1, &g_fft2, &g_fft31, &g_fft32, &g_fft4, &g_fft5};
    static const struct { int32_t n; int which; } kRoutes[] = {
        {64, 0}, {128, 0}, {256, 1}, {16384, 1}, {32768, 2}, {65536, 2},
        {131072, 3}, {2097152, 3}, {4194304, 4}, {33554432, 4}, {67108864, 5}};
    for (int i = 0; i < 11; ++i) {
        ResetStubs();
        aclfftHandle_t p = MakePlan(kRoutes[i].n, 8, 0);
        if (aclfftExecR2C_1D(&p, idata, odata) != ACLFFT_SUCCESS
            || *counters[kRoutes[i].which] != 1 || g_dft != 0 || g_r2cfft != 0) {
            return 100 + i;
        }
        if (i == 0 && !(g_size == 64 && g_batch == 8 && g_fwd == 1 && g_stream == kSentinel)) {
            return 100;
        }
    }
    ResetStubs();
    aclfftHandle_t p = MakePlan(1, 8, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_SUCCESS && g_dft == 1 && g_size == 1, 1);
    ResetStubs();
    p = MakePlan(7, 8, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_SUCCESS && g_dft == 1 && g_size == 7, 2);
    ResetStubs();
    p = MakePlan(1536, 8, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_SUCCESS && g_r2cfft == 1 && g_size == 1536, 3);
    ResetStubs();
    p = MakePlan(1061, 8, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_NOT_IMPLEMENTED && g_dft == 0 && g_r2cfft == 0, 4);
    ResetStubs();
    p = MakePlan(32768, 65536, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_NOT_IMPLEMENTED && g_fft31 == 0, 5);
    ResetStubs();
    p = MakePlan(32768, 65532, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_SUCCESS && g_fft31 == 1, 6);
    ResetStubs();
    p = MakePlan(64, 8, 2);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_NOT_IMPLEMENTED && g_fft1 == 0, 7);
    ResetStubs();
    p = MakePlan(7, 8, 2);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_SUCCESS && g_dft == 1 && g_norm == 2, 8);
    ResetStubs();
    p = MakePlan(1536, 8, 2);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_SUCCESS && g_r2cfft == 1 && g_norm == 2, 9);
    ResetStubs();
    platform_ascendc::g_soc_index = 2;
    p = MakePlan(64, 8, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_EXEC_FAILED && g_fft1 == 0, 10);
    ResetStubs();
    platform_ascendc::g_force_null_instance = 1;
    p = MakePlan(64, 8, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_INTERNAL_ERROR, 11);
    ResetStubs();
    g_stubErr = 500000;
    p = MakePlan(64, 8, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_EXEC_FAILED, 12);
    ResetStubs();
    p = MakePlan(4, 400000000, 0);
    CHK(aclfftExecR2C_1D(&p, idata, odata) == ACLFFT_NOT_IMPLEMENTED && g_fft1 == 0, 13);
    return 0;
}
EOF
g++ -std=c++17 -I"$tmp_dir/stubs" -I"$repo_root/include" -I"$repo_root/lib" \
    -I"$repo_root/src/common/host" -I"$repo_root/src/rfft1_d" \
    "$source_file" "$tmp_dir/device_stub.cpp" "$tmp_dir/driver.cpp" -o "$tmp_dir/entry_guard"
rc=0
"$tmp_dir/entry_guard" 2>/dev/null || rc=$?
case "$rc" in
    0) ;;
    10[0-9]|110) echo "FAIL: power-of-2 routing table regressed at row ${rc}" >&2; exit 1 ;;
    1) echo "FAIL: n=1 DFT fallback (#216) regressed" >&2; exit 1 ;;
    2) echo "FAIL: non-power-of-two n<=1024 DFT routing regressed" >&2; exit 1 ;;
    3) echo "FAIL: mix-radix n>1024 R2C FFT routing regressed" >&2; exit 1 ;;
    4) echo "FAIL: unsupported factors NOT_IMPLEMENTED translation (#97) regressed" >&2; exit 1 ;;
    5) echo "FAIL: batch*(n+2) output-offset gate (#218/#219) regressed" >&2; exit 1 ;;
    6) echo "FAIL: gate below-limit boundary wrongly rejected (strict > regressed)" >&2; exit 1 ;;
    7) echo "FAIL: norm!=0 rejection on power-of-two path regressed" >&2; exit 1 ;;
    8) echo "FAIL: norm dropped before DFT kernel (#224 passthrough regressed)" >&2; exit 1 ;;
    9) echo "FAIL: norm dropped before mix kernel (#224 passthrough regressed)" >&2; exit 1 ;;
    10) echo "FAIL: non-Ascend910B SoC not rejected (EXEC_FAILED) regressed" >&2; exit 1 ;;
    11) echo "FAIL: null platform manager not handled (#495)" >&2; exit 1 ;;
    12) echo "FAIL: runtime device error not mapped to EXEC_FAILED (#97)" >&2; exit 1 ;;
    13) echo "FAIL: gate coefficient (n+2) weakened (#218/#219)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc} (exception terminated the process?)" >&2; exit 1 ;;
esac
echo "test_rfft1d_arch32_routing_guard: PASS"
