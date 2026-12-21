# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住 fft1_d mix 入口编排契约：七支入参校验（#76/#224/#229/#164/#187/#188/#590）与 #113 拒绝零分配早退；
# 共享库消费一致性（dft/tw/radix、分支在分歧点 n=50000）；tiling 组装；inputSize；#235/#299；#496；D2H/sync。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sf="${repo_root}/src/fft1_d/arch32/fft_mix/fft1_d_mix.cpp"
grep -q 'aclfftFft1DMix' "$sf" && grep -q 'LAUNCH_MIX' "$sf" || { echo "FAIL: entry missing" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_fft1d_mix_entry_contract: SKIP (g++/python3 required)"; exit 0
fi
tmp_dir=$(mktemp -d); trap 'rm -rf -- "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/stubs/tiling/platform" "$tmp_dir/stubs/acl"
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h; do
    mkdir -p "$tmp_dir/stubs/$(dirname "$h")"; printf '#pragma once\n' > "$tmp_dir/stubs/$h"; done
cat > "$tmp_dir/stubs/tiling/platform/platform_ascendc.h" <<'EOF'
#pragma once
#include <cstdint>
namespace platform_ascendc {
inline bool g_platformNull = false;
inline uint32_t g_coreAic = 2;
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance()
    { if (g_platformNull) return nullptr; static PlatformAscendCManager inst; return &inst; }
    uint32_t GetCoreNumAic() { return g_coreAic; }
    uint32_t GetCoreNumAiv() { return 4; }
};
}
EOF
cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000, ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
namespace FftRec {
constexpr int kMax = 24, kSnap = 96;
inline int allocCount = 0, freeCount = 0, copyCount = 0, syncCount = 0, launchCount = 0, dupFree = 0;
inline size_t allocSize[kMax];
inline uintptr_t freePtr[kMax];
struct Copy { uintptr_t dst; size_t size; int kind; unsigned char snap[kSnap]; };
inline Copy copies[kMax];
inline int launchVariant[kMax];
inline uint32_t launchCores[kMax];
inline void Reset() { allocCount = freeCount = copyCount = syncCount = launchCount = dupFree = 0; }
}
inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }
inline aclError aclrtMalloc(void** p, size_t n, int)
{
    FftRec::allocSize[FftRec::allocCount] = n; *p = (void*)(uintptr_t)(0x10000 + FftRec::allocCount++ * 0x100);
    return ACL_SUCCESS;
}
inline aclError aclrtFree(void* p)
{
    uintptr_t v = (uintptr_t)p;
    for (int i = 0; i < FftRec::freeCount; ++i) if (FftRec::freePtr[i] == v) FftRec::dupFree = 1;
    FftRec::freePtr[FftRec::freeCount++] = v; return ACL_SUCCESS;
}
inline aclError aclrtFreeHost(void* p) { return aclrtFree(p); }
inline aclError aclrtMemcpy(void* dst, size_t sz, const void* src, size_t srcSz, int kind)
{
    FftRec::Copy& c = FftRec::copies[FftRec::copyCount++]; c.dst = (uintptr_t)dst; c.size = sz; c.kind = kind;
    if (kind == ACL_MEMCPY_HOST_TO_DEVICE) // 仅 H2D 快照（D2H src 为假指针不可解引用）
        for (int i = 0; i < FftRec::kSnap && i < (int)srcSz; ++i) c.snap[i] = ((const unsigned char*)src)[i];
    return ACL_SUCCESS;
}
inline aclError aclrtSynchronizeStream(void*) { ++FftRec::syncCount; return ACL_SUCCESS; }
inline aclError aclrtGetHardwareSyncAddr(void** a) { *a = (void*)(uintptr_t)0x55550000; return ACL_SUCCESS; }
EOF
cat > "$tmp_dir/stubs/fft1_d_mix_kernel.h" <<'EOF'
#pragma once
#include <cstdint>
#include "acl/acl.h"
inline void FftObserveMixLaunch(int variant, uint32_t cores)
{ auto& c = FftRec::launchCount; FftRec::launchVariant[c] = variant; FftRec::launchCores[c] = cores; ++c; }
EOF
python3 - "$sf" "$tmp_dir/fft1_d_mix_host.cpp" <<'PYEOF'
import re, sys
src = open(sys.argv[1], encoding="utf-8").read().replace('#include "../../fft1_d.h"', '#include "fft1_d.h"')
stub = ("#define LAUNCH_MIX(IDX) do { \\\n"
        "    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL); \\\n"
        "    FftObserveMixLaunch(IDX, needCoreNum); \\\n"
        "    CHECK_ACL(FftReadLaunchStatus()); \\\n"
        "} while (0)")
out, n = re.subn(r"#define LAUNCH_MIX\(IDX\).*?\} while \(0\)", lambda m: stub, src, count=1, flags=re.S)
assert n == 1, "LAUNCH_MIX pattern did not match"; open(sys.argv[2], "w", encoding="utf-8").write(out)
PYEOF
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "fft1_d.h"
#include "fft_common_core.h"
#include "fft_mix_host_common.h"
static int g_rc = 0;
#define CK(cond, code) \
    do { if (!(cond)) { std::printf("FAIL %d: " #cond "\n", __LINE__); g_rc = (code); return; } } while (0)
#define REJECT(call, code) do { \
    FftRec::Reset(); aclError rc__ = (call); \
    CK(rc__ == ACL_ERROR_INVALID_PARAM, code); \
    CK(FftRec::allocCount == 0 && FftRec::copyCount == 0 && FftRec::launchCount == 0, code); } while (0)
static float g_x[80] = {}; static float g_y[80] = {};
static void VerifyPipeline(int64_t n, uint32_t batches, int forward, int code)
{
    std::vector<int64_t> rv;
    if (n >= N_FFT_C2C_MAX) InitMixRadixLong(n, rv); else InitMixRadixShort(n, rv);
    CK(IsMixRadixValid(rv, n), code);
    int64_t dftLen = GetTwiddleMatrixLen(n, rv), twLen = GetTwMatrixLen(n, rv);
    int64_t wi = 0, wo = 0, wy = 0, wc = 0, wa = 0;
    InitMixRadixParam(0, n, (int64_t)batches, rv, wi, wo, wy, wc, wa);
    size_t inputSize = (size_t)n * batches * sizeof(float) * 2; const int twf = twLen > 0 ? 1 : 0, hc = 4 + twf;
    CK(FftRec::allocCount == hc + 2, code);
    CK(FftRec::allocSize[0] == inputSize && FftRec::allocSize[1] == inputSize, code);
    CK(FftRec::allocSize[2] == (size_t)dftLen * sizeof(float), code);
    int i = 3;
    if (twf) { CK(FftRec::allocSize[i] == (size_t)twLen * sizeof(float), code); ++i; }
    CK(FftRec::allocSize[i] == rv.size() * sizeof(int32_t), code); ++i;
    CK(FftRec::allocSize[i] == (size_t)(wi + wo + wy + wc + wa), code); ++i;
    CK(FftRec::allocSize[i] == (sizeof(OpsFft::FftAllMixTilingData) + 31) / 32 * 32, code); ++i;
    CK(FftRec::copies[0].kind == ACL_MEMCPY_HOST_TO_DEVICE && FftRec::copies[0].size == inputSize, code);
    CK(memcmp(FftRec::copies[0].snap, g_x, FftRec::kSnap) == 0 || inputSize < FftRec::kSnap, code);
    CK(FftRec::copies[1].size == (size_t)dftLen * sizeof(float), code);
    int c = 2;
    if (twf) { CK(FftRec::copies[c].size == (size_t)twLen * sizeof(float), code); ++c; }
    CK(FftRec::copies[c].size == rv.size() * sizeof(int32_t), code);
    std::vector<int32_t> radix32(rv.begin(), rv.end());
    CK(memcmp(FftRec::copies[c].snap, radix32.data(), radix32.size() * 4) == 0, code);
    ++c;
    OpsFft::FftAllMixTilingData til {};
    std::memcpy(&til, FftRec::copies[c].snap, sizeof(til));
    CK(til.batchSize == batches && til.fftN == n && til.radixListLen == (int32_t)rv.size(), code);
    CK(til.isInverse == (forward ? 0 : 1), code);
    CK(til.workspaceOffsets[0] == 0 && til.workspaceOffsets[1] == wi && til.workspaceOffsets[2] == wi + wo &&
           til.workspaceOffsets[3] == wi + wo + wy && til.workspaceOffsets[4] == wi + wo + wy + wc, code);
    CK(til.outer == 0 && til.scaleOut == 0 && til.transpose == 0, code); // #117 值初始化
    std::vector<int64_t> rv2 = rv; int32_t way = InitAiVSplitWay(n, rv2);
    way = (way >= 1 && way <= 3) ? way : 1; // #580 钳位
    CK(FftRec::launchCount == 1 && FftRec::launchVariant[0] == way, code);
    CK(FftRec::launchCores[0] == FftMixHostCommon::ResolveMixCoreNum(platform_ascendc::g_coreAic, batches), code);
    CK(FftRec::freeCount == FftRec::allocCount && !FftRec::dupFree && FftRec::syncCount == 1, code);
    CK(FftRec::copyCount == hc + 1 && FftRec::copies[hc].kind == ACL_MEMCPY_DEVICE_TO_HOST &&
           FftRec::copies[hc].size == inputSize && FftRec::copies[hc].dst == (uintptr_t)g_y, code);
}
static void RunAndCheck(int64_t n, uint32_t batches, int forward, int code)
{
    FftRec::Reset(); aclError rc = aclfftFft1DMix(g_x, g_y, (uint32_t)n, 0, batches, forward, nullptr);
    if (rc != ACL_SUCCESS) { std::printf("FAIL %d: entry rc=%d\n", __LINE__, rc); g_rc = code; return; }
    VerifyPipeline(n, batches, forward, code);
}
static void ChkRejects()
{
    REJECT(aclfftFft1DMix(nullptr, g_y, 12, 0, 1, 1, nullptr), 30);
    REJECT(aclfftFft1DMix(g_x, g_y, 12, 1, 1, 1, nullptr), 30);
    REJECT(aclfftFft1DMix(g_x, g_y, 12, 0, 1, 2, nullptr), 30);
    REJECT(aclfftFft1DMix(g_x, g_y, 0, 0, 1, 1, nullptr), 30);
    REJECT(aclfftFft1DMix(g_x, g_y, (1u << 27) + 1, 0, 1, 1, nullptr), 30);
    REJECT(aclfftFft1DMix(g_x, g_y, 12, 0, 0, 1, nullptr), 30);
    REJECT(aclfftFft1DMix(g_x, g_y, 12, 0, 0x80000000u, 1, nullptr), 30);
    REJECT(aclfftFft1DMix(g_x, g_y, 32771, 0, 1, 1, nullptr), 30);
}
static void ChkPlatform()
{
    FftRec::Reset(); platform_ascendc::g_platformNull = true;
    aclError rc = aclfftFft1DMix(g_x, g_y, 12, 0, 1, 1, nullptr);
    platform_ascendc::g_platformNull = false;
    CK(rc == ACL_ERROR_INTERNAL_ERROR && FftRec::allocCount == 0 && FftRec::launchCount == 0, 40);
}
int main()
{
    RunAndCheck(12, 1, 1, 20);
    if (g_rc == 0) RunAndCheck(50000, 2, 0, 21);
    if (g_rc == 0) ChkRejects();
    if (g_rc == 0) ChkPlatform();
    return g_rc;
}
EOF
g++ -std=c++17 -I"$tmp_dir/stubs" -I"$repo_root/src/fft1_d" -I"$repo_root/src/common/host" \
    -I"$repo_root/src/common/tiling" "$tmp_dir/fft1_d_mix_host.cpp" "$tmp_dir/driver.cpp" -o "$tmp_dir/mix_entry"
rc=0
"$tmp_dir/mix_entry" 2>/dev/null || rc=$?
case "$rc" in
    0) ;;
    20) echo "FAIL: mix entry pipeline regressed (n=12 b=1 fwd: sizes/tiling/launch/free)" >&2; exit 1 ;;
    21) echo "FAIL: mix entry regressed (n=50000 b=2 bwd: Long 分支/方向位/核数消费)" >&2; exit 1 ;;
    30) echo "FAIL: mix entry validation guard regressed (zero-alloc early exit; see driver line)" >&2; exit 1 ;;
    40) echo "FAIL: platform manager null guard regressed (#496)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac
echo "test_fft1d_mix_entry_contract: PASS"
