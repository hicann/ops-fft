# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# R2C/C2R 宿主侧索引与 A/B 表生成契约回归（同一根因：宿主表生成只有返回码校验、零输出校验）。
# 实例：r2c_fft.cpp 的 GenInputIndex（尾区 (n-2)%4096）/GenOutputIndex（#344 尺寸）/GenABTable（/2 缩放）；
# irfft1_d_c2r_fft.cpp 的 GenInputIndexEven（(n+2)%4096、n==4096 变体）/GenInputIndexOdd/GenOutputIndex/
# GenABTable（Nyquist 端点、stride=T+1）。桩头宿主编译真实 TU（bad_alloc 测试同款配方、真实常量），直调断言。

if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_r2c_c2r_host_tables: SKIP (g++/python3 not found)"
    exit 0
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sandbox=$(mktemp -d)
trap 'rm -rf -- "${sandbox}"' EXIT
mkdir -p "${sandbox}/stubs"
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h rfft1_d_r2c_fft_kernel.h irfft1_d_c2r_fft_kernel.h; do
    mkdir -p "${sandbox}/stubs/$(dirname "${h}")"
    printf '#pragma once\n' > "${sandbox}/stubs/${h}"
done
mkdir -p "${sandbox}/stubs/tiling/platform" "${sandbox}/stubs/acl"
cat > "${sandbox}/stubs/tiling/platform/platform_ascendc.h" <<'STUB_PLAT'
#pragma once
#include <cstdint>
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() { static PlatformAscendCManager i; return &i; }
    uint32_t GetCoreNumAic() { return 2; }
};
}
STUB_PLAT
cat > "${sandbox}/stubs/acl/acl.h" <<'STUB_ACL'
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000, ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline aclError aclrtMalloc(void** p, size_t n, int) { *p = malloc(n ? n : 1); return *p ? 0 : 500000; }
inline aclError aclrtFree(void* p) { free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { free(p); return 0; }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) { return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtGetHardwareSyncAddr(void** a) { *a = reinterpret_cast<void*>(0x1); return 0; }
STUB_ACL
python3 - "${repo_root}" "${sandbox}" <<'PY_PREP'
import pathlib, re, sys
root, sb = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rep = ("static aclError %s(int64_t, std::vector<int64_t>&, int64_t, uint32_t, void*, "
       "const FftMixHostCommon::MixFftDevBuffers&) {\n    return ACL_SUCCESS;\n}\n")
def prep(src, dst, old, new, fname):
    t = (root / src).read_text(encoding="utf-8").replace(old, new)
    t, c = re.subn(r"static aclError " + fname + r"\(.*?\n\}\n", rep % fname, t, count=1, flags=re.DOTALL)
    assert c == 1, fname + " launch pattern did not match"
    (sb / dst).write_text(t, encoding="utf-8")
prep("src/rfft1_d/arch32/r2c_fft/rfft1_d_r2c_fft.cpp", "r2c_tu.cpp",
     '#include "../../rfft1_d.h"', "", "LaunchR2CFftKernel")
prep("src/irfft1_d/arch32/c2r_fft/irfft1_d_c2r_fft.cpp", "c2r_tu.cpp",
     '#include "../../irfft1_d.h"', '#include "irfft1_d.h"', "LaunchC2RFftKernel")
PY_PREP
cat > "${sandbox}/checks.h" <<'CHK'
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
constexpr double kPi = 3.14159265358979323846;
inline int g_fail = 0;
inline void Fail(int line, const char* what) { std::printf("FAIL[%d]: %s\n", line, what); g_fail = 1; }
inline void CheckHeadRem(const std::vector<uint32_t>& ix, int64_t n, int remOff)
{
    for (int i = 0; i < 2048; ++i)
        if (ix[i] != (uint32_t)((2047 - i) * 4)) { Fail(__LINE__, "head"); return; }
    uint32_t rem = (uint32_t)((n + remOff) % 4096);
    for (uint32_t i = 0; i < rem / 2; ++i)
        if (ix[2048 + i] != (uint32_t)((rem / 2 - 1 - i) * 4)) { Fail(__LINE__, "rem"); return; }
    for (uint32_t i = 2048 + rem / 2; i < 16384; ++i)
        if (ix[i] != 0) { Fail(__LINE__, "tail"); return; }
}
inline void CheckDesc(const std::vector<uint32_t>& ix, int64_t n, int64_t bound, int sub)
{
    for (int64_t i = 0; i < bound; ++i)
        if (ix[i] != (uint32_t)((n / 2 - sub - i) * 4)) { Fail(__LINE__, "desc"); return; }
    for (uint32_t i = (uint32_t)bound; i < 16384; ++i)
        if (ix[i] != 0) { Fail(__LINE__, "pad"); return; }
}
inline void CheckOut(const std::vector<uint32_t>& ox, int64_t n)
{
    int64_t isz = (n >= 4096) ? 2048 : ((n / 2 + 63) / 64) * 64;
    if (ox.size() != (size_t)(2 * isz)) { Fail(__LINE__, "out-size"); return; }
    for (int64_t i = 0; i < isz; ++i)
        if (ox[2 * i] != (uint32_t)(4 * i) || ox[2 * i + 1] != (uint32_t)((2048 + i) * 4)) {
            Fail(__LINE__, "out-pair"); return;
        }
}
inline void CheckAb(int64_t T, bool fwd, bool isC2r)
{
    std::vector<float> a, b;
    GenABTable(T, 0, fwd, a, b);
    int64_t st = isC2r ? T + 1 : T;
    if (a.size() != (size_t)(2 * st) || b.size() != (size_t)(2 * st)) { Fail(__LINE__, "ab-size"); return; }
    double f = isC2r ? (fwd ? -1.0 : 1.0) : (fwd ? 1.0 : -1.0);
    for (int64_t i = 0; i < T; ++i) {
        double s = std::sin(kPi * i / T), c = std::cos(kPi * i / T);
        double ea = isC2r ? (1.0 - f * s) : (1.0 - f * s) / 2.0;
        double eb = isC2r ? (1.0 + f * s) : (1.0 + f * s) / 2.0;
        if (std::fabs(a[i] - (float)ea) > 1e-6f || std::fabs(b[i] - (float)eb) > 1e-6f ||
            std::fabs(a[st + i] - (float)(isC2r ? c : c / -2.0)) > 1e-6f ||
            std::fabs(b[st + i] - (float)(isC2r ? -c : c / 2.0)) > 1e-6f) { Fail(__LINE__, "ab-val"); return; }
    }
    if (isC2r && (a[T] != 1.0f || b[T] != 1.0f || a[st + T] != -1.0f || b[st + T] != 1.0f)) Fail(__LINE__, "nyq");
    std::vector<float> ea, eb; GenABTable(T, 1, fwd, ea, eb);
    if (!ea.empty() || !eb.empty()) { Fail(__LINE__, "ab-odd"); }
}
CHK
cat > "${sandbox}/drv_r2c.cpp" <<'DRV_R2C'
#include "r2c_tu.cpp"
#include "checks.h"
namespace {
void CheckIn(int64_t fftN, int parity)
{
    std::vector<uint32_t> ix;
    GenInputIndex(fftN, parity, ix);
    if (ix.size() != 16384) { Fail(__LINE__, "in-size"); return; }
    int64_t n = fftN * 2;
    if (n > 4096) CheckHeadRem(ix, n, -2);
    else CheckDesc(ix, n, n / 2 - 1, 2);
}
}  // namespace
int main()
{
    for (int64_t f : {1, 4, 2000, 2048, 2049, 4099}) CheckIn(f, 0);
    for (int64_t f : {3, 4099}) CheckIn(f, 1);
    std::vector<uint32_t> ix;
    GenInputIndex(4099, 0, ix);
    if (ix[0] != 8188 || ix[2048] != 4 || ix[2049] != 0 || ix[2050] != 0) { Fail(__LINE__, "g-n8198"); }
    std::vector<uint32_t> ox;
    GenOutputIndex(4, 0, ox); CheckOut(ox, 8);
    GenOutputIndex(2048, 0, ox); CheckOut(ox, 4096);
    CheckAb(4, true, false);
    CheckAb(4, false, false);
    if (g_fail) { std::printf("R2C TABLE CONTRACT FAILED\n"); return 1; }
    std::printf("R2C TABLE CONTRACT PASS\n"); return 0;
}
DRV_R2C
cat > "${sandbox}/drv_c2r.cpp" <<'DRV_C2R'
#include "c2r_tu.cpp"
#include "checks.h"
namespace {
void CheckInEven(int64_t n)
{
    std::vector<uint32_t> ix;
    GenInputIndex(n / 2, 0, ix);
    if (ix.size() != 16384) { Fail(__LINE__, "in-size"); return; }
    if (n > 4096) CheckHeadRem(ix, n, 2);
    else if (n == 4096) CheckDesc(ix, n, n / 2, 1);
    else CheckDesc(ix, n, n / 2, 0);
}
}  // namespace
int main()
{
    for (int64_t n : {2, 8, 4096, 4098, 8194}) CheckInEven(n);
    std::vector<uint32_t> ix;
    GenInputIndex(3, 1, ix);
    if (ix[0] != 8 || ix[1] != 12 || ix[2] != 0) { Fail(__LINE__, "g-n3odd"); }
    GenInputIndex(4097, 1, ix);
    if (ix[0] != 16384 || ix[1] != 16388 || ix[4094] != 8 || ix[4095] != 12 || ix[4096] != 0) {
        Fail(__LINE__, "g-n4097odd");
    }
    GenInputIndex(4099, 1, ix);
    if (ix[0] != 16384 || ix[4096] != 16376 || ix[4097] != 16380 || ix[8192] != 0 || ix[8193] != 4 ||
        ix[8194] != 0) { Fail(__LINE__, "g-n4099odd"); }
    std::vector<uint32_t> ox;
    GenOutputIndex(4, 0, ox); CheckOut(ox, 8);
    GenOutputIndex(2048, 0, ox); CheckOut(ox, 4096);
    CheckAb(4, false, true);
    if (g_fail) { std::printf("C2R TABLE CONTRACT FAILED\n"); return 1; }
    std::printf("C2R TABLE CONTRACT PASS\n"); return 0;
}
DRV_C2R
cxxflags=(-std=c++17 -O1 -I "${sandbox}/stubs" -I "${repo_root}/src/irfft1_d"
          -I "${repo_root}/src/common/host" -I "${repo_root}/src/common/tiling")
g++ "${cxxflags[@]}" "${sandbox}/drv_r2c.cpp" -o "${sandbox}/drv_r2c"
g++ "${cxxflags[@]}" "${sandbox}/drv_c2r.cpp" -o "${sandbox}/drv_c2r"
"${sandbox}/drv_r2c"
"${sandbox}/drv_c2r"
echo "test_r2c_c2r_host_tables: PASS"
