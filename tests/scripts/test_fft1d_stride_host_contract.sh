# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# fft1_d arch32 stride 路径宿主契约回归（ComputeS0 档位表 / InitFft1DStrideRadix 分解表 / BuildFft1DStrideSMatrix
# 独立 oracle / 校验链全分支 / tiling 快照含 #338 零尾 / 编排守卫；桩编译真实 TU，driver 同 TU 直调 static）。
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_fft1d_stride_host_contract: SKIP (g++/python3 not found)"; exit 0
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sandbox=$(mktemp -d); trap 'rm -rf -- "${sandbox}"' EXIT
mkdir -p "${sandbox}/stubs" "${sandbox}/stubs/tiling/platform" "${sandbox}/stubs/acl"
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h fft1_d_stride_kernel.h; do
    mkdir -p "${sandbox}/stubs/$(dirname "${h}")"; printf '#pragma once\n' > "${sandbox}/stubs/${h}"; done
cat > "${sandbox}/stubs/tiling/platform/platform_ascendc.h" <<'STUB_PLAT'
#pragma once
#include <cstdint>
inline bool g_null_platform = false;
inline uint32_t g_core_num = 2, g_sys_ws = 0;
namespace platform_ascendc {
enum class SocVersion { ASCEND910B = 0 };
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        if (g_null_platform) { return nullptr; } static PlatformAscendCManager i; return &i;
    }
    SocVersion GetSocVersion() { return SocVersion::ASCEND910B; }
    uint32_t GetCoreNumAic() { return g_core_num; } uint32_t GetLibApiWorkSpaceSize() { return g_sys_ws; }
};
}
STUB_PLAT
cat > "${sandbox}/stubs/acl/acl.h" <<'STUB_ACL'
#pragma once
#include <cstdint>
#include <cstdlib>
#include <vector>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000, ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline std::vector<size_t> g_allocs, g_d2h;
inline std::vector<std::vector<char>> g_h2d;
inline int g_launches = 0; inline uint32_t g_cores = 0;
inline aclError aclrtMalloc(void** p, size_t n, int) {
    g_allocs.push_back(n); *p = malloc(n ? n : 1); return *p ? 0 : 500000;
}
inline aclError aclrtFree(void* p) { free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { free(p); return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; } inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtGetHardwareSyncAddr(void** a) { *a = reinterpret_cast<void*>(0x1); return 0; }
inline void FftObserveLaunch(uint32_t cores) { ++g_launches; g_cores = cores; }
inline aclError aclrtMemcpy(void*, size_t c, const void* s, size_t, int k) {
    if (k == 0) { g_h2d.push_back(std::vector<char>((const char*)s, (const char*)s + c)); } else { g_d2h.push_back(c); }
    return 0;
}
STUB_ACL
python3 - "${repo_root}" "${sandbox}" <<'PY_PREP'
import pathlib, re, sys
root, sb = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
launch = re.compile(r"FFT1DStrideKernel::fft_stride\s*<<<.*?>>>\s*\([^;]*\)\s*;", re.DOTALL)
t = (root / "src/fft1_d/arch32/fft_stride/fft1_d_stride.cpp").read_text(encoding="utf-8")
t = t.replace('#include "../../fft1_d.h"', '#include "fft1_d.h"')
t, c = launch.subn("FftObserveLaunch(coreNum);", t, count=1)
assert c == 1, "launch pattern did not match"
(sb / "stride_tu.cpp").write_text("#define __gm__\n" + t, encoding="utf-8")
PY_PREP
cat > "${sandbox}/drv.cpp" <<'DRV'
#include "stride_tu.cpp"
#include <cstdio>
#include <cstring>
constexpr double kTwoPi = 2 * 3.14159265358979323846;
inline int g_fail = 0;
inline void Fail(int line, const char* what) { std::printf("FAIL[%d]: %s\n", line, what); g_fail = 1; }
inline bool Near(float a, float b) { return std::fabs(a - b) <= 1e-4f; }
inline void ResetRec() { g_allocs.clear(); g_h2d.clear(); g_d2h.clear(); g_launches = 0; g_cores = 0; }
uint32_t WantS0(uint32_t n, uint32_t st) {
    if (n == 32768 && st >= 4096) { return 256; }
    if (n == 16384 && st >= 8192) { return 512; }
    if (n >= 2048 && n <= 8192) { return st >= 512 ? 512 : (st >= 256 ? 256 : 128); }
    return st >= 1024 ? 1024 : (st >= 512 ? 512 : (st >= 256 ? 256 : 128));
}
void CheckS0() {
    for (uint32_t n : {256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u}) {
        for (uint32_t st : {8u, 64u, 256u, 512u, 1024u, 4096u, 8192u}) {
            if (uint64_t(n) * st > (1ULL << 30)) { continue; }
            if (ComputeS0(n, st) != WantS0(n, st)) { Fail(__LINE__, "s0"); return; }
        }
    }
}
void CheckRadix() {
    const uint32_t ns[11] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144};
    const std::vector<std::vector<uint32_t>> want = {{16, 16}, {16, 32}, {16, 64}, {32, 64}, {64, 64},
        {16, 16, 32}, {16, 32, 32}, {32, 32, 32}, {32, 32, 64}, {32, 64, 64}, {64, 64, 64}};
    for (uint32_t i = 0; i < 11; ++i) {
        std::vector<uint32_t> rv;
        if (!InitFft1DStrideRadix(ns[i], rv) || rv != want[i]) { Fail(__LINE__, "radix"); return; }
    }
    std::vector<uint32_t> rv;
    for (uint32_t badn : {128u, 3u, 8191u}) { if (InitFft1DStrideRadix(badn, rv)) { Fail(__LINE__, "radix-bad"); } }
}
void CheckSMatrix(const std::vector<uint32_t>& rv, int fwd) {
    std::vector<float> m = BuildFft1DStrideSMatrix(rv, fwd);
    uint32_t total = 0, pre = 1;
    for (auto r : rv) { total += pre * r * r * 4; pre *= r; }
    if (m.size() != total) { Fail(__LINE__, "sm-size"); return; }
    uint32_t offset = 0; pre = 1;
    float sgn = (fwd != 0) ? -1.0f : 1.0f;
    for (size_t it = 0; it < rv.size(); ++it) {
        uint32_t r = rv[it];
        for (uint32_t i = 0; i < pre; ++i) {
            for (uint32_t j = 0; j < r; ++j) {
                for (uint32_t k = 0; k < r; ++k) {
                    double angle = -kTwoPi * double(i + j * pre) * k / double(pre * r);
                    float c = float(std::cos(angle)), s = float(std::sin(angle));
                    size_t base = offset + size_t(i) * 4 * r * r;
                    size_t i1 = base + size_t(2 * j) * 2 * r + k, i2 = base + size_t(2 * j + 1) * 2 * r + k;
                    if (!Near(m[i1], c) || !Near(m[i1 + r], s * sgn) || !Near(m[i2], -s * sgn) ||
                        !Near(m[i2 + r], c)) { Fail(__LINE__, "sm-val"); return; }
                }
            }
        }
        offset += pre * r * r * 4; pre *= r;
    }
}
void CheckValidate() {
    float xb[8] = {0}, yb[8] = {0};
#define BAD(tag, ...) do { if (ValidateFft1DStrideParams(__VA_ARGS__) != ACL_ERROR_INVALID_PARAM) \
        { Fail(__LINE__, tag); } } while (0)
    BAD("nullx", nullptr, yb, 256, 0, 8, 1, 1); BAD("nully", xb, nullptr, 256, 0, 8, 1, 1);
    BAD("norm", xb, yb, 256, 1, 8, 1, 1); BAD("if2", xb, yb, 256, 0, 8, 1, 2);
    BAD("b0", xb, yb, 256, 0, 8, 0, 1); BAD("b2", xb, yb, 256, 0, 8, 2, 1);
    BAD("st0", xb, yb, 256, 0, 0, 1, 1); BAD("stmis", xb, yb, 256, 0, 4, 1, 1);
    BAD("prod", xb, yb, 262144, 0, 8192, 1, 1);
    if (ValidateFft1DStrideParams(xb, yb, 262144, 0, 4096, 1, 1) != ACL_SUCCESS) { Fail(__LINE__, "prod-ok"); }
    if (ValidateFft1DStrideParams(xb, yb, 256, 0, 8, 1, 0) != ACL_SUCCESS) { Fail(__LINE__, "val-ok"); }
}
struct StrideWant { std::vector<size_t> allocs, d2h; const std::vector<float>* mx; uint32_t iter, s0;
    const uint32_t* rv; };
void Happy(uint32_t n, uint32_t stride, int fwd, const StrideWant& w, int line) {
    ResetRec();
    static float xb[8192] = {0}, yb[8192] = {0};
    if (aclfftFft1DStride(xb, yb, n, 0, stride, 1, fwd, nullptr) != ACL_SUCCESS) { Fail(line, "o-rc"); return; }
    if (g_allocs != w.allocs || g_d2h != w.d2h || g_launches != 1 || g_cores != 2) { Fail(line, "o-rec"); }
    if (g_h2d.size() != 3) { Fail(line, "o-h2dCount"); return; }
    for (size_t i = 0; i < w.mx->size() * sizeof(float); ++i) {
        if (g_h2d[1][i] != reinterpret_cast<const char*>(w.mx->data())[i]) { Fail(line, "h2d-bytes"); return; }
    }
    Fft1DStrideTilingData t{};
    std::memcpy(&t, g_h2d[2].data(), sizeof(t));
    bool bad = (t.batchSize != 1 || t.fftN != n || t.fftStride != stride ||
                t.fftDirection != (fwd ? -1 : 1) || t.iterCount != w.iter || t.s0 != w.s0);
    for (uint32_t i = 0; i < 5 && !bad; ++i) { bad = (t.radixVec[i] != (i < w.iter ? w.rv[i] : 0u)); }
    if (bad) { Fail(line, "o-tile"); }
}
void Guards(int line) {
    static float xb[8192] = {0}, yb[8192] = {0};
    g_core_num = 0; ResetRec(); aclfftFft1DStride(xb, yb, 256, 0, 8, 1, 1, nullptr);
    if (g_cores != 1) { Fail(line, "o-core0"); }
    g_core_num = 2; ResetRec();
    aclError r1 = aclfftFft1DStride(xb, yb, 256, 0, 8, 2, 1, nullptr);
    if (r1 != ACL_ERROR_INVALID_PARAM || !g_allocs.empty()) { Fail(line, "o-rejb"); }
    ResetRec();
    aclError r2 = aclfftFft1DStride(xb, yb, 3, 0, 8, 1, 1, nullptr);
    if (r2 != ACL_ERROR_INVALID_PARAM || !g_allocs.empty()) { Fail(line, "o-rejn"); }
    g_null_platform = true; aclError rc = aclfftFft1DStride(xb, yb, 256, 0, 8, 1, 1, nullptr); g_null_platform = false;
    if (rc != ACL_ERROR_INTERNAL_ERROR || !g_allocs.empty()) { Fail(line, "o-nullplat"); }
}
int main() {
    CheckS0();
    CheckRadix();
    CheckValidate();
    CheckSMatrix({16, 16}, 1); CheckSMatrix({16, 16}, 0);
    CheckSMatrix({16, 32}, 1); CheckSMatrix({16, 32}, 0);
    CheckSMatrix({32, 64}, 1); CheckSMatrix({32, 64}, 0);
    CheckSMatrix({16, 16, 32}, 1); CheckSMatrix({16, 16, 32}, 0);
    std::vector<uint32_t> rv256 = {16, 16};
    auto m1 = BuildFft1DStrideSMatrix(rv256, 1), m0 = BuildFft1DStrideSMatrix(rv256, 0);
    Happy(256, 8, 1, {{16384, 69632, 16384, 524288, 44}, {16384}, &m1, 2, 128, rv256.data()}, __LINE__);
    Happy(256, 8, 0, {{16384, 69632, 16384, 524288, 44}, {16384}, &m0, 2, 128, rv256.data()}, __LINE__);
    g_sys_ws = 64;
    Happy(256, 8, 1, {{16384, 69632, 16384, 524352, 44}, {16384}, &m1, 2, 128, rv256.data()}, __LINE__);
    g_sys_ws = 0;
    Guards(__LINE__);
    if (g_fail) { std::printf("STRIDE HOST CONTRACT FAILED\n"); return 1; }
    std::printf("STRIDE HOST CONTRACT PASS\n"); return 0;
}
DRV
g++ -std=c++17 -O1 -I "${sandbox}/stubs" -I "${repo_root}/src/common/host" -I "${repo_root}/src/common/tiling" \
    -I "${repo_root}/src/fft1_d" -I "${repo_root}/src/fft1_d/arch32/fft_stride" \
    "${sandbox}/drv.cpp" -o "${sandbox}/drv"
"${sandbox}/drv" || { echo "test_fft1d_stride_host_contract: FAIL"; exit 1; }
echo "test_fft1d_stride_host_contract: PASS"
