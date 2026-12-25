# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# arch32 DFT 三路宿主契约回归（fft1_d/irfft1_d/rfft1_d 的 DFT 宿主段：矩阵生成独立 oracle 全量核对、校验链
# 全分支、tiling 快照经发射观测、编排守卫 coreNum0/判空/零分配拒绝；桩编译真实 TU，三 TU 同一 driver）。
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_arch32_dft_host_contract: SKIP (g++/python3 not found)"; exit 0
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sandbox=$(mktemp -d); trap 'rm -rf -- "${sandbox}"' EXIT
mkdir -p "${sandbox}/stubs" "${sandbox}/stubs/tiling/platform" "${sandbox}/stubs/acl"
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h fft1_d_dft_kernel.h irfft1_d_dft_kernel.h rfft1_d_dft_kernel.h; do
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
        if (g_null_platform) { return nullptr; }
        static PlatformAscendCManager i; return &i;
    }
    SocVersion GetSocVersion() { return SocVersion::ASCEND910B; }
    uint32_t GetCoreNumAic() { return g_core_num; }
    uint32_t GetLibApiWorkSpaceSize() { return g_sys_ws; }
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
inline int g_launches = 0; inline uint32_t g_cores = 0; inline std::vector<char> g_tileBytes;
inline aclError aclrtMalloc(void** p, size_t n, int) {
    g_allocs.push_back(n); *p = malloc(n ? n : 1); return *p ? 0 : 500000;
}
inline aclError aclrtFree(void* p) { free(p); return 0; } inline aclError aclrtFreeHost(void* p) { free(p); return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; } inline aclError aclrtGetLastError(int) { return 0; }
inline void FftObserveLaunch(uint32_t cores) { ++g_launches; g_cores = cores; }
inline void FftObserveTiling(const void* p, size_t n) { g_tileBytes.assign((const char*)p, (const char*)p + n); }
inline aclError aclrtMemcpy(void*, size_t c, const void* s, size_t, int k) {
    if (k == 0) { g_h2d.push_back(std::vector<char>((const char*)s, (const char*)s + c)); } else { g_d2h.push_back(c); }
    return 0;
}
STUB_ACL
python3 - "${repo_root}" "${sandbox}" <<'PY_PREP'
import pathlib, re, sys
root, sb = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
launch = re.compile(r"(?:Irfft1DDftKernel::dft_c2r|Rfft1DDftKernel::dft_r2c|\bdft)"
                    r"\s*<<<.*?>>>\s*\([^;]*\)\s*;", re.DOTALL)
for src, name, op in [
    ("src/fft1_d/arch32/dft/fft1_d_dft.cpp", "fft1d", "fft1_d"),
    ("src/irfft1_d/arch32/dft/irfft1_d_dft.cpp", "irfft", "irfft1_d"),
    ("src/rfft1_d/arch32/dft/rfft1_d_dft.cpp", "rfft", "rfft1_d")]:
    pre = "../../" if op == "fft1_d" else "../"
    t = (root / src).read_text(encoding="utf-8").replace(f'#include "{pre}{op}.h"', f'#include "{op}.h"')
    u = name.upper(); t = t.replace("MUL_DIV_TWO", u+"_M").replace("CUBE_DATA_COUNT_PER_LOOP_SMALL", u+"_C")
    t, c = launch.subn("FftObserveLaunch(coreNum); FftObserveTiling(&tilingData, sizeof(tilingData));", t, count=1)
    assert c == 1, name + " launch pattern did not match"
    (sb / f"{name}_tu.cpp").write_text("#define __gm__\n" + t, encoding="utf-8")
PY_PREP
cat > "${sandbox}/drv.cpp" <<'DRV'
#include "fft1d_tu.cpp"
#include "irfft_tu.cpp"
#include "rfft_tu.cpp"
#include <cstdio>
#include <cstring>
constexpr double kTwoPi = 2 * 3.14159265358979323846;
inline int g_fail = 0;
inline void Fail(int line, const char* what) { std::printf("FAIL[%d]: %s\n", line, what); g_fail = 1; }
inline bool Near(float a, float b) { return std::fabs(a - b) <= 1e-4f; }
inline void ResetRec() { g_allocs.clear(); g_h2d.clear(); g_d2h.clear(); g_launches = 0; g_cores = 0;
    g_tileBytes.clear(); }
struct RecWant { std::vector<size_t> allocs, d2h; size_t h2dCount; const std::vector<float>& mx; const int* tile; };
template <typename V>
void CheckValCommon(V v, int ifOK) {
    float xb[8] = {0}, yb[8] = {0};
#define BAD(tag, ...) do { if (v(__VA_ARGS__) != ACL_ERROR_INVALID_PARAM) { Fail(__LINE__, tag); } } while (0)
    BAD("nullx", nullptr, yb, 4, 0, 1, ifOK); BAD("nully", xb, nullptr, 4, 0, 1, ifOK);
    BAD("norm", xb, yb, 4, 1, 1, ifOK); BAD("n0", xb, yb, 0, 0, 1, ifOK);
    BAD("nbig", xb, yb, 1025, 0, 1, ifOK); BAD("b0", xb, yb, 4, 0, 0, ifOK);
    BAD("bbig", xb, yb, 4, 0, 2147483648u, ifOK);
}
template <typename E>
void OrchHappy(E entry, uint32_t n, uint32_t batches, int fwd, const RecWant& w, int line) {
    ResetRec();
    static float xb[8192] = {0}, yb[8192] = {0};
    if (entry(xb, yb, n, 0, batches, fwd, nullptr) != ACL_SUCCESS) { Fail(line, "o-rc"); return; }
    if (g_allocs != w.allocs || g_d2h != w.d2h || g_launches != 1 || g_cores != 2) { Fail(line, "o-rec"); }
    if (g_h2d.size() != w.h2dCount) { Fail(line, "o-h2dCount"); return; }
    if (g_h2d[1].size() != w.mx.size() * sizeof(float)) { Fail(line, "h2d-bytes"); return; }
    for (size_t i = 0; i < w.mx.size() * sizeof(float); ++i) {
        if (g_h2d[1][i] != reinterpret_cast<const char*>(w.mx.data())[i]) { Fail(line, "h2d-bytes"); return; }
    }
    int got[9]; if (g_tileBytes.size() < sizeof(got)) { Fail(line, "o-tile"); return; }
    std::memcpy(got, g_tileBytes.data(), sizeof(got));
    for (int i = 0; i < 9; ++i) { if (got[i] != w.tile[i]) { Fail(line, "o-tile"); return; } }
}
template <typename E>
void OrchGuards(E entry, uint32_t n, uint32_t batches, int fwd, int line) {
    static float xb[8192] = {0}, yb[8192] = {0};
    g_core_num = 0; ResetRec(); entry(xb, yb, n, 0, batches, fwd, nullptr);
    if (g_cores != 1) { Fail(line, "o-core0"); }
    g_core_num = 2; ResetRec();
    if (entry(xb, yb, n, 0, 0, fwd, nullptr) != ACL_ERROR_INVALID_PARAM || !g_allocs.empty()) { Fail(line, "o-rej"); }
    g_null_platform = true; aclError rc = entry(xb, yb, n, 0, batches, fwd, nullptr); g_null_platform = false;
    if (rc != ACL_ERROR_INTERNAL_ERROR || !g_allocs.empty()) { Fail(line, "o-nullplat"); }
}
void CheckRot(uint32_t n) {
    std::vector<float> m = BuildRotationMatrix(n);
    int64_t s = 2ll * n;
    if ((int64_t)m.size() != s * s) { Fail(__LINE__, "rot-size"); return; }
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        for (int64_t j = 0; j < (int64_t)n; ++j) {
            double th = kTwoPi * double((i * j) % n) / n;
            float c = float(std::cos(th)), sn = float(std::sin(th));
            bool bad = !Near(m[(2 * i) * s + 2 * j], c) || !Near(m[(2 * i) * s + 2 * j + 1], -sn) ||
                !Near(m[(2 * i + 1) * s + 2 * j], sn) || !Near(m[(2 * i + 1) * s + 2 * j + 1], c);
            if (bad) { Fail(__LINE__, "rot-val"); return; }
        }
    }
}
void CheckC2R(int64_t n, bool fwd) {
    std::vector<float> m = GenerateDftMatrixC2R(n, fwd);
    int64_t hf = n / 2;
    if ((int64_t)m.size() != 2 * (hf + 1) * n) { Fail(__LINE__, "c2r-size"); return; }
    for (int64_t r = 0; r <= hf; ++r) {
        for (int64_t j = 0; j < n; ++j) {
            double th = kTwoPi * double((r * j) % n) / n;
            int both = (r > 0 && n - r > hf) ? 2 : 1;
            float c = float(std::cos(th)) * both, sn = float(std::sin(th)) * both * (fwd ? 1.0f : -1.0f);
            if (!Near(m[2 * r * n + j], c) || !Near(m[(2 * r + 1) * n + j], sn)) { Fail(__LINE__, "c2r-val"); return; }
        }
    }
}
void CheckR2C(int64_t n) {
    std::vector<float> m = GenerateDftMatrixR2C(n);
    int64_t cols = (n / 2 + 1) * 2;
    if ((int64_t)m.size() != n * cols) { Fail(__LINE__, "r2c-size"); return; }
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= n / 2; ++j) {
            double th = kTwoPi * double((i * j) % n) / n;
            if (!Near(m[i * cols + 2 * j], float(std::cos(th))) ||
                !Near(m[i * cols + 2 * j + 1], -float(std::sin(th)))) { Fail(__LINE__, "r2c-val"); return; }
        }
    }
}
int main() {
    for (uint32_t n : {1u, 2u, 3u, 5u, 8u, 16u}) { CheckRot(n); }
    for (int64_t n : {1, 2, 3, 5, 8, 16}) { CheckC2R(n, false); }
    CheckC2R(4, true);
    for (int64_t n : {1, 2, 3, 5, 8, 16}) { CheckR2C(n); }
    if (!GenerateDftMatrixC2R(0, false).empty() || !GenerateDftMatrixR2C(0).empty()) { Fail(__LINE__, "gen-n0"); }
    float xb[8] = {0}, yb[8] = {0};
    CheckValCommon(ValidateFft1DDftParams, 1); CheckValCommon(ValidateIrfft1DDftParams, 0);
    CheckValCommon(ValidateRfft1DDftParams, 1);
#define BADF(v, f, tag) if (v(xb, yb, 4, 0, 1, f) != ACL_ERROR_INVALID_PARAM) { Fail(__LINE__, tag); }
    BADF(ValidateFft1DDftParams, 2, "f-if2"); BADF(ValidateIrfft1DDftParams, 1, "i-if1");
    BADF(ValidateIrfft1DDftParams, 2, "i-if2"); BADF(ValidateRfft1DDftParams, 0, "r-if0");
    BADF(ValidateRfft1DDftParams, 2, "r-if2");
#define OKV(v, f) if (v(xb, yb, 1024, 0, 1, f) != ACL_SUCCESS) { Fail(__LINE__, "val-ok"); }
    OKV(ValidateFft1DDftParams, 0); OKV(ValidateIrfft1DDftParams, 0); OKV(ValidateRfft1DDftParams, 1);
    const int t1[9] = {1, 2, 16, 16, 0, 0, 128, 128, 128}, t1i[9] = {1, 2, 16, 16, 0, 1, 128, 128, 128};
    OrchHappy(aclfftFft1DDft, 8, 2, 1, RecWant{{128, 1024, 128, 32}, {128}, 2, BuildRotationMatrix(8), t1}, __LINE__);
    OrchHappy(aclfftFft1DDft, 8, 2, 0, RecWant{{128, 1024, 128, 32}, {128}, 2, BuildRotationMatrix(8), t1i}, __LINE__);
    OrchGuards(aclfftFft1DDft, 8, 2, 1, __LINE__);
    const int t2[9] = {1, 3, 8, 10, 0, 0, 128, 128, 128};
    OrchHappy(aclfftIrfft1DDft, 8, 3, 0, RecWant{{120, 320, 96, 32, 36}, {96}, 3,
        GenerateDftMatrixC2R(8, false), t2}, __LINE__);
    OrchGuards(aclfftIrfft1DDft, 8, 3, 0, __LINE__);
    const int t3[9] = {1, 3, 10, 8, 0, 0, 128, 128, 128};
    OrchHappy(aclfftRfft1DDft, 8, 3, 1, RecWant{{96, 320, 120, 32, 36}, {120}, 3,
        GenerateDftMatrixR2C(8), t3}, __LINE__);
    OrchGuards(aclfftRfft1DDft, 8, 3, 1, __LINE__);
    if (g_fail) { std::printf("ARCH32 DFT CONTRACT FAILED\n"); return 1; }
    std::printf("ARCH32 DFT CONTRACT PASS\n"); return 0;
}
DRV
g++ -std=c++17 -O1 -I "${sandbox}/stubs" -I "${repo_root}/src/common/host" -I "${repo_root}/src/common/tiling" \
    -I "${repo_root}/src/fft1_d" -I "${repo_root}/src/fft1_d/arch32/dft" -I "${repo_root}/src/irfft1_d" \
    -I "${repo_root}/src/irfft1_d/arch32/dft" -I "${repo_root}/src/rfft1_d" -I "${repo_root}/src/rfft1_d/arch32/dft" \
    "${sandbox}/drv.cpp" -o "${sandbox}/drv"
"${sandbox}/drv" || { echo "test_arch32_dft_host_contract: FAIL"; exit 1; }
echo "test_arch32_dft_host_contract: PASS"
