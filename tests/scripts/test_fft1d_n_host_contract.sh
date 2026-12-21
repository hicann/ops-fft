# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# fft1_d arch32 fft_n 路径宿主契约回归（InitRadix 13 档分解表字面量 / InitTilingArgs 全分支 / ComputeRepeatBatchSize
# 独立 oracle / BuildFft1DNHostTables 组成与 InitIndexTable 独立公式 / 校验链 / #513 跨度守卫 / tiling 快照 / 编排守卫）。
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_fft1d_n_host_contract: SKIP (g++/python3 not found)"; exit 0
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sandbox=$(mktemp -d); trap 'rm -rf -- "${sandbox}"' EXIT
mkdir -p "${sandbox}/stubs" "${sandbox}/stubs/tiling/platform" "${sandbox}/stubs/acl"
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h fft1_d_n_kernel.h; do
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
launch = re.compile(r"FFT1DNKernel::fft_n\s*<<<.*?>>>\s*\([^;]*\)\s*;", re.DOTALL)
t = (root / "src/fft1_d/arch32/fft_n/fft1_d_n.cpp").read_text(encoding="utf-8")
t = t.replace('#include "../../fft1_d.h"', '#include "fft1_d.h"')
t, c = launch.subn("FftObserveLaunch(coreNum);", t, count=1)
assert c == 1, "launch pattern did not match"
(sb / "n_tu.cpp").write_text("#define __gm__\n" + t, encoding="utf-8")
PY_PREP
cat > "${sandbox}/drv.cpp" <<'DRV'
#include "n_tu.cpp"
#include <cstdio>
#include <cstring>
inline int g_fail = 0;
inline void Fail(int line, const char* what) { std::printf("FAIL[%d]: %s\n", line, what); g_fail = 1; }
inline void ResetRec() { g_allocs.clear(); g_h2d.clear(); g_d2h.clear(); g_launches = 0; g_cores = 0; }
static float g_xb[1100000] = {0}, g_yb[1100000] = {0};
std::vector<int32_t> WantIndex(const std::vector<uint32_t>& rv) {
    int64_t tN = 1;
    for (size_t i = 0; i + 2 < rv.size(); ++i) { tN *= rv[i]; }
    if (rv.size() <= 2) { tN = rv[0]; }
    int64_t tM = 2 * int64_t(rv.back()), n0 = (tM < 128) ? 256 : 128;
    if (tN > n0) { tN = n0; }
    int64_t tn = (tM / 2) * tN;
    std::vector<int32_t> ix(tn);
    for (int64_t i = 0; i < tn / 2; ++i) { ix[2 * i] = int32_t(i * 4); ix[2 * i + 1] = int32_t((i + tn / 2) * 4); }
    return ix;
}
void CheckRadix() {
    const uint32_t ns[13] = {32768, 65536, 131072, 262144, 524288, 1048576, 2097152,
                             4194304, 8388608, 16777216, 33554432, 67108864, 134217728};
    const std::vector<std::vector<uint32_t>> want = {
        {32, 16, 64}, {32, 32, 64}, {64, 32, 64}, {64, 64, 64}, {2, 64, 64, 64},
        {32, 16, 32, 64}, {16, 32, 64, 64}, {16, 64, 64, 64}, {64, 32, 64, 64}, {64, 64, 64, 64},
        {32, 32, 8, 64, 64}, {64, 32, 16, 32, 64}, {64, 64, 16, 32, 64}};
    for (uint32_t i = 0; i < 13; ++i) {
        std::vector<uint32_t> rv;
        InitRadix(ns[i], rv);
        if (rv != want[i]) { Fail(__LINE__, "radix"); return; }
    }
}
void CheckTilingArgs() {
    struct AC { uint32_t n, it; std::vector<uint32_t> aic, aiv, ltc, stn; };
    const AC cs[] = {
        {32768, 3, {1, 1, 0}, {1, 0, 1}, {1, 1, 1, 1, 1}, {4, 6, 6, 4, 4}},
        {262144, 3, {1, 1, 0}, {1, 0, 1}, {1, 1, 1, 1, 1}, {4, 4, 4, 4, 4}},
        {524288, 4, {0, 1, 1, 0}, {1, 1, 0, 1}, {1, 1, 1, 1, 1}, {2, 2, 2, 2, 2}},
        {16777216, 4, {1, 0, 1, 0}, {0, 1, 0, 1}, {1, 1, 1, 1, 1}, {4, 4, 4, 4, 4}},
        {33554432, 5, {1, 0, 0, 1, 0}, {0, 0, 1, 0, 1}, {0, 1, 1, 1, 1}, {4, 4, 4, 4, 4}},
        {134217728, 5, {1, 0, 0, 1, 0}, {0, 0, 1, 0, 1}, {1, 1, 1, 1, 1}, {4, 4, 4, 4, 4}}};
    for (const auto& c : cs) {
        std::vector<uint32_t> aic, aiv, ltc, stn;
        InitTilingArgs(c.n, c.it, aic, aiv, ltc, stn);
        if (aic != c.aic || aiv != c.aiv || ltc != c.ltc || stn != c.stn) { Fail(__LINE__, "targs"); return; }
    }
}
void CheckRepeat() {
    struct RC { uint32_t n, b; int32_t want; };
    const RC cs[] = {{32768, 1, 160}, {1048576, 3, 5}, {2097152, 1, 2}, {8388608, 7, 7}, {134217728, 255, 255}};
    for (const auto& c : cs) {
        int32_t got = 0; ComputeRepeatBatchSize(c.n, c.b, got);
        if (got != c.want) { Fail(__LINE__, "repeat"); return; }
    }
}
void CheckTables() {
    std::vector<float> w, tf;
    std::vector<int32_t> ix;
    BuildFft1DNHostTables(32768, 1, {32, 16, 64}, w, tf, ix);
    if (w.size() != 21504 || tf.size() != 67584 || ix != WantIndex({32, 16, 64})) { Fail(__LINE__, "tables1"); }
    w.clear(); tf.clear(); ix.clear();
    BuildFft1DNHostTables(524288, 0, {2, 64, 64, 64}, w, tf, ix);
    if (w.size() != 49168 || tf.size() != 1581056 || ix != WantIndex({2, 64, 64, 64})) { Fail(__LINE__, "tables2"); }
}
void CheckValidate() {
    float xb[8] = {0}, yb[8] = {0};
#define BAD(tag, ...) do { if (ValidateFft1DNParams(__VA_ARGS__) != ACL_ERROR_INVALID_PARAM) \
        { Fail(__LINE__, tag); } } while (0)
    BAD("nullx", nullptr, yb, 32768, 0, 1, 1); BAD("nully", xb, nullptr, 32768, 0, 1, 1);
    BAD("norm", xb, yb, 32768, 1, 1, 1); BAD("if2", xb, yb, 32768, 0, 1, 2);
    BAD("n0", xb, yb, 0, 0, 1, 1); BAD("npow", xb, yb, 3, 0, 1, 1);
    BAD("npow2", xb, yb, 32769, 0, 1, 1); BAD("nmin", xb, yb, 16384, 0, 1, 1);
    BAD("nmax", xb, yb, 268435456, 0, 1, 1); BAD("b0", xb, yb, 32768, 0, 0, 1);
    BAD("bbig", xb, yb, 32768, 0, 2147483648u, 1);
    if (ValidateFft1DNParams(xb, yb, 32768, 0, 1, 0) != ACL_SUCCESS) { Fail(__LINE__, "val-ok"); }
}
struct NWant { std::vector<size_t> allocs, d2h; const std::vector<int32_t>* ix; const uint32_t* tile; };
void Happy(uint32_t n, uint32_t batch, int fwd, const NWant& w, int line) {
    ResetRec();
    if (aclfftFft1DN(g_xb, g_yb, n, 0, batch, fwd, nullptr) != ACL_SUCCESS) { Fail(line, "o-rc"); return; }
    if (g_allocs != w.allocs || g_d2h != w.d2h || g_launches != 1 || g_cores != 2) { Fail(line, "o-rec"); }
    if (g_h2d.size() != 5) { Fail(line, "o-h2dCount"); return; }
    for (size_t i = 0; i < w.ix->size() * 4; ++i) {
        if (g_h2d[3][i] != reinterpret_cast<const char*>(w.ix->data())[i]) { Fail(line, "h2d-ix"); return; }
    }
    uint32_t gw[30]; std::memcpy(gw, g_h2d[4].data(), sizeof(gw));
    for (int i = 0; i < 30; ++i) { if (gw[i] != w.tile[i]) { Fail(line, "o-tile"); return; } }
}
void Guards(int line) {
    g_core_num = 0; ResetRec();
    aclfftFft1DN(g_xb, g_yb, 32768, 0, 1, 1, nullptr);
    if (g_cores != 1) { Fail(line, "o-core0"); }
    g_core_num = 2; ResetRec();
    aclError rc = aclfftFft1DN(g_xb, g_yb, 32768, 0, 0, 1, nullptr);
    if (rc != ACL_ERROR_INVALID_PARAM || !g_allocs.empty()) { Fail(line, "o-rej"); }
    g_null_platform = true;
    rc = aclfftFft1DN(g_xb, g_yb, 32768, 0, 1, 1, nullptr);
    g_null_platform = false;
    if (rc != ACL_ERROR_INTERNAL_ERROR || !g_allocs.empty()) { Fail(line, "o-nullplat"); }
}
int main() {
    CheckRadix();
    CheckTilingArgs();
    CheckRepeat();
    CheckTables();
    CheckValidate();
    ResetRec(); aclError rc = aclfftFft1DN(g_xb, g_yb, 8388608, 0, 256, 1, nullptr);
    if (rc != ACL_ERROR_INVALID_PARAM || !g_allocs.empty()) { Fail(__LINE__, "span513"); }
    ResetRec(); rc = aclfftFft1DN(g_xb, g_yb, 32768, 0, 10, 1, nullptr);
    if (rc != ACL_SUCCESS || g_allocs.empty()) { Fail(__LINE__, "span513-ok"); }
    auto ix1 = WantIndex({32, 16, 64}), ix2 = WantIndex({2, 64, 64, 64});
    const uint32_t t1[30] = {32768, 2, 160, 3, 32, 16, 64, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0,
                             1, 1, 1, 0, 0, 4, 6, 6, 0, 0, 4294967295u};
    const uint32_t t2[30] = {524288, 1, 10, 4, 2, 64, 64, 64, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0,
                             1, 1, 1, 1, 0, 2, 2, 2, 2, 0, 1};
    Happy(32768, 2, 1, {{524288, 524288, 86016, 270336, 8192, 10485760, 120}, {524288}, &ix1, t1}, __LINE__);
    Happy(524288, 1, 0, {{4194304, 4194304, 196672, 6324224, 32768, 10485760, 120}, {4194304}, &ix2, t2}, __LINE__);
    Guards(__LINE__);
    if (g_fail) { std::printf("FFT1D-N HOST CONTRACT FAILED\n"); return 1; }
    std::printf("FFT1D-N HOST CONTRACT PASS\n"); return 0;
}
DRV
g++ -std=c++17 -O1 -I "${sandbox}/stubs" -I "${repo_root}/src/common/host" -I "${repo_root}/src/common/tiling" \
    -I "${repo_root}/src/fft1_d" -I "${repo_root}/src/fft1_d/arch32/fft_n" \
    "${sandbox}/drv.cpp" -o "${sandbox}/drv"
"${sandbox}/drv" || { echo "test_fft1d_n_host_contract: FAIL"; exit 1; }
echo "test_fft1d_n_host_contract: PASS"
