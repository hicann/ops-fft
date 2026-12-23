# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住 Ascend950 C2C mix 叶入口的文件内宿主函数（src/fft1_d/arch35/mix/fft1_d_c2c_mix.cpp）：
# SetMixTilingData 分解契约（允许基 {2,3,5,7,11,13,17,19}、升序、乘积==fftN、#129 n=0 不死循环、
# 余因子/空表拒绝）、GenerateMixDft/Twiddle 尺寸与逐项单位根 oracle（含正反 conjugate 对称）、
# 入口编排（isInverse=1-isForward #168、coreNum 0 兜底、#472 判空、#52/#90/#130/#226 校验链）。
# 此前零执行覆盖（test_fft1d_doc_batch_gates.py 仅 grep 文档一致性）。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/fft1_d/arch35/mix/fft1_d_c2c_mix.cpp"
grep -q 'static aclError SetMixTilingData' "$source_file" || { echo "FAIL: SetMixTilingData missing" >&2; exit 1; }
grep -q 'static aclError RunFft1DC2CMixDevice' "$source_file" || { echo "FAIL: device run missing" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_fft1d_c2c_mix_contract: SKIP (g++/python3 required)"
    exit 0
fi
tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/stubs/acl" "$tmp_dir/stubs/tiling/platform" "$tmp_dir/stubs/platform" \
    "$tmp_dir/stubs/log" "$tmp_dir/stubs/kernel_tiling" "$tmp_dir/stubs/lib/matrix/matmul"
cat > "$tmp_dir/stubs/acl/acl.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_RT_THREAD_LEVEL = 0;
inline aclError aclrtMalloc(void** p, size_t n, int) { *p = std::malloc(n ? n : 1); return *p ? 0 : 500000; }
inline aclError aclrtFree(void* p) { std::free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { std::free(p); return 0; }
inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) { return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
EOF
cat > "$tmp_dir/stubs/tiling/platform/platform_ascendc.h" <<'EOF'
#pragma once
#include <cstdint>
namespace platform_ascendc {
inline int g_force_null_instance = 0;
inline uint32_t g_core_num_aiv = 4;
struct PlatformAscendCManager {
    static PlatformAscendCManager* GetInstance() {
        if (g_force_null_instance) return nullptr;
        static PlatformAscendCManager inst; return &inst;
    }
    uint32_t GetCoreNumAiv() { return g_core_num_aiv; }
};
}
EOF
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h fft1_d_c2c_mix_kernel.h; do
    printf '#pragma once\n' > "$tmp_dir/stubs/$h"
done
# 真实源文件 → 宿主 TU：include 路径归一 + 设备发射函数体替换为捕获桩（断言恰一处），其余全部真实。
python3 - "$source_file" "$tmp_dir/host_tu.cpp" <<'PY'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
text = text.replace('#include "../../fft1_d.h"', '#include "fft1_d.h"')
text = text.replace('#include "../fft_c2c_root.h"', '#include "fft_c2c_root.h"')
pattern = re.compile(r"static aclError RunFft1DC2CMixDevice\(.*?\n\}\n", re.DOTALL)
stub_fn = ("static aclError RunFft1DC2CMixDevice(const float* x, float* y, void* stream, uint32_t coreNum,"
    " uint32_t n, uint32_t batches, const FftAllMixTilingData& tilingData,"
    " const std::vector<float>& allDftMatrices, const std::vector<float>& allTwiddleFactors,"
    " const std::vector<int32_t>& radixListHost) {"
    " (void)x; (void)y; (void)stream; g_run_calls++; g_run_coreNum = coreNum; g_run_n = n;"
    " g_run_batches = batches; g_run_fftN = tilingData.fftN; g_run_isInverse = tilingData.isInverse;"
    " g_run_dftSize = allDftMatrices.size(); g_run_twSize = allTwiddleFactors.size();"
    " return ACL_SUCCESS; }\n")
patched, count = pattern.subn(stub_fn, text, count=1)
assert count == 1, "RunFft1DC2CMixDevice pattern did not match"
open(dst, "w", encoding="utf-8").write(patched)
PY
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
inline int g_run_calls = 0;
inline uint32_t g_run_coreNum = 0, g_run_n = 0, g_run_batches = 0;
inline int64_t g_run_fftN = 0; inline int32_t g_run_isInverse = -9;
inline size_t g_run_dftSize = 0, g_run_twSize = 0;
#include "host_tu.cpp"
static constexpr double TOL = 1e-4;
#define CHK(cond, code) do { if (!(cond)) return code; } while (0)
static void ORC(int64_t k, int64_t p, double sign, float& re, float& im)
{
    const double a = sign * K_2PI * (double)(((k % p) + p) % p) / (double)p;
    re = (float)std::cos(a); im = (float)std::sin(a);
}
int main()
{
    FftAllMixTilingData t; std::vector<int32_t> rl;
    const std::vector<int32_t> kExp{2, 2, 2, 3, 3, 5, 7}; float re = 0.f, im = 0.f;
    CHK(SetMixTilingData(t, 2520, 1, 4, rl) == ACL_SUCCESS, 1);
    CHK(rl == kExp, 2);
    CHK(t.radixListLen == 7 && t.batchSize == 4 && t.fftN == 2520 && t.isInverse == 1, 3);
    CHK(t.outer == 1 && t.scaleOut == 0 && t.transpose == 0, 4);
    for (int i = 0; i < 5; ++i) CHK(t.workspaceOffsets[i] == 0, 5);
    static const int64_t kNs[] = {2, 65536, 134217728, 3, 531441, 5, 3125, 7, 5764801, 11,
                                  1771561, 13, 371293, 17, 83521, 19, 2476099, 6, 2520, 43545600};
    for (int64_t n : kNs) {
        rl.clear();
        CHK(SetMixTilingData(t, n, 0, 1, rl) == ACL_SUCCESS, 10);
        int64_t prod = 1; bool asc = true;
        for (size_t i = 0; i < rl.size(); ++i) {
            const int32_t r = rl[i];
            CHK(r == 2 || r == 3 || r == 5 || r == 7 || r == 11 || r == 13 || r == 17 || r == 19, 11);
            if (i && rl[i - 1] > r) asc = false;
            prod *= r;
        }
        CHK(asc && prod == n && t.radixListLen == (int32_t)rl.size(), 12);
    }
    for (int64_t n : {0, 1, 23, 46}) {
        rl.clear();
        CHK(SetMixTilingData(t, n, 0, 1, rl) == ACL_ERROR_INVALID_PARAM, 20);
    }
    rl = {2, 3};
    const auto d0 = GenerateMixDft(rl, 0);
    const auto d1 = GenerateMixDft(rl, 1);
    CHK(d0.size() == 26 && d1.size() == 26, 30);
    static const struct { int64_t r, off; } kD[] = {{2, 0}, {3, 4}};
    for (const auto& s : kD)
        for (int64_t q = 0; q < s.r; ++q)
            for (int64_t p = 0; p < s.r; ++p) {
                ORC(p * q, s.r, -1.0, re, im);
                const size_t pos = (s.off + q * s.r + p) * 2;
                CHK(std::fabs(d0[pos] - re) <= TOL && std::fabs(d0[pos + 1] - im) <= TOL, 31);
            }
    for (size_t i = 0; i < d0.size(); i += 2)
        CHK(std::fabs(d1[i] - d0[i]) <= TOL && std::fabs(d1[i + 1] + d0[i + 1]) <= TOL, 34);
    rl = {2, 3, 5};
    const auto w0 = GenerateMixTwiddle(rl, 0);
    const auto w1 = GenerateMixTwiddle(rl, 1);
    CHK(w0.size() == 76 && w1.size() == 76, 35);
    static const struct { int64_t r, prev, off, len; } kW[] = {{2, 1, 0, 2}, {3, 2, 2, 6}, {5, 6, 8, 30}};
    for (const auto& s : kW)
        for (int64_t p = 0; p < s.r; ++p)
            for (int64_t j = 0; j < s.prev; ++j) {
                ORC(p * j, s.len, -1.0, re, im);
                const size_t pos = (s.off + p * s.prev + j) * 2;
                CHK(std::fabs(w0[pos] - re) <= TOL && std::fabs(w0[pos + 1] - im) <= TOL, 36);
                CHK(std::fabs(w1[pos] - w0[pos]) <= TOL && std::fabs(w1[pos + 1] + w0[pos + 1]) <= TOL, 38);
            }
    float x[64] = {}, y[64] = {};
    g_run_calls = 0;
    CHK(aclfftFft1DC2CMix(x, y, 6, 0, 3, 1, nullptr) == ACL_SUCCESS, 50);
    CHK(g_run_calls == 1 && g_run_n == 6 && g_run_batches == 3 && g_run_fftN == 6 && g_run_isInverse == 0, 51);
    CHK(g_run_dftSize == 26 && g_run_twSize == 16 && g_run_coreNum == 4, 52);
    platform_ascendc::g_core_num_aiv = 0; g_run_calls = 0;
    CHK(aclfftFft1DC2CMix(x, y, 6, 0, 1, 0, nullptr) == ACL_SUCCESS && g_run_coreNum == 1, 53);
    CHK(g_run_isInverse == 1, 54);
    platform_ascendc::g_force_null_instance = 1;
    CHK(aclfftFft1DC2CMix(x, y, 6, 0, 1, 1, nullptr) == ACL_ERROR_INTERNAL_ERROR, 55);
    platform_ascendc::g_force_null_instance = 0;
    CHK(aclfftFft1DC2CMix(nullptr, y, 8, 0, 1, 1, nullptr) == ACL_ERROR_INVALID_PARAM, 56);
    CHK(aclfftFft1DC2CMix(x, nullptr, 8, 0, 1, 1, nullptr) == ACL_ERROR_INVALID_PARAM, 56);
    CHK(aclfftFft1DC2CMix(x, y, 8, 1, 1, 1, nullptr) == ACL_ERROR_INVALID_PARAM, 57);
    CHK(aclfftFft1DC2CMix(x, y, 8, 0, 1, 2, nullptr) == ACL_ERROR_INVALID_PARAM, 58);
    CHK(aclfftFft1DC2CMix(x, y, 8, 0, 1, -1, nullptr) == ACL_ERROR_INVALID_PARAM, 58);
    CHK(aclfftFft1DC2CMix(x, y, 0, 0, 1, 1, nullptr) == ACL_ERROR_INVALID_PARAM, 59);
    CHK(aclfftFft1DC2CMix(x, y, (1u << 27) + 1u, 0, 1, 1, nullptr) == ACL_ERROR_INVALID_PARAM, 59);
    CHK(aclfftFft1DC2CMix(x, y, 8, 0, 0, 1, nullptr) == ACL_ERROR_INVALID_PARAM, 60);
    CHK(aclfftFft1DC2CMix(x, y, 8, 0, 0xFFFFFFFFu, 1, nullptr) == ACL_ERROR_INVALID_PARAM, 60);
    return 0;
}
EOF
g++ -std=c++17 -I"$tmp_dir/stubs" -I"$repo_root/src/common/host" -I"$repo_root/src/common/tiling" \
    -I"$repo_root/src/fft1_d" -I"$repo_root/src/fft1_d/arch35" "$tmp_dir/driver.cpp" -o "$tmp_dir/mix_guard"
rc=0; timeout 60 "$tmp_dir/mix_guard" 2>/dev/null || rc=$?
case "$rc" in
    0) ;;
    124) echo "FAIL: driver hung (n=0 radix loop regression, #129)" >&2; exit 1 ;;
    1|2|3|4|5) echo "FAIL: SetMixTilingData contract regressed (rc=$rc)" >&2; exit 1 ;;
    10) echo "FAIL: valid factorization rejected" >&2; exit 1 ;;
    11|12) echo "FAIL: radix membership/order/product/len contract regressed" >&2; exit 1 ;;
    20) echo "FAIL: unsupported or edge n (0, 1, factors >= 23) not rejected" >&2; exit 1 ;;
    30|35) echo "FAIL: mix matrix size regressed (DFT 2*sum(r^2), twiddle 2*sum(r*prev))" >&2; exit 1 ;;
    31|36) echo "FAIL: matrix layout/root regressed (DFT or twiddle stage)" >&2; exit 1 ;;
    34|38) echo "FAIL: forward/inverse conjugate symmetry regressed" >&2; exit 1 ;;
    50|51|52|53|54) echo "FAIL: entry orchestration regressed (rc=$rc)" >&2; exit 1 ;;
    55) echo "FAIL: null platform manager not handled (#472)" >&2; exit 1 ;;
    56|57) echo "FAIL: null pointer/norm not rejected (#52/#90)" >&2; exit 1 ;;
    58|59|60) echo "FAIL: domain not rejected (isForward/n/batches, #168/#130/#226)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac
echo "test_fft1d_c2c_mix_contract: PASS"
