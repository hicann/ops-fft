# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住 Ascend950 三个 1D 叶 TU 的宿主构表契约（同种三份拷贝实现，按清单合并一个 PR）：
# fft1_d_c2c.cpp / irfft1_d_fft.cpp / rfft1_d_fft.cpp 的 SetTilingData 分解（radix 域 {2..19} vs
# {2,3,5,7}、M 链、offset 累计、#337 空分解拒绝、workspaceOffsets 公式、rfft 独有 isOddN 与偶 n
# 取半）与 GenerateDft/Twiddle 尺寸及逐项单位根 oracle（rfft 另钉 GenerateTwPostProcess）。此前零执行覆盖。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
for s in fft1_d/arch35/fft/fft1_d_c2c irfft1_d/arch35/fft/irfft1_d_fft rfft1_d/arch35/fft/rfft1_d_fft; do
    grep -q 'static aclError SetTilingData' "${repo_root}/src/${s}.cpp" || { echo "FAIL: ${s} TU changed" >&2; exit 1; }
done
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_arch35_host_tables_contract: SKIP (g++/python3 required)"
    exit 0
fi
tmp_dir=$(mktemp -d); trap 'rm -rf -- "$tmp_dir"' EXIT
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
    lib/matrix/matmul/matmul.h lib/matmul_intf.h fft1_d_c2c_kernel.h irfft1_d_fft_kernel.h \
    rfft1_d_fft_kernel.h; do
    printf '#pragma once\n' > "$tmp_dir/stubs/$h"
done
# 三个真实 TU → 宿主 TU：相对 include 归一 + 各自 Run*Device 发射体替换为空成功桩（断言恰一处）。
python3 - "$repo_root" "$tmp_dir" <<'PY'
import re, sys
root, tmp = sys.argv[1], sys.argv[2]
jobs = [("src/fft1_d/arch35/fft/fft1_d_c2c.cpp", "host_tu1.cpp"),
        ("src/irfft1_d/arch35/fft/irfft1_d_fft.cpp", "host_tu2.cpp"),
        ("src/rfft1_d/arch35/fft/rfft1_d_fft.cpp", "host_tu3.cpp")]
for rel, out in jobs:
    text = open(f"{root}/{rel}", encoding="utf-8").read()
    text = re.sub(r'#include "\.\./+([\w.]+\.h)"', r'#include "\1"', text)
    pat = re.compile(r"(static aclError Run\w*Device\([^)]*\))\s*\{.*?\n\}", re.DOTALL)
    text, n = pat.subn(r"\1 { return ACL_SUCCESS; }", text, count=1)
    assert n == 1, f"{rel}: Run device pattern did not match"
    open(f"{tmp}/{out}", "w", encoding="utf-8").write(text)
PY
inc=(-I"$tmp_dir/stubs" -I"$repo_root/src/common/host" -I"$repo_root/src/common/tiling"
     -I"$repo_root/src/fft1_d" -I"$repo_root/src/fft1_d/arch35" -I"$repo_root/src/fft1_d/arch35/fft"
     -I"$repo_root/src/irfft1_d" -I"$repo_root/src/irfft1_d/arch35/fft"
     -I"$repo_root/src/rfft1_d" -I"$repo_root/src/rfft1_d/arch35/fft")
cat > "$tmp_dir/common.h" <<'EOF'
#define CHK(cond, code) do { if (!(cond)) return code; } while (0)
static void ORC(int64_t k, int64_t p, double sign, float& re, float& im)
{
    const double a = sign * K_2PI * (double)(((k % p) + p) % p) / (double)p;
    re = (float)std::cos(a); im = (float)std::sin(a);
}
EOF
cat > "$tmp_dir/driver1.cpp" <<'EOF'
#include "host_tu1.cpp"
#include "common.h"
int main()
{
    Fft1DC2CTilingData t, u; float re = 0.f, im = 0.f;
    CHK(SetTilingData(t, 12, 0, 3) == ACL_SUCCESS, 1);
    CHK(t.radix_arr[0] == 2 && t.M_arr[0] == 6 && t.radix_arr[1] == 2 && t.M_arr[1] == 3 &&
        t.radix_arr[2] == 3 && t.M_arr[2] == 1 && t.radixListLen == 3, 1);
    CHK(t.batchSize == 3 && t.fftN == 12 && t.isInverse == 0, 1);
    CHK(t.dft_offset_arr[0] == 0 && t.dft_offset_arr[1] == 8 && t.dft_offset_arr[2] == 16, 2);
    CHK(t.tw_offset_arr[0] == 0 && t.tw_offset_arr[1] == 24 && t.tw_offset_arr[2] == 36, 2);
    CHK(t.workspaceOffsets[0] == 0 && t.workspaceOffsets[1] == 288 && t.workspaceOffsets[4] == 0, 2);
    CHK(SetTilingData(u, 15, 0, 1) == ACL_SUCCESS && u.radix_arr[0] == 3 && u.M_arr[0] == 5 &&
        u.radix_arr[1] == 5 && u.M_arr[1] == 1 && u.radixListLen == 2, 1);
    CHK(SetTilingData(u, 19, 1, 1) == ACL_SUCCESS && u.radix_arr[0] == 19 && u.M_arr[0] == 1 &&
        u.isInverse == 1, 1);
    for (int64_t n : {1, 23, 46})
        CHK(SetTilingData(u, n, 0, 1) == ACL_ERROR_INVALID_PARAM, 3);
    const auto d = GenerateDftMatrix(3, 0);
    CHK(d.size() == 18, 4);
    ORC(1, 3, -1.0, re, im);
    CHK(std::fabs(d[7] - re) <= 1e-4f && std::fabs(d[10] - im) <= 1e-4f, 4);
    const auto w = GenerateTwiddleFactors(2, 3, 0);
    CHK(w.size() == 12, 5);
    ORC(1, 6, -1.0, re, im);
    CHK(std::fabs(w[7] - re) <= 1e-4f && std::fabs(w[10] - im) <= 1e-4f, 5);
    CHK(GenerateTwiddleFactors(0, 3, 0).empty() && GenerateTwiddleFactors(2, 0, 0).empty(), 5);
    return 0;
}
EOF
cat > "$tmp_dir/driver2.cpp" <<'EOF'
#include "host_tu2.cpp"
#include "common.h"
int main()
{
    Irfft1DfftTilingData t, u; float re = 0.f, im = 0.f;
    CHK(SetTilingData(t, 6, 0, 3) == ACL_SUCCESS, 21);
    CHK(t.radix_arr[0] == 2 && t.M_arr[0] == 3 && t.radix_arr[1] == 3 && t.M_arr[1] == 1 &&
        t.radixListLen == 2, 21);
    CHK(t.batchSize == 3 && t.fftN == 6 && t.isInverse == 0, 21);
    CHK(t.fft_offset_arr[0] == 0 && t.fft_offset_arr[1] == 8, 22);
    CHK(t.tw_offset_arr[0] == 0 && t.tw_offset_arr[1] == 12, 22);
    CHK(t.workspaceOffsets[1] == 144 && t.workspaceOffsets[0] == 0 && t.workspaceOffsets[4] == 0, 22);
    CHK(SetTilingData(u, 105, 0, 1) == ACL_SUCCESS && u.radixListLen == 3 && u.radix_arr[0] == 3 &&
        u.radix_arr[1] == 5 && u.radix_arr[2] == 7, 21);
    for (int64_t n : {1, 11, 22})
        CHK(SetTilingData(u, n, 0, 1) == ACL_ERROR_INVALID_PARAM, 23);
    const auto d = GeneratefftMatrixHost(3, 0);
    CHK(d.size() == 18, 24);
    ORC(1, 3, -1.0, re, im);
    CHK(std::fabs(d[7] - re) <= 1e-4f && std::fabs(d[10] - im) <= 1e-4f, 24);
    const auto w = GenerateTwiddleFactorsHost(2, 3, 1);
    CHK(w.size() == 12, 25);
    ORC(1, 6, 1.0, re, im);
    CHK(std::fabs(w[7] - re) <= 1e-4f && std::fabs(w[10] - im) <= 1e-4f, 25);
    CHK(GenerateTwiddleFactorsHost(0, 3, 0).empty() && GenerateTwiddleFactorsHost(2, 0, 0).empty(), 25);
    return 0;
}
EOF
cat > "$tmp_dir/driver3.cpp" <<'EOF'
#include "host_tu3.cpp"
#include "common.h"
int main()
{
    Rfft1DFftTilingData t, u; float re = 0.f, im = 0.f;
    CHK(SetTilingData(t, 12, 0, 3) == ACL_SUCCESS, 31);
    CHK(t.isOddN == 0 && t.radix_arr[0] == 2 && t.M_arr[0] == 3 && t.radix_arr[1] == 3 &&
        t.M_arr[1] == 1 && t.radixListLen == 2, 31);
    CHK(t.dft_offset_arr[0] == 0 && t.dft_offset_arr[1] == 8 && t.tw_offset_arr[0] == 0 &&
        t.tw_offset_arr[1] == 12, 32);
    CHK(t.workspaceOffsets[1] == 144 && t.workspaceOffsets[0] == 0, 32);
    CHK(SetTilingData(u, 9, 1, 2) == ACL_SUCCESS && u.isOddN == 1 && u.radix_arr[0] == 3 &&
        u.M_arr[0] == 3 && u.radix_arr[1] == 3 && u.M_arr[1] == 1 && u.radixListLen == 2 &&
        u.workspaceOffsets[1] == 144, 31);
    CHK(SetTilingData(u, 8, 0, 1) == ACL_SUCCESS && u.isOddN == 0 && u.radixListLen == 2 &&
        u.radix_arr[0] == 2 && u.M_arr[0] == 2, 31);
    for (int64_t n : {1, 2, 11})
        CHK(SetTilingData(u, n, 0, 1) == ACL_ERROR_INVALID_PARAM, 33);
    const auto d = GenerateDftMatrixHost(3);
    CHK(d.size() == 18, 34);
    ORC(1, 3, -1.0, re, im);
    CHK(std::fabs(d[7] - re) <= 1e-4f && std::fabs(d[10] - im) <= 1e-4f, 34);
    const auto w = GenerateTwiddleFactorsHost(2, 3);
    CHK(w.size() == 12, 34);
    ORC(2, 6, -1.0, re, im);
    CHK(std::fabs(w[8] - re) <= 1e-4f && std::fabs(w[11] - im) <= 1e-4f, 34);
    CHK(GenerateTwiddleFactorsHost(0, 3).empty(), 34);
    const auto p = GenerateTwPostProcess(12);
    CHK(p.size() == 14, 35);
    CHK(std::fabs(p[0] - 1.f) <= 1e-4f && std::fabs(p[1]) <= 1e-4f, 35);
    ORC(6, 12, -1.0, re, im);
    CHK(std::fabs(p[12] - re) <= 1e-4f && std::fabs(p[13] - im) <= 1e-4f, 35);
    CHK(GenerateTwPostProcess(0).empty(), 36);
    return 0;
}
EOF
rc=0; for t in 1 2 3; do
    g++ -std=c++17 "${inc[@]}" "$tmp_dir/driver$t.cpp" -o "$tmp_dir/bin$t" || exit 1
    r=0; "$tmp_dir/bin$t" 2>/dev/null || r=$?
    if [ "$r" -ne 0 ] && [ "$rc" -eq 0 ]; then rc=$r; fi
done
case "$rc" in
    0) ;;
    1|2|3|4|5) echo "FAIL: c2c (fft1_d arch35) tiling/generator contract regressed (rc=$rc)" >&2; exit 1 ;;
    21|22|23|24|25) echo "FAIL: irfft (irfft1_d arch35) contract regressed (rc=$rc)" >&2; exit 1 ;;
    31|32|33|34|35|36) echo "FAIL: rfft (rfft1_d arch35) contract regressed (rc=$rc)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac
echo "test_arch35_host_tables_contract: PASS"
