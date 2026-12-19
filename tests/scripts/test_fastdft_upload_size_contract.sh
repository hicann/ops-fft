# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住 Ascend950 R2C FastDFT 的上传尺寸与核心切分契约（src/rfft1_d/arch35/fast_dft/rfft1_d_fast_dft.cpp）：
# #407 恒补齐口径 DftMatrPadLen(n)=n+pad-n%pad（对齐时仍追加完整 pad 段，防"列条件补齐"式
# 低报——历史缺陷类：n=32 时 40×32=1280 < 实际 40×48=1920，上传少一截即设备侧越界读）；
# CalcDftRealOverallSize=两档补齐维乘积；Rfft1DDftGen 生成侧尺寸与消费侧恒等（#407 两侧共用口径）；
# SetTilingData 核心切分（batches/coreNum 取整 + 余数、coreNum=0 除数守卫、length/dftRealOverallSize 传导）。
# 既有 test_fast_dft_quadrant_roots.py 只钉 Rfft1DDftGen 逐项三角值，尺寸/切分面零断言。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="${repo_root}/src/rfft1_d/arch35/fast_dft/rfft1_d_fast_dft.cpp"
grep -q 'template <uint32_t Pad>' "$source_file" || { echo "FAIL: DftMatrPadLen template missing" >&2; exit 1; }
grep -q 'static int SetTilingData' "$source_file" || { echo "FAIL: SetTilingData missing" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
    echo "test_fastdft_upload_size_contract: SKIP (g++/python3 required)"
    exit 0
fi
tmp_dir=$(mktemp -d); trap 'rm -rf -- "$tmp_dir"' EXIT
# 切片配方沿用 test_fast_dft_quadrant_roots.py：取 DftMatrPadLen..Rfft1DDftGen 宿主段，
# 常量桩与 fft_real_root 守卫技巧（预定义 FFT_COMMON_CORE_H 跳过重链）同款。
python3 - "$repo_root" "$tmp_dir" <<'PY'
import sys
root, tmp = sys.argv[1], sys.argv[2]
text = open(f"{root}/src/rfft1_d/arch35/fast_dft/rfft1_d_fast_dft.cpp", encoding="utf-8").read()
start = text.index("template <uint32_t Pad>")
end = text.index('extern "C" __global__')
assert start < end, "slice anchors out of order"
open(f"{tmp}/slice.cpp", "w", encoding="utf-8").write(text[start:end])
PY
cat > "$tmp_dir/stubs.h" <<'EOF'
#include <cmath>
#include <cstdint>
#include <vector>
#include "rfft1_d_tilingdata.h"
constexpr uint32_t NZ_BORDER = 8;
constexpr uint32_t NZ_BLOCK = 16;
constexpr uint32_t COMPLEX_PART = 2;
constexpr uint32_t RFFT_SYMMETRY_DIVISOR = 2;
constexpr uint32_t BACKWARD = 0;
constexpr uint32_t FORWARD = 2;
static const double INIT_VALUE = 0.;
constexpr double K_PI = 3.14159265358979323846;
constexpr double K_2PI = 2 * K_PI;
#define FFT_COMMON_CORE_H
#include "fft_real_root.h"
using aclError = int;
constexpr aclError ACL_SUCCESS = 0;
EOF
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include "stubs.h"
#include "slice.cpp"
#define CHK(cond, code) do { if (!(cond)) return code; } while (0)
int main()
{
    for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 24u, 25u, 31u, 32u, 33u,
                       47u, 48u, 63u, 64u, 65u, 127u, 128u, 255u, 256u, 1021u, 1023u, 1024u,
                       2047u, 2048u, 4095u, 4096u}) {
        const size_t padB = n + (NZ_BORDER - n % NZ_BORDER);
        const size_t padR = n + (NZ_BLOCK - n % NZ_BLOCK);
        CHK(DftMatrPadLen<NZ_BORDER>(n) == padB, 1);
        CHK(DftMatrPadLen<NZ_BLOCK>(n) == padR, 2);
        CHK(CalcDftRealOverallSize(n) == padB * padR, 3);
        const auto m = Rfft1DDftGen(n, BACKWARD);
        CHK(m.size() == padB * padR, 4);
    }
    struct C { uint32_t cores, batches, per, left; };
    static const C kC[] = {{4, 7, 1, 3}, {1, 5, 5, 0}, {0, 9, 9, 0}, {8, 64, 8, 0}, {3, 1, 0, 1}, {2, 2, 1, 0}};
    for (const auto& c : kC) {
        Rfft1DTilingData t{};
        CHK(SetTilingData(t, 64, c.cores, c.batches) == ACL_SUCCESS, 10);
        CHK(t.length == 64 && t.batchesPerCore == c.per && t.leftOverBatches == c.left, 11);
        CHK(t.dftRealOverallSize == CalcDftRealOverallSize(64), 12);
    }
    return 0;
}
EOF
g++ -std=c++17 -I"$tmp_dir" -I"$repo_root/src/common/host" -I"$repo_root/src/rfft1_d/arch35/fast_dft" \
    "$tmp_dir/driver.cpp" -o "$tmp_dir/size_guard"
rc=0
"$tmp_dir/size_guard" 2>/dev/null || rc=$?
case "$rc" in
    0) ;;
    1|2) echo "FAIL: DftMatrPadLen #407 constant-pad contract regressed" >&2; exit 1 ;;
    3|12) echo "FAIL: CalcDftRealOverallSize upload-size contract regressed" >&2; exit 1 ;;
    4) echo "FAIL: generator/consumer size mismatch (Rfft1DDftGen vs pad product)" >&2; exit 1 ;;
    10) echo "FAIL: SetTilingData rejected valid input" >&2; exit 1 ;;
    11) echo "FAIL: core split (per-core/leftover, coreNum=0 guard) regressed" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac
echo "test_fastdft_upload_size_contract: PASS"
