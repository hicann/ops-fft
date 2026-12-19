# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
# 钉住 W 矩阵分块参数单一实现 FftGetTileParams（src/common/tiling/fft_tile_common.h，issue #318
# 由 host getTile 与设备 get_tile 共用收敛）：常量基线（R0=16、L0A/L0B ping-pong=8192 float、
# 分支界 45/64/8）、三输出恒正且为 16 的倍数（ROUND_UP pad 与 UB 对齐消费前提，#269）、
# tileK0*tileN0 不超过 ping-pong 缓冲容量（越界即设备侧覆写）、小分支末步 K 翻倍
# （2*RoundUp(N1,16)）、大分支末步 K0=128、N1<1 钳位等价（#122）——此前宿主侧零看守，
# 全域扫描（78 万例）证实现状正确但无回归防护。
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
header_file="${repo_root}/src/common/tiling/fft_tile_common.h"
grep -q 'inline void FftGetTileParams' "$header_file" || { echo "FAIL: FftGetTileParams missing" >&2; exit 1; }
grep -q 'FFT_TILE_L0AB_PINGPONG' "$header_file" || { echo "FAIL: L0AB constant missing" >&2; exit 1; }
if ! command -v g++ >/dev/null 2>&1; then
    echo "test_fft_tile_params_contract: SKIP (g++ required)"
    exit 0
fi
tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
cat > "$tmp_dir/driver.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <vector>
#include "tiling/fft_tile_common.h"
// 契约字面量独立于头文件常量：常量漂移由常量块单独拦（rc=20），分类逻辑不受其牵动
static constexpr int64_t K_R0 = 16, K_MAX45 = 45, K_MAX64 = 64, K_MAXN2_8 = 8, K_BUF = 8192;
static int64_t RU(int64_t n, int64_t p) { return (n + p - 1) / p * p; }
// 返回 0=通过，否则为违约码；逐例检查全部不变量
static int CheckCase(int64_t n1, int64_t n2, int64_t si, int64_t sl)
{
    int32_t m0 = 0, nn0 = 0, k0 = 0;
    FftGetTileParams(n1, n2, si, sl, m0, nn0, k0);
    if (m0 < K_R0 || nn0 < K_R0 || k0 < K_R0)
        return 21;
    if (m0 % K_R0 != 0 || nn0 % K_R0 != 0 || k0 % K_R0 != 0)
        return 22;
    if ((int64_t)k0 * (int64_t)nn0 > K_BUF * 2)
        return 23;
    int64_t cn1 = (n1 < 1) ? 1 : n1;
    bool small = (cn1 <= K_MAX45) || (cn1 <= K_MAX64 && n2 <= K_MAXN2_8);
    if (si == sl - 1) {
        if (small && k0 != 2 * RU(cn1, K_R0))
            return 24;
        if (!small && k0 != 128)
            return 25;
    }
    if (n1 < 1) {
        int32_t r0 = 0, n0r = 0, k0r = 0;
        FftGetTileParams(1, n2, si, sl, r0, n0r, k0r);
        if (m0 != r0 || nn0 != n0r || k0 != k0r)
            return 26;
    }
    return 0;
}
int main()
{
    if (FFT_TILE_R0_SIZE != K_R0 || FFT_TILE_N1_MAX45 != K_MAX45 || FFT_TILE_N1_MAX64 != K_MAX64 ||
        FFT_TILE_N2_MAX8 != K_MAXN2_8 || FFT_TILE_128 != 128 || FFT_TILE_L0AB_PINGPONG != K_BUF ||
        FFT_TILE_CALC_TWO != 2 || FFT_TILE_STEP_LEN_THREE != 3)
        return 20;
    std::vector<int64_t> n1s;
    for (int64_t v = -2; v <= 300; ++v)
        n1s.push_back(v);
    for (int64_t v : {511, 512, 513, 1023, 1024, 1025, 2047, 2048, 4095, 4096, 8191, 8192, 16383, 16384,
                      32767, 32768, 65535, 65536, 131072})
        n1s.push_back(v);
    const int64_t kN2[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65,
                           80, 96, 128, 192, 256, 512, 1024, 4096, 8192};
    for (int64_t n1 : n1s) {
        for (int64_t n2 : kN2) {
            for (int64_t sl = 1; sl <= 8; ++sl) {
                for (int64_t si = 0; si < sl; ++si) {
                    int rc = CheckCase(n1, n2, si, sl);
                    if (rc != 0)
                        return rc;
                }
            }
        }
    }
    return 0;
}
EOF
g++ -std=c++17 -I"$repo_root/src/common" "$tmp_dir/driver.cpp" -o "$tmp_dir/tile_params"
rc=0
"$tmp_dir/tile_params" 2>/dev/null || rc=$?
case "$rc" in
    0) ;;
    20) echo "FAIL: tiling constants drifted from pinned contract values" >&2; exit 1 ;;
    21) echo "FAIL: tile params not >= 16 (positive/ROUND_UP pad contract regressed)" >&2; exit 1 ;;
    22) echo "FAIL: tile params not multiples of 16 (W-matrix/UB alignment contract regressed)" >&2; exit 1 ;;
    23) echo "FAIL: tileK0*tileN0 exceeds L0A/L0B ping-pong capacity (2*8192 floats)" >&2; exit 1 ;;
    24) echo "FAIL: last-step K doubling on small branch regressed (expect 2*RoundUp(N1,16))" >&2; exit 1 ;;
    25) echo "FAIL: last-step K0=128 on large branch regressed" >&2; exit 1 ;;
    26) echo "FAIL: N1<1 clamp equivalence regressed (#122)" >&2; exit 1 ;;
    *) echo "FAIL: driver crashed with exit=${rc}" >&2; exit 1 ;;
esac
echo "test_fft_tile_params_contract: PASS"
