# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: ComputeFft3_2Dft3Tail clamps compBatch to each core's slice."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
TAIL_KERNEL = ROOT / "src/rfft1_d/arch32/r2c_fft3_2/rfft1_d_r2c_fft3_2_kernel.h"

STUBS = r"""#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
using std::max;
using std::min;
template <typename T>
struct GlobalTensor {
    int64_t off = 0;
    GlobalTensor<T> operator[](int64_t idx) const { return {off + idx}; }
};
static int g_cur_start = 0;
static int g_cur_end = 0;
static std::vector<int>* g_tile_hits = nullptr;
template <typename T>
struct CMatmulCustom {
    int64_t last_base = -1;
    int64_t step = 1;
    void SetMatrix(GlobalTensor<T>, GlobalTensor<T>, GlobalTensor<T>,
                   GlobalTensor<T> wg3, int, int, int, int s3, int) {
        last_base = wg3.off;
        step = s3 > 0 ? s3 : 1;
    }
    void ProcessWithTranspose(int, int, int, int, int _n1, int, int compBatch) {
        const int base_i2 = static_cast<int>(last_base / (_n1 > 0 ? _n1 : 1));
        assert(step > 0 && compBatch >= 1);
        assert(base_i2 >= g_cur_start);
        assert(base_i2 + compBatch <= g_cur_end);
        for (int k = 0; k < compBatch; ++k) {
            (*g_tile_hits)[base_i2 + k] += 1;
        }
    }
};
"""

DRIVER = r"""
static void VerifyShape(int n2, int blockNum, int n1, int32_t n3, int32_t N) {
    std::vector<int> hits(static_cast<size_t>(n2), 0);
    g_tile_hits = &hits;
    GlobalTensor<float> wg{}, wg2{}, wg3{};
    CMatmulCustom<float> opmm{};
    const int avg = n2 / blockNum;
    const int rem = n2 % blockNum;
    for (int bid = 0; bid < blockNum; ++bid) {
        g_cur_start = bid * avg + min(bid, rem);
        g_cur_end = g_cur_start + avg + (bid < rem ? 1 : 0);
        ComputeFft3_2Dft3Tail(3, n2, blockNum, bid, n1, n3, opmm, wg2,
                              0, 0, N, 2, wg, wg3);
    }
    for (int i = 0; i < n2; ++i) {
        assert(hits[static_cast<size_t>(i)] == 1);
    }
}

int main() {
    VerifyShape(32, 24, 128, 32, 131072);
    VerifyShape(16, 20, 64, 16, 16384);
    VerifyShape(1, 24, 128, 32, 4096);
    std::vector<int> empty_hits(8, 0);
    g_tile_hits = &empty_hits;
    GlobalTensor<float> wg{}, wg2{}, wg3{};
    CMatmulCustom<float> opmm{};
    ComputeFft3_2Dft3Tail(3, 8, 0, 0, 128, 32, opmm, wg2, 0, 0, 4096, 2, wg, wg3);
    for (int v : empty_hits) {
        assert(v == 0);
    }
    return 0;
}
"""


def _slice_tail_func() -> str:
    text = TAIL_KERNEL.read_text(encoding="utf-8")
    anchor = "__aicore__ inline void ComputeFft3_2Dft3Tail("
    start = text.index(anchor)
    open_b = text.index("{", start)
    depth = 1
    pos = open_b + 1
    while depth:
        depth += (text[pos] == "{") - (text[pos] == "}")
        pos += 1
    return text[start:pos] + "\n"


def test_r2c_fft3_2_tail_slice_bound(tmp_path):
    """Verify multi-core tail processing writes every i2 once within slice."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c fft3_2 tail slice bound test")
    src = tmp_path / "tail_slice.cpp"
    exe = tmp_path / "tail_slice"
    src.write_text(STUBS + _slice_tail_func() + DRIVER, encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
