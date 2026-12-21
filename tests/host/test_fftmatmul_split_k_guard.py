# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression tests for div-by-zero guards in fft_matmul_split_k_kernel."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
HEADER_PATH = ROOT / "src/common/kernel/fft/fftmatmul.h"

TEST_DRIVER = r"""
#include <cassert>
#include <cstdint>

constexpr int32_t L0AB_PINGPONG_BUFFER_LEN = 32 * 1024 / sizeof(float);  // 8192
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define ROUND(a, b) (((a) + (b) - 1) / (b) * (b))

static bool RunSplitKSchedule(
    int64_t batch_size, int64_t M, int64_t N, int64_t K,
    int32_t tile_M0, int32_t tile_N0, int32_t tile_K0,
    int32_t* out_k_part_len, int32_t* out_k_part_loop, int64_t* out_m_loop)
{
    if (batch_size <= 0 || M <= 0 || N <= 0 || K <= 0 || tile_M0 < 0 || tile_N0 < 0 || tile_K0 < 0) {
        return false;
    }
    if (tile_M0 == 0) {
        tile_M0 = 1;
    }
    if (tile_N0 == 0) {
        tile_N0 = 1;
    }
    if (tile_K0 == 0) {
        tile_K0 = 1;
    }
    int32_t batch_len = L0AB_PINGPONG_BUFFER_LEN * 2 / (tile_K0 * tile_N0);
    batch_len += (batch_len == 0);
    int64_t m_loop = (M + tile_M0 - 1) / tile_M0;
    if (m_loop == 0) {
        m_loop = 1;
    }
    int64_t n_loop = (N + tile_N0 - 1) / tile_N0;
    int64_t k_loop = (K + tile_K0 - 1) / tile_K0;
    int32_t batch_actual = (batch_size < batch_len) ? static_cast<int32_t>(batch_size) : batch_len;
    int32_t m_actual = (m_loop == 1) ? static_cast<int32_t>(M) : tile_M0;
    int32_t n_actual = (n_loop == 1) ? static_cast<int32_t>(N) : tile_N0;
    int32_t m_round = (m_actual + 15) / 16 * 16;
    int32_t n_round = (n_actual + 15) / 16 * 16;
    int32_t mn_max = m_round > batch_actual * n_round ? m_round : batch_actual * n_round;
    int32_t k_part_len = L0AB_PINGPONG_BUFFER_LEN / mn_max / 16 * 16;
    if (k_part_len > tile_K0 / 2 && k_part_len < tile_K0) {
        k_part_len = MIN(k_part_len, ROUND(tile_K0 / 2, 16));
    }
    k_part_len += (k_part_len == 0);
    int32_t k_actual = (k_loop == 1) ? static_cast<int32_t>(K) : tile_K0;
    int32_t k_part_loop = (k_actual + k_part_len - 1) / k_part_len;
    *out_k_part_len = k_part_len;
    *out_k_part_loop = k_part_loop;
    *out_m_loop = m_loop;
    return true;
}

int main()
{
    int32_t k_part_len = 0;
    int32_t k_part_loop = 0;
    int64_t m_loop = 0;

    // Trigger case: mn_max = 16 * 64 = 1024 -> 8192 / 1024 / 16 * 16 == 0 before fix.
    assert(RunSplitKSchedule(16, 16, 64, 16, 16, 64, 16, &k_part_len, &k_part_loop, &m_loop));
    assert(k_part_len == 1);
    assert(k_part_loop == 16);
    assert(m_loop == 1);

    // Invalid inputs must return early.
    assert(!RunSplitKSchedule(0, 16, 64, 16, 16, 64, 16, &k_part_len, &k_part_loop, &m_loop));
    assert(!RunSplitKSchedule(16, 0, 64, 16, 16, 64, 16, &k_part_len, &k_part_loop, &m_loop));
    assert(!RunSplitKSchedule(16, 16, 0, 16, 16, 64, 16, &k_part_len, &k_part_loop, &m_loop));
    assert(!RunSplitKSchedule(16, 16, 64, 0, 16, 64, 16, &k_part_len, &k_part_loop, &m_loop));
    assert(!RunSplitKSchedule(16, 16, 64, 16, -1, 64, 16, &k_part_len, &k_part_loop, &m_loop));
    assert(!RunSplitKSchedule(16, 16, 64, 16, 16, -1, 16, &k_part_len, &k_part_loop, &m_loop));
    assert(!RunSplitKSchedule(16, 16, 64, 16, 16, 64, -1, &k_part_len, &k_part_loop, &m_loop));

    // Zero tile sizes clamp to 1 safely.
    assert(RunSplitKSchedule(4, 16, 16, 16, 0, 0, 0, &k_part_len, &k_part_loop, &m_loop));
    assert(k_part_len >= 1);
    assert(k_part_loop >= 1);
    assert(m_loop >= 1);

    return 0;
}
"""


def _extract_split_k_body() -> str:
    text = HEADER_PATH.read_text(encoding="utf-8")
    marker = "void fft_matmul_split_k_kernel("
    start = text.find(marker)
    assert start != -1, f"Could not find {marker} in {HEADER_PATH}"
    return text[start:]


def test_split_k_guard_clauses_present_before_use():
    body = _extract_split_k_body()

    guard_pattern = (
        r"if\s*\(\s*batch_size\s*<=\s*0\s*\|\|\s*M\s*<=\s*0\s*\|\|\s*N\s*<=\s*0"
        r"\s*\|\|\s*K\s*<=\s*0\s*\|\|\s*tile_M0\s*<\s*0\s*\|\|\s*tile_N0\s*<\s*0"
        r"\s*\|\|\s*tile_K0\s*<\s*0\s*\)\s*\{\s*return;\s*\}"
    )
    guard_match = re.search(guard_pattern, body)
    assert guard_match is not None, "Missing early return guard in split_k kernel"
    set_flag_pos = body.find("SET_FLAG(")
    assert set_flag_pos != -1 and guard_match.start() < set_flag_pos, (
        "Early return guard must precede SET_FLAG calls"
    )

    m_loop_pattern = (
        r"int64_t\s+m_loop\s*=\s*\(M\s*\+\s*tile_M0\s*-\s*1\)\s*/\s*tile_M0;"
        r"\s*if\s*\(\s*m_loop\s*==\s*0\s*\)\s*\{\s*m_loop\s*=\s*1;\s*\}"
    )
    assert re.search(m_loop_pattern, body), "Missing m_loop == 0 guard in split_k"

    k_part_pattern = (
        r"k_part_len\s*=\s*MIN\(k_part_len,\s*ROUND\(tile_K0\s*/\s*2,\s*16\)\);"
        r"\s*k_part_len\s*\+=\s*\(k_part_len\s*==\s*0\);"
    )
    k_part_guard = re.search(k_part_pattern, body)
    assert k_part_guard is not None, "Missing k_part_len == 0 guard in split_k"
    k_part_loop_pos = body.find(
        "int32_t k_part_loop = (k_actual + k_part_len - 1) / k_part_len;"
    )
    assert k_part_loop_pos != -1 and k_part_guard.end() < k_part_loop_pos, (
        "k_part_len == 0 guard must precede k_part_loop division"
    )


def test_split_k_arithmetic_with_large_mn_max_and_invalid_inputs(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip(
            "g++ is required to execute the C++ host arithmetic regression test"
        )

    body = _extract_split_k_body()
    assert "k_part_len += (k_part_len == 0);" in body

    source = tmp_path / "test_fftmatmul_split_k_guard.cpp"
    source.write_text(TEST_DRIVER, encoding="utf-8")
    executable = tmp_path / "test_fftmatmul_split_k_guard"
    subprocess.run(
        [compiler, "-std=c++17", str(source), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        [str(executable)], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
