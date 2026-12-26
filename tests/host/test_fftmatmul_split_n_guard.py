# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression tests for the positivity guard in fft_matmul_split_n_kernel (issue #1135)."""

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

struct SplitNSchedule {
    int32_t batch_len;
    int32_t batch_remain;
    int32_t batch_loop;
    int32_t batch_actual;
    int64_t m_loop;
    int64_t n_loop;
    int32_t n_part_len;
    int32_t batch_part_len;
};

// Mirror of fft_matmul_split_n_kernel schedule arithmetic with the issue #1135
// positivity guard: invalid inputs return false instead of entering the address
// computation with non-positive batch_size/M/N/K or negative tile sizes.
static bool RunSplitNSchedule(
    int64_t batch_size, int64_t M, int64_t N, int64_t K,
    int32_t tile_M0, int32_t tile_N0, int32_t tile_K0,
    SplitNSchedule* out)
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
    int32_t batch_len = L0AB_PINGPONG_BUFFER_LEN * 2 / (tile_N0 * tile_K0);
    batch_len += (batch_len == 0);
    int32_t batch_remain = static_cast<int32_t>(batch_size % batch_len);
    int64_t m_loop = (M + tile_M0 - 1) / tile_M0;
    if (m_loop == 0) {
        m_loop = 1;
    }
    int64_t n_loop = (N + tile_N0 - 1) / tile_N0;
    int64_t batch_loop = (batch_size + batch_len - 1) / batch_len;
    if (batch_loop == 0) {
        batch_loop = 1;
    }
    int64_t N_round = (N + 16 - 1) / 16 * 16;
    int32_t n_part_len = L0AB_PINGPONG_BUFFER_LEN / tile_K0 / 16 * 16;
    if (n_part_len > tile_N0 / 2 && n_part_len < tile_N0) {
        n_part_len = MIN(n_part_len, ROUND(tile_N0 / 2, 16));
    }
    n_part_len += (n_part_len == 0);
    n_part_len = MIN(n_part_len, static_cast<int32_t>(N_round));
    int32_t batch_part_len = L0AB_PINGPONG_BUFFER_LEN / (tile_K0 * n_part_len);
    batch_part_len += (batch_part_len == 0);
    int32_t batch_actual = batch_len;
    if (batch_loop == 1 && batch_remain > 0) {
        batch_actual = batch_remain;
    }
    out->batch_len = batch_len;
    out->batch_remain = batch_remain;
    out->batch_loop = static_cast<int32_t>(batch_loop);
    out->batch_actual = batch_actual;
    out->m_loop = m_loop;
    out->n_loop = n_loop;
    out->n_part_len = n_part_len;
    out->batch_part_len = batch_part_len;
    return true;
}

int main()
{
    SplitNSchedule s{};

    // Valid single-batch case: batch_size below one batch_len slice.
    assert(RunSplitNSchedule(5, 16, 64, 16, 16, 16, 16, &s));
    assert(s.batch_len == 64);
    assert(s.batch_remain == 5);
    assert(s.batch_loop == 1);
    assert(s.batch_actual == 5);
    assert(s.m_loop == 1);
    assert(s.n_loop == 4);
    assert(s.n_part_len == 64);
    assert(s.batch_part_len == 8);

    // Valid multi-batch case: tail slice keeps batch_actual below batch_len.
    assert(RunSplitNSchedule(130, 16, 64, 16, 16, 16, 16, &s));
    assert(s.batch_loop == 3);
    assert(s.batch_remain == 2);
    assert(s.batch_actual == 64);

    // Invalid inputs must return early (issue #1135): non-positive dims and negative tiles.
    assert(!RunSplitNSchedule(0, 16, 64, 16, 16, 16, 16, &s));
    assert(!RunSplitNSchedule(-1, 16, 64, 16, 16, 16, 16, &s));
    assert(!RunSplitNSchedule(16, 0, 64, 16, 16, 16, 16, &s));
    assert(!RunSplitNSchedule(16, -5, 64, 16, 16, 16, 16, &s));
    assert(!RunSplitNSchedule(16, 16, 0, 16, 16, 16, 16, &s));
    assert(!RunSplitNSchedule(16, 16, 64, 0, 16, 16, 16, &s));
    assert(!RunSplitNSchedule(16, 16, 64, 16, -1, 16, 16, &s));
    assert(!RunSplitNSchedule(16, 16, 64, 16, 16, -1, 16, &s));
    assert(!RunSplitNSchedule(16, 16, 64, 16, 16, 16, -1, &s));

    // Zero tile sizes still clamp to 1 safely after the guard.
    assert(RunSplitNSchedule(5, 16, 64, 16, 0, 0, 0, &s));
    assert(s.batch_len >= 1);
    assert(s.batch_loop >= 1);
    assert(s.batch_actual >= 1);
    assert(s.m_loop >= 1);
    assert(s.n_loop >= 1);
    assert(s.n_part_len >= 1);
    assert(s.batch_part_len >= 1);

    return 0;
}
"""


def _extract_split_n_body() -> str:
    text = HEADER_PATH.read_text(encoding="utf-8")
    marker = "void fft_matmul_split_n_kernel("
    start = text.find(marker)
    assert start != -1, f"Could not find {marker} in {HEADER_PATH}"
    return text[start:]


def test_split_n_guard_clauses_present_before_use():
    body = _extract_split_n_body()

    guard_pattern = (
        r"if\s*\(\s*batch_size\s*<=\s*0\s*\|\|\s*M\s*<=\s*0\s*\|\|\s*N\s*<=\s*0"
        r"\s*\|\|\s*K\s*<=\s*0\s*\|\|\s*tile_M0\s*<\s*0\s*\|\|\s*tile_N0\s*<\s*0"
        r"\s*\|\|\s*tile_K0\s*<\s*0\s*\)\s*\{\s*return;\s*\}"
    )
    guard_match = re.search(guard_pattern, body)
    assert guard_match is not None, "Missing early return guard in split_n kernel"
    set_flag_pos = body.find("SET_FLAG(")
    assert set_flag_pos != -1 and guard_match.start() < set_flag_pos, (
        "Early return guard must precede SET_FLAG calls"
    )
    clamp_pos = body.find("if (tile_M0 == 0) {")
    assert clamp_pos != -1 and guard_match.end() < clamp_pos, (
        "Early return guard must precede the zero tile clamp"
    )

    m_loop_pattern = (
        r"int64_t\s+m_loop\s*=\s*\(M\s*\+\s*tile_M0\s*-\s*1\)\s*/\s*tile_M0;"
        r"\s*if\s*\(\s*m_loop\s*==\s*0\s*\)\s*\{\s*m_loop\s*=\s*1;\s*\}"
    )
    assert re.search(m_loop_pattern, body), "Missing m_loop == 0 guard in split_n"

    batch_len_pattern = (
        r"int32_t\s+batch_len\s*=\s*L0AB_PINGPONG_BUFFER_LEN\s*\*\s*2\s*/\s*\(tile_N0\s*\*\s*tile_K0\);"
        r"\s*batch_len\s*\+=\s*\(batch_len\s*==\s*0\);"
    )
    assert re.search(batch_len_pattern, body), "Missing batch_len == 0 guard in split_n"


def test_split_n_schedule_with_invalid_inputs(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip(
            "g++ is required to execute the C++ host arithmetic regression test"
        )

    body = _extract_split_n_body()
    assert "batch_len += (batch_len == 0);" in body

    source = tmp_path / "test_fftmatmul_split_n_guard.cpp"
    source.write_text(TEST_DRIVER, encoding="utf-8")
    executable = tmp_path / "test_fftmatmul_split_n_guard"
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
