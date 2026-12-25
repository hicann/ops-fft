# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host contract test for GenerateBlockedTwiddle (rfft1_d_r2c_host_common.h,
issue #1113): the blocked/tail twiddle generators must store RealFftRoot
contract values -- exact 0 / +-1 at half-period / quarter-period phases --
instead of the ~1e-16 residue left by raw cos/sin. Every slot is checked
for bit-equality against a locally computed RealFftRoot reference, and the
sweep asserts that quarter-, half- and three-quarter-turn phases are all
exercised (mutation-sensitive against a revert to raw cos/sin).
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMON_HOST = ROOT / "src/common/host"
HEADER = ROOT / "src/rfft1_d/arch32/rfft1_d_r2c_host_common.h"

FUNC_SIGNATURE = "inline void GenerateBlockedTwiddle(int n, int row, int col, int blockNum,"
FUNC_END = ("inline void GenerateTiling3(int n, int n1, int n2, int n3, int blockNum, "
            "uint8_t *twiddleBuf, uint8_t *gatherBuf)")

DRIVER_HEAD = r"""
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "fft_real_root.h"

static int failures = 0;
static int turnKinds = 0;
static bool sawQuarter = false;
static bool sawHalf = false;
static bool sawThreeQuarter = false;

static void ExpectSlot(const char* tag, long long ij, float got, float exp)
{
    if (got != exp) {
        if (failures < 16) {
            std::printf("MISMATCH %s ij=%lld got=%.9g exp=%.9g\n", tag, ij,
                        static_cast<double>(got), static_cast<double>(exp));
        }
        failures++;
    }
}

static void NoteTurn(long long phase, long long period)
{
    if (phase == 0) {
        return;
    }
    if (period % 4 == 0 && phase == period / 4) {
        if (!sawQuarter) {
            sawQuarter = true;
            turnKinds++;
        }
    }
    if (period % 2 == 0 && phase == period / 2) {
        if (!sawHalf) {
            sawHalf = true;
            turnKinds++;
        }
    }
    if (period % 4 == 0 && phase == (period / 4) * 3) {
        if (!sawThreeQuarter) {
            sawThreeQuarter = true;
            turnKinds++;
        }
    }
}
"""

DRIVER_MAIN = r"""
int main()
{
    const long long n = 24;
    const int row = 8;
    const int col = 8;
    const int blockNum = 3;
    const int stepN = 2;
    const int l2Step = 2;
    const int l2Blocks = row / stepN / l2Step;
    std::vector<float> host(2ULL * static_cast<size_t>(col) *
                            static_cast<size_t>(blockNum * l2Blocks + 1), 0.0f);
    GenerateBlockedTwiddle(static_cast<int>(n), row, col, blockNum, stepN, l2Step,
                           reinterpret_cast<uint8_t *>(host.data()));

    const size_t imOffset = static_cast<size_t>(col) *
                            static_cast<size_t>(blockNum * l2Blocks + 1);

    // Blocked section: replicate the generator's (startIdx, l2Idx) enumeration.
    for (int i = 0, l2Idx = 0; l2Idx < row / stepN; ++i, l2Idx += l2Step) {
        for (int blockIdx = 0; blockIdx < blockNum; ++blockIdx) {
            const int averageM = l2Step * stepN / blockNum;
            const int remainderM = l2Step * stepN % blockNum;
            const long long startIdx =
                static_cast<long long>(blockIdx) * averageM + std::min(blockIdx, remainderM);
            const size_t base =
                static_cast<size_t>(col) * static_cast<size_t>(blockIdx + i * blockNum);
            for (int j = 0; j < col; ++j) {
                const long long ij = (startIdx + l2Idx * stepN) * static_cast<long long>(j);
                float er = 0.0f;
                float ei = 0.0f;
                RealFftRoot(ij, n, -1.0, er, ei);
                const long long phase = ((ij % n) + n) % n;
                NoteTurn(phase, n);
                ExpectSlot("blocked-re", ij, host[base + static_cast<size_t>(j)], er);
                ExpectSlot("blocked-im", ij, host[base + imOffset + static_cast<size_t>(j)], ei);
            }
        }
    }

    // Tail section: phase = j.
    const size_t tailBase = static_cast<size_t>(col) *
                            static_cast<size_t>(blockNum) * static_cast<size_t>(l2Blocks);
    for (int j = 0; j < col; ++j) {
        const long long ij = static_cast<long long>(j);
        float er = 0.0f;
        float ei = 0.0f;
        RealFftRoot(ij, n, -1.0, er, ei);
        NoteTurn(ij, n);
        ExpectSlot("tail-re", ij, host[tailBase + static_cast<size_t>(j)], er);
        ExpectSlot("tail-im", ij, host[tailBase + imOffset + static_cast<size_t>(j)], ei);
    }

    // Turn coverage: quarter, half and three-quarter phases must all have been
    // exercised on non-zero turn slots, otherwise the sweep is not sensitive.
    if (!(sawQuarter && sawHalf && sawThreeQuarter)) {
        std::printf("TURN COVERAGE MISSING quarter=%d half=%d three_quarter=%d\n",
                    sawQuarter ? 1 : 0, sawHalf ? 1 : 0, sawThreeQuarter ? 1 : 0);
        failures++;
    }

    if (failures != 0) {
        std::printf("FAILED cases=%d\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
"""


def _extract_fn(text: str, signature: str, end_marker: str) -> str:
    start = text.index(signature)
    end = text.index(end_marker, start)
    return text[start:end]


def test_r2c_blocked_twiddle_exact_phase(tmp_path):
    """GenerateBlockedTwiddle stores exact RealFftRoot contract values (#1113)."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required to execute the C++ host blocked-twiddle test")
    func_text = _extract_fn(HEADER.read_text(encoding="utf-8"), FUNC_SIGNATURE, FUNC_END)
    tu = tmp_path / "blocked_twiddle_check.cpp"
    tu.write_text(DRIVER_HEAD + func_text + DRIVER_MAIN + "\n", encoding="utf-8")
    exe = tmp_path / "blocked_twiddle_check"
    subprocess.run(
        [compiler, "-std=c++17", "-I" + str(COMMON_HOST), str(tu), "-o", str(exe)],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "ALL PASS" in res.stdout
