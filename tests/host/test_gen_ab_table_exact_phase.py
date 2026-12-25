# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host contract tests for the arch32 R2C/C2R GenABTable builders (issue #1114):
the A/B table phase must be generated through RealFftRoot so the quarter-turn
slot (i == tableSize/2, n % 4 == 0) stores an exact 0.0f instead of the
~6.1e-17 cos residue of raw cos/sin, while every other slot stays bit-equal
to the previous raw cos/sin values (the RealFftRoot angle K_2PI*i/(2*T) is
binary-identical to K_PI*i/T for power-of-two scalings). Both table builders
are extracted from their translation units and driven directly; the quarter
slot asserts give the test mutation sensitivity against a revert to raw
cos/sin.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMON_HOST = ROOT / "src/common/host"
R2C_SOURCE = ROOT / "src/rfft1_d/arch32/r2c_fft/rfft1_d_r2c_fft.cpp"
C2R_SOURCE = ROOT / "src/irfft1_d/arch32/c2r_fft/irfft1_d_c2r_fft.cpp"

FUNC_SIGNATURE = (
    "static void GenABTable(int64_t fftN, int parity, bool forward, "
    "std::vector<float>& aTable, std::vector<float>& bTable)"
)
FUNC_END = "/* ======================== Host entry point"

SHARED_HEAD = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "fft_real_root.h"

static int failures = 0;
static bool sawQuarter = false;

static void ExpectEq(const char* tag, long long fftN, long long i, float got, float exp)
{
    if (got != exp) {
        if (failures < 16) {
            std::printf("MISMATCH %s fftN=%lld i=%lld got=%.9g exp=%.9g\n", tag, fftN, i,
                        static_cast<double>(got), static_cast<double>(exp));
        }
        failures++;
    }
}

static void ExpectQuarterZero(const char* tag, long long fftN, long long i, float got)
{
    if (got != 0.0f) {
        if (failures < 16) {
            std::printf("QUARTER NOT EXACT ZERO %s fftN=%lld i=%lld got=%.9g\n", tag, fftN, i,
                        static_cast<double>(got));
        }
        failures++;
    }
}
"""

# 两个 driver 共用的 main 骨架（codecheck 重复代码整改）：仅中段用例调用序列不同
MAIN_OPEN = r"""
int main()
{
    for (long long fftN : {2, 3, 4, 6, 8, 12, 16, 24, 32}) {
"""

MAIN_TAIL = r"""
    }
    if (!sawQuarter) {
        std::printf("QUARTER TURN SLOT NEVER EXERCISED\n");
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

R2C_CHECK_CALLS = "        CheckR2C(fftN, true);\n        CheckR2C(fftN, false);"

C2R_CHECK_CALLS = "        CheckC2R(fftN, false);\n        CheckC2R(fftN, true);"

R2C_BODY = r"""
static void CheckR2C(long long fftN, bool forward)
{
    std::vector<float> aTable;
    std::vector<float> bTable;
    GenABTable(fftN, 0, forward, aTable, bTable);
    const long long tableSize = fftN;
    const double factor = forward ? 1.0 : -1.0;
    if (static_cast<long long>(aTable.size()) != 2 * tableSize ||
        static_cast<long long>(bTable.size()) != 2 * tableSize) {
        std::printf("R2C ab-size fftN=%lld\n", fftN);
        failures++;
        return;
    }
    for (long long i = 0; i < tableSize; ++i) {
        float er = 0.0f;
        float ei = 0.0f;
        RealFftRoot(i, 2 * tableSize, 1.0, er, ei);
        ExpectEq("r2c-a0", fftN, i, aTable[i], static_cast<float>((1.0 - factor * ei) / 2.0));
        ExpectEq("r2c-a1", fftN, i, aTable[tableSize + i], static_cast<float>(er / (-2.0)));
        ExpectEq("r2c-b0", fftN, i, bTable[i], static_cast<float>((1.0 + factor * ei) / 2.0));
        ExpectEq("r2c-b1", fftN, i, bTable[tableSize + i], static_cast<float>(er / 2.0));
        if (tableSize % 2 == 0 && i == tableSize / 2) {
            sawQuarter = true;
            // The quarter-turn slot must be exactly zero (issue #1113/#1114 contract):
            // raw cos/sin leaves ~3.05e-17 here after the /2 scaling.
            ExpectQuarterZero("r2c-a1", fftN, i, aTable[tableSize + i]);
            ExpectQuarterZero("r2c-b1", fftN, i, bTable[tableSize + i]);
        }
    }
    std::vector<float> eaTable;
    std::vector<float> ebTable;
    GenABTable(fftN, 1, forward, eaTable, ebTable);
    if (!eaTable.empty() || !ebTable.empty()) {
        std::printf("R2C ab-odd fftN=%lld\n", fftN);
        failures++;
    }
}
"""

C2R_BODY = r"""
static void CheckC2R(long long fftN, bool forward)
{
    std::vector<float> aTable;
    std::vector<float> bTable;
    GenABTable(fftN, 0, forward, aTable, bTable);
    const long long tableSize = fftN;
    const long long tableStride = tableSize + 1;
    const double factor = forward ? -1.0 : 1.0;
    if (static_cast<long long>(aTable.size()) != 2 * tableStride ||
        static_cast<long long>(bTable.size()) != 2 * tableStride) {
        std::printf("C2R ab-size fftN=%lld\n", fftN);
        failures++;
        return;
    }
    for (long long i = 0; i < tableSize; ++i) {
        float er = 0.0f;
        float ei = 0.0f;
        RealFftRoot(i, 2 * tableSize, 1.0, er, ei);
        ExpectEq("c2r-a0", fftN, i, aTable[i], static_cast<float>(1.0 - factor * ei));
        ExpectEq("c2r-a1", fftN, i, aTable[tableStride + i], er);
        ExpectEq("c2r-b0", fftN, i, bTable[i], static_cast<float>(1.0 + factor * ei));
        ExpectEq("c2r-b1", fftN, i, bTable[tableStride + i], static_cast<float>(-1.0 * er));
        if (tableSize % 2 == 0 && i == tableSize / 2) {
            sawQuarter = true;
            // Quarter-turn cos slot must be exactly zero (raw cos/sin leaves ~6.1e-17).
            ExpectQuarterZero("c2r-a1", fftN, i, aTable[tableStride + i]);
            ExpectQuarterZero("c2r-b1", fftN, i, bTable[tableStride + i]);
        }
    }
    // Nyquist endpoint rows are set explicitly and must stay exact.
    if (aTable[tableSize] != 1.0f || bTable[tableSize] != 1.0f ||
        aTable[tableStride + tableSize] != -1.0f || bTable[tableStride + tableSize] != 1.0f) {
        std::printf("C2R nyquist fftN=%lld\n", fftN);
        failures++;
    }
    std::vector<float> eaTable;
    std::vector<float> ebTable;
    GenABTable(fftN, 1, forward, eaTable, ebTable);
    if (!eaTable.empty() || !ebTable.empty()) {
        std::printf("C2R ab-odd fftN=%lld\n", fftN);
        failures++;
    }
}
"""


def _extract_fn(text: str) -> str:
    start = text.index(FUNC_SIGNATURE)
    end = text.index(FUNC_END, start)
    return text[start:end]


def _run_case(tmp_path: Path, source: Path, body: str, check_calls: str, tag: str) -> str:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required to execute the C++ host A/B table test")
    tu = tmp_path / f"{tag}_check.cpp"
    tu.write_text(
        SHARED_HEAD + _extract_fn(source.read_text(encoding="utf-8")) + body
        + MAIN_OPEN + check_calls + "\n" + MAIN_TAIL + "\n",
        encoding="utf-8",
    )
    exe = tmp_path / f"{tag}_check"
    subprocess.run(
        [compiler, "-std=c++17", "-I" + str(COMMON_HOST), str(tu), "-o", str(exe)],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    return res.stdout + res.stderr


def test_r2c_gen_ab_table_exact_quarter(tmp_path):
    """R2C GenABTable stores exact RealFftRoot contract values (#1114)."""
    output = _run_case(tmp_path, R2C_SOURCE, R2C_BODY, R2C_CHECK_CALLS, "r2c_ab")
    assert "ALL PASS" in output, output


def test_c2r_gen_ab_table_exact_quarter(tmp_path):
    """C2R GenABTable stores exact RealFftRoot contract values (#1114)."""
    output = _run_case(tmp_path, C2R_SOURCE, C2R_BODY, C2R_CHECK_CALLS, "c2r_ab")
    assert "ALL PASS" in output, output
