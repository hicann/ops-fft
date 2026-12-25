# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the r2c_fft5 kernel tiling entry guard."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER_CPP = r"""#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>

#define __aicore__
#include "rfft1_d_r2c_fft5_tiling_guard.h"

using Rfft1DR2CFft5Kernel::Fft5TilingParams;
using Rfft1DR2CFft5Kernel::IsValidFft5Tiling;

static bool Check(
    int32_t n, int32_t batch, int32_t n1, int32_t n2, int32_t n3, int32_t n4, int32_t n5, int blockNum)
{
    Fft5TilingParams params{n, batch, n1, n2, n3, n4, n5, blockNum};
    return IsValidFft5Tiling(params);
}

int main()
{
    // Valid power-of-two FFT5 ranges (2^26 .. 2^29)
    assert(Check(1 << 26, 1, 32, 32, 32, 32, 32, 24));
    assert(Check(1 << 27, 2, 64, 32, 32, 32, 32, 24));
    assert(Check(1 << 28, 1, 64, 64, 32, 32, 32, 24));
    assert(Check(1 << 29, 1, 64, 64, 64, 32, 32, 24));
    // Boundary valid decomposition with row == 128, col == 128, n5 == 64
    assert(Check(32768, 1, 16, 8, 2, 1, 64, 1));

    // Invalid N, batch, blockNum
    assert(!Check(0, 1, 32, 32, 32, 32, 32, 24));
    assert(!Check(-64, 1, 32, 32, 32, 32, 32, 24));
    assert(!Check((1 << 26) + 1, 1, 32, 32, 32, 32, 32, 24));
    assert(!Check(1 << 26, 0, 32, 32, 32, 32, 32, 24));
    assert(!Check(1 << 26, -1, 32, 32, 32, 32, 32, 24));
    assert(!Check(1 << 26, 1, 32, 32, 32, 32, 32, 0));
    assert(!Check(1 << 26, 1, 32, 32, 32, 32, 32, -1));

    // Zero or negative factors
    assert(!Check(1 << 26, 1, 0, 32, 32, 32, 32, 24));
    assert(!Check(1 << 26, 1, 32, 0, 32, 32, 32, 24));
    assert(!Check(1 << 26, 1, 32, 32, 0, 32, 32, 24));
    assert(!Check(1 << 26, 1, 32, 32, 32, 0, 32, 24));
    assert(!Check(1 << 26, 1, 32, 32, 32, 32, 0, 24));
    assert(!Check(1 << 26, 1, -32, -32, 32, 32, 32, 24));

    // n5 > 64 causes 8192 / n5 / 128 == 0 infinite loop; n5 > 128 causes 128 / n5 == 0 div-by-zero
    assert(!Check(1 << 26, 1, 32, 32, 16, 16, 128, 24));
    assert(!Check(1 << 26, 1, 32, 32, 16, 8, 256, 24));

    // n4 * n5 > 8192 causes 8192 / n4 / n5 == 0 infinite loop in ComputeFft5Dft4
    assert(!Check(1 << 26, 1, 32, 32, 2, 256, 64, 24));

    // row < 128 or col < 128
    assert(!Check(16384, 1, 8, 8, 2, 2, 32, 1));
    assert(!Check(16384, 1, 16, 8, 2, 2, 16, 1));

    // Product mismatch or int32 overflow in row/col
    assert(!Check(1 << 26, 1, 32, 32, 32, 32, 16, 24));
    assert(!Check(1 << 26, 1, 65536, 65536, 1, 1, 1, 24));
    assert(!Check(1 << 26, 1, 16, 8, 65536, 65536, 1, 24));
    assert(!Check(std::numeric_limits<int32_t>::max() - 1, 1, 16, 8, 32, 32, 32, 24));

    std::cout << "R2C_FFT5_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_r2c_fft5_tiling_guard_rejects_invalid_tiling(tmp_path):
    """IsValidFft5Tiling rejects invalid factors, overflow, and zero-step bounds."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c_fft5 tiling guard test")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_r2c_fft5_tiling_guard"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft5"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "R2C_FFT5_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
