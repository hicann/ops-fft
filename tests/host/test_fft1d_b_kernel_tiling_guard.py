# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for the fft_b kernel tiling entry guard (issue #849, #902)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER_CPP = r"""#include <cassert>
#include <cstdint>
#include <iostream>

#define __gm__
#define __aicore__
#include "fft1_d_b_tiling_guard.h"

static bool Check(int32_t fftN, int32_t batchSize, int32_t iterCount, int32_t radix0, int32_t radix1)
{
    int32_t tiling[16] = {fftN, batchSize, -1, iterCount, radix0, radix1};
    return ValidateFft1DBTiling(tiling);
}

int main()
{
    assert(!ValidateFft1DBTiling(nullptr));

    assert(Check(256, 1, 2, 16, 16));
    assert(Check(512, 2, 2, 16, 32));
    assert(Check(1024, 1, 2, 16, 64));
    assert(Check(2048, 4, 2, 32, 64));
    assert(Check(4096, 3, 2, 64, 64));
    assert(Check(8192, 2, 2, 64, 64));
    assert(Check(16384, 8, 2, 64, 64));

    assert(!Check(255, 1, 2, 16, 16));
    assert(!Check(128, 1, 2, 16, 16));
    assert(!Check(0, 1, 2, 16, 16));
    assert(!Check(-1, 1, 2, 16, 16));
    assert(!Check(-256, 1, 2, 16, 16));
    assert(!Check(300, 1, 2, 16, 16));
    assert(!Check(768, 1, 2, 16, 32));
    assert(!Check(32768, 1, 2, 64, 64));
    assert(!Check(3145984, 1, 2, 64, 64));
    assert(!Check(4194304, 1, 2, 64, 64));

    assert(!Check(256, 0, 2, 16, 16));
    assert(!Check(256, -1, 2, 16, 16));

    assert(!Check(256, 1, 1, 16, 16));
    assert(!Check(256, 1, 0, 16, 16));
    assert(!Check(256, 1, -2, 16, 16));
    assert(!Check(256, 1, 3, 16, 16));
    assert(!Check(16384, 8, 10, 64, 64));
    assert(!Check(4096, 3, 5, 64, 64));
    assert(!Check(256, 1, 11, 16, 16));

    assert(!Check(256, 1, 2, 0, 16));
    assert(!Check(256, 1, 2, 16, 0));
    assert(!Check(256, 1, 2, -16, 16));
    assert(!Check(256, 1, 2, 8, 32));
    assert(!Check(256, 1, 2, 16, 512));
    assert(!Check(4096, 1, 2, 32, 128));
    assert(!Check(256, 1, 2, 16, 32));
    assert(!Check(4096, 1, 2, 32, 64));
    assert(!Check(8192, 1, 2, 32, 64));
    assert(!Check(16384, 1, 2, 32, 64));

    std::cout << "FFT_B_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_fft1d_b_tiling_guard_rejects_invalid_tiling(tmp_path):
    """ValidateFft1DBTiling rejects out-of-range fftN, bad batch/iter, and invalid radix pairs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft_b tiling guard test")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_fft1d_b_tiling_guard"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(ROOT / "src" / "fft1_d" / "arch32" / "fft_b"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "FFT_B_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
