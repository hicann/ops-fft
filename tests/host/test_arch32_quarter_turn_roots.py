# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regression tests: exact quarter-turn roots in arch32 radix-2 and DFT host matrix builders."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMON_HOST = ROOT / "src/common/host"
FFT1D_DFT = ROOT / "src/fft1_d/arch32/dft/fft1_d_dft.cpp"
IRFFT1D_DFT = ROOT / "src/irfft1_d/arch32/dft/irfft1_d_dft.cpp"
RFFT1D_DFT = ROOT / "src/rfft1_d/arch32/dft/rfft1_d_dft.cpp"

STUBS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

constexpr double K_PI = 3.14159265358979323846;
constexpr double K_2PI = 2 * K_PI;
static const double INIT_VALUE = 0.;
static constexpr int MUL_DIV_TWO = 2;

#define FFT_COMMON_CORE_H
#include "fft_radix2_host_common.h"
"""

DRIVER = r"""
static int failures = 0;

static void Expect(float got, double exp, bool exact, const char* tag,
                   long long n, long long i, long long j) {
    bool ok = false;
    if (exact) {
        ok = (got == static_cast<float>(exp));
    } else {
        const double diff = static_cast<double>(got) - exp;
        const double mag = exp > 0.0 ? exp : -exp;
        const double tol = 1e-6 * (mag > 1.0 ? mag : 1.0);
        ok = diff <= tol && -diff <= tol;
    }
    if (!ok) {
        if (failures < 16) {
            std::printf("MISMATCH %s n=%lld i=%lld j=%lld got=%.9g exp=%.9g\n",
                        tag, n, i, j, static_cast<double>(got), exp);
        }
        failures++;
    }
}

static bool QuarterTurn(long long phase, long long period, double sign,
                        double& expCos, double& expSin) {
    long long p = phase % period;
    if (p < 0) {
        p += period;
    }
    if (p == 0) {
        expCos = 1.0;
        expSin = 0.0;
        return true;
    }
    if (period % 2 == 0 && p == period / 2) {
        expCos = -1.0;
        expSin = 0.0;
        return true;
    }
    if (period % 4 == 0 && p == period / 4) {
        expCos = 0.0;
        expSin = sign;
        return true;
    }
    if (period % 4 == 0 && p == (period / 4) * 3) {
        expCos = 0.0;
        expSin = -sign;
        return true;
    }
    const double angle = sign * K_2PI * static_cast<double>(p) / static_cast<double>(period);
    expCos = std::cos(angle);
    expSin = std::sin(angle);
    return false;
}

static void CheckRadix2WMatrix() {
    const uint32_t radices[] = {8, 16, 32, 64};
    for (uint32_t r : radices) {
        for (int fwd = 0; fwd <= 1; ++fwd) {
            for (int last = 0; last <= 1; ++last) {
                std::vector<float> m = InitWMatrixRadix2(r, fwd != 0, last != 0);
                const double sign = (fwd != 0) ? 1.0 : -1.0;
                for (size_t i = 0; i < r; ++i) {
                    for (size_t j = 0; j < r; ++j) {
                        const size_t row0 = (last != 0) ? i : (2 * i);
                        const size_t row1 = (last != 0) ? (i + r) : (2 * i + 1);
                        double ec = 0.0;
                        double es = 0.0;
                        const bool exact = QuarterTurn(static_cast<long long>(i * j), r, sign, ec, es);
                        Expect(m[row0 * 2 * r + j], ec, exact, "W_r0c", r, i, j);
                        Expect(m[row0 * 2 * r + r + j], es, exact, "W_r0s", r, i, j);
                        Expect(m[row1 * 2 * r + j], -es, exact, "W_r1s", r, i, j);
                        Expect(m[row1 * 2 * r + r + j], ec, exact, "W_r1c", r, i, j);
                    }
                }
            }
        }
    }
}

static void CheckRadix2TMatrix() {
    const std::vector<uint32_t> rv = {16, 16, 64};
    for (uint32_t iter = 0; iter < 2; ++iter) {
        std::vector<float> m = InitTMatrix(rv, iter);
        const size_t radix = rv[iter];
        size_t tempCol = 1;
        for (size_t j = iter + 1; j < rv.size(); ++j) {
            tempCol *= rv[j];
        }
        const long long period = static_cast<long long>(radix * tempCol);
        for (size_t i = 0; i < radix; ++i) {
            for (size_t j = 0; j < tempCol; j += (tempCol > 64 ? tempCol / 64 : 1)) {
                double ec = 0.0;
                double es = 0.0;
                const bool exact = QuarterTurn(static_cast<long long>(i * j), period, -1.0, ec, es);
                Expect(m[2 * i * tempCol + j], ec, exact, "T_re", period, i, j);
                Expect(m[(2 * i + 1) * tempCol + j], es, exact, "T_im", period, i, j);
            }
        }
    }
}

static void CheckArch32DftMatrices() {
    const int64_t sizes[] = {4, 8, 16, 64};
    for (int64_t n : sizes) {
        std::vector<float> c2c = BuildRotationMatrix(static_cast<uint32_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                double ec = 0.0;
                double es = 0.0;
                const bool exact = QuarterTurn(i * j, n, 1.0, ec, es);
                Expect(c2c[(2 * i) * (2 * n) + 2 * j], ec, exact, "C2C_rr", n, i, j);
                Expect(c2c[(2 * i) * (2 * n) + 2 * j + 1], -es, exact, "C2C_ri", n, i, j);
                Expect(c2c[(2 * i + 1) * (2 * n) + 2 * j], es, exact, "C2C_ir", n, i, j);
                Expect(c2c[(2 * i + 1) * (2 * n) + 2 * j + 1], ec, exact, "C2C_ii", n, i, j);
            }
        }
        std::vector<float> c2r = GenerateDftMatrixC2R(n, false);
        const int64_t nyq = n / 2;
        for (int64_t j = 0; j < n; ++j) {
            // DC and Nyquist imaginary input rows must be exact 0.0f.
            Expect(c2r[1 * n + j], 0.0, true, "C2R_dc_im", n, 0, j);
            Expect(c2r[(2 * nyq + 1) * n + j], 0.0, true, "C2R_nyq_im", n, nyq, j);
            Expect(c2r[(2 * nyq) * n + j], (j % 2 == 0) ? 1.0 : -1.0, true, "C2R_nyq_re", n, nyq, j);
        }
        std::vector<float> r2c = GenerateDftMatrixR2C(n);
        const int64_t cols = (n / 2 + 1) * 2;
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n / 2 + 1; ++j) {
                double ec = 0.0;
                double es = 0.0;
                const bool exact = QuarterTurn(i * j, n, -1.0, ec, es);
                Expect(r2c[i * cols + 2 * j], ec, exact, "R2C_re", n, i, j);
                Expect(r2c[i * cols + 2 * j + 1], es, exact, "R2C_im", n, i, j);
            }
        }
    }
}

int main() {
    CheckRadix2WMatrix();
    CheckRadix2TMatrix();
    CheckArch32DftMatrices();
    if (failures != 0) {
        std::printf("FAILED count=%d\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
"""


def _extract_fn(path: Path, signature: str, end_marker: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(signature)
    end = text.index(end_marker, start)
    return text[start:end]


def test_arch32_radix2_and_dft_exact_quarter_turn_roots(tmp_path):
    """Verify exact quarter-turn roots across arch32 radix-2 and DFT host builders."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for arch32 quarter-turn root compile test")
    c2c_fn = _extract_fn(
        FFT1D_DFT,
        "static std::vector<float> BuildRotationMatrix(",
        "static std::shared_ptr<const std::vector<float>> GetOrBuildRotationMatrix(",
    )
    c2r_fn = _extract_fn(
        IRFFT1D_DFT,
        "static std::vector<float> GenerateDftMatrixC2R(",
        "// 入口主体按阶段拆分",
    )
    r2c_fn = _extract_fn(
        RFFT1D_DFT,
        "static std::vector<float> GenerateDftMatrixR2C(",
        "// 入口主体按阶段拆分",
    )
    tu = tmp_path / "arch32_roots_check.cpp"
    tu.write_text(STUBS + c2c_fn + c2r_fn + r2c_fn + DRIVER, encoding="utf-8")
    exe = tmp_path / "arch32_roots_check"
    subprocess.run(
        [compiler, "-std=c++17", "-I" + str(COMMON_HOST), str(tu), "-o", str(exe)],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "ALL PASS" in res.stdout
