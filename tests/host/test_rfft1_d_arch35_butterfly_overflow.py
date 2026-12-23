#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
# AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
# FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
# for the full text of the License.

"""Host regression tests for arch35 R2C Stockham butterfly and post-process overflow."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_HEADER = REPO_ROOT / "src" / "rfft1_d" / "arch35" / "fft" / "rfft1_d_fft_kernel.h"

STUB_KERNEL_OPERATOR_H = r"""
#pragma once
#include <cstdint>
namespace AscendC {
enum class CacheLine { ENTIRE_DATA_CACHE };
enum class DcciDst { CACHELINE_OUT };
template <typename T> struct GlobalTensor {};
template <typename T, CacheLine, DcciDst>
inline void DataCacheCleanAndInvalid(GlobalTensor<T> &) {}
inline int64_t GetBlockIdx() { return 0; }
inline int64_t GetBlockNum() { return 1; }
}
"""

STUB_SIMT_H = r"""
#pragma once
#include <cstdint>
namespace AscendC {
namespace Simt {
struct Dim3 { uint32_t x; uint32_t y; uint32_t z; };
inline int64_t g_tid = 0;
inline int64_t g_tnum = 1;
template <int Axis> inline int64_t GetThreadIdx() { return g_tid; }
template <int Axis> inline int64_t GetThreadNum() { return g_tnum; }
template <auto Fn, typename... Args>
inline void VF_CALL(Dim3, Args... args) {
    g_tid = 0;
    g_tnum = 1;
    Fn(args...);
}
}
}
"""

HARNESS_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define __NPU_ARCH__ 3510
#define __simt_callee__
#define __simt_vf__
#define LAUNCH_BOUND(x)
#define __aicore__
#define __global__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(x)
#define KERNEL_TYPE_AIV_ONLY 0

#include "rfft1_d_fft_kernel.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

bool Near(float actual, double expected, double relTol)
{
    if (!std::isfinite(actual)) {
        return false;
    }
    double diff = std::fabs(static_cast<double>(actual) - expected);
    double scale = std::fmax(1.0, std::fabs(expected));
    return diff <= relTol * scale;
}

void Check(bool cond, const char *msg)
{
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void TestRadix5CancellingPartialSum()
{
    constexpr int32_t radix = 5;
    constexpr int64_t m = 1;
    std::vector<float> input = {
        2.0e38f, 0.0f,
        2.0e38f, 0.0f,
        -2.0e38f, 0.0f,
        -2.0e38f, 0.0f,
        1.0e37f, 0.0f,
    };
    std::vector<float> dft(2 * radix * radix, 0.0f);
    for (int u = 0; u < radix; ++u) {
        for (int v = 0; v < radix; ++v) {
            double ang = -2.0 * kPi * static_cast<double>(u * v) / static_cast<double>(radix);
            dft[(2 * u) * radix + v] = static_cast<float>(std::cos(ang));
            dft[(2 * u + 1) * radix + v] = static_cast<float>(std::sin(ang));
        }
    }
    std::vector<float> output(2 * radix * m, 0.0f);
    FftR2CStockhamForwardStage(input.data(), output.data(), dft.data(), nullptr, radix, m, 1, 0, 1);
    Check(Near(output[0], 1.0e37, 1e-4), "radix-5 u=0 real should survive cancelling partial sum");
    Check(std::isfinite(output[1]) && std::fabs(output[1]) <= 1e33f, "radix-5 u=0 imag finite");
}

void TestRadix7CancellingWithTwiddle()
{
    constexpr int32_t radix = 7;
    constexpr int64_t m = 1;
    std::vector<float> input = {
        2.0e38f, 2.0e38f,
        2.0e38f, 2.0e38f,
        -2.0e38f, -2.0e38f,
        -2.0e38f, -2.0e38f,
        1.5e38f, -1.5e38f,
        -1.5e38f, 1.5e38f,
        1.0e38f, 0.0f,
    };
    std::vector<float> dft(2 * radix * radix, 0.0f);
    for (int u = 0; u < radix; ++u) {
        for (int v = 0; v < radix; ++v) {
            double ang = -2.0 * kPi * static_cast<double>(u * v) / static_cast<double>(radix);
            dft[(2 * u) * radix + v] = static_cast<float>(std::cos(ang));
            dft[(2 * u + 1) * radix + v] = static_cast<float>(std::sin(ang));
        }
    }
    const float c = static_cast<float>(std::cos(-kPi / 4.0));
    const float s = static_cast<float>(std::sin(-kPi / 4.0));
    std::vector<float> tw(2 * radix * m, 0.0f);
    for (int u = 0; u < radix; ++u) {
        tw[(2 * u) * m] = c;
        tw[(2 * u + 1) * m] = s;
    }
    std::vector<float> output(2 * radix * m, 0.0f);
    FftR2CStockhamForwardStage(input.data(), output.data(), dft.data(), tw.data(), radix, m, 1, 0, 2);
    double expRe = 1.0e38 * static_cast<double>(c);
    double expIm = 1.0e38 * static_cast<double>(s);
    Check(Near(output[0], expRe, 1e-4), "radix-7 u=0 rotated real");
    Check(Near(output[1], expIm, 1e-4), "radix-7 u=0 rotated imag");
}

void TestSubnormalFastPathAndGenuineOverflow()
{
    constexpr int32_t radix = 2;
    constexpr int64_t m = 1;
    std::vector<float> dft = {1.0f, 1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f};
    const float tiny = 1.0e-40f;
    std::vector<float> subIn = {tiny, 0.0f, 0.0f, 0.0f};
    std::vector<float> subOut(4, 0.0f);
    FftR2CStockhamForwardStage(subIn.data(), subOut.data(), dft.data(), nullptr, radix, m, 1, 0, 1);
    Check(subOut[0] == tiny && subOut[2] == tiny, "subnormal fast path must remain exact");

    std::vector<float> ovIn = {2.5e38f, 0.0f, 2.5e38f, 0.0f};
    std::vector<float> ovOut(4, 0.0f);
    FftR2CStockhamForwardStage(ovIn.data(), ovOut.data(), dft.data(), nullptr, radix, m, 1, 0, 1);
    Check(std::isinf(ovOut[0]) && ovOut[0] > 0.0f, "true overflow stays +Inf");
    Check(ovOut[2] == 0.0f, "cancelling diff stays 0");

    std::vector<float> nanIn = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f, 0.0f};
    std::vector<float> nanOut(4, 0.0f);
    FftR2CStockhamForwardStage(nanIn.data(), nanOut.data(), dft.data(), nullptr, radix, m, 1, 0, 1);
    Check(std::isnan(nanOut[0]), "NaN propagates");
}

void TestPostProcessCancellingComplexMulOverflow()
{
    constexpr int64_t fftN = 8;
    constexpr int64_t nHalf = fftN / 2;
    constexpr int64_t dLen = nHalf + 1;
    std::vector<float> ws(2 * nHalf, 0.0f);
    // k = 1: zk = (-3.4e38, +3.4e38), z_{N/2-1} = (+1.8e38, +1.8e38) => znk = (+1.8e38, -1.8e38).
    // X_e = (-0.8e38, +0.8e38), X_o = (+2.6e38, +2.6e38).
    // wk = (cos(-pi/4), sin(-pi/4)) => unscaled wk*X_o real = +3.677e38 > FLT_MAX,
    // while exact X_e_Re + Re(wk*X_o) = +2.877e38 is finite.
    ws[1 * 2] = -3.4e38f;
    ws[1 * 2 + 1] = 3.4e38f;
    ws[3 * 2] = 1.8e38f;
    ws[3 * 2 + 1] = 1.8e38f;

    std::vector<float> twPost(2 * dLen, 0.0f);
    for (int64_t k = 0; k < dLen; ++k) {
        double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(fftN);
        twPost[2 * k] = static_cast<float>(std::cos(ang));
        twPost[2 * k + 1] = static_cast<float>(std::sin(ang));
    }

    std::vector<float> out(2 * dLen, 0.0f);
    FftR2CPostProcess(ws.data(), twPost.data(), out.data(), 1, fftN, 0);

    const double wkRe = std::cos(-kPi / 4.0);
    const double wkIm = std::sin(-kPi / 4.0);
    const double expRe = -0.8e38 + (wkRe * 2.6e38 - wkIm * 2.6e38);
    const double expIm = 0.8e38 + (wkRe * 2.6e38 + wkIm * 2.6e38);
    Check(Near(out[1 * 2], expRe, 1e-4), "post-process k=1 real should remain finite after cancellation");
    Check(Near(out[1 * 2 + 1], expIm, 1e-4), "post-process k=1 imag should match analytical value");
}

}  // namespace

int main()
{
    TestRadix5CancellingPartialSum();
    TestRadix7CancellingWithTwiddle();
    TestSubnormalFastPathAndGenuineOverflow();
    TestPostProcessCancellingComplexMulOverflow();
    return 0;
}
"""


class Rfft1dArch35ButterflyOverflowTest(unittest.TestCase):
    def test_butterfly_and_postprocess_overflow_o0(self):
        self._run_harness(["-O0"])

    def test_butterfly_and_postprocess_overflow_o2(self):
        self._run_harness(["-O2"])

    def _run_harness(self, extra_flags):
        cxx = shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(cxx, "C++17 host compiler (g++/clang++) is required")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "simt_api").mkdir()
            (tmp_path / "kernel_operator.h").write_text(STUB_KERNEL_OPERATOR_H, encoding="utf-8")
            (tmp_path / "simt_api" / "asc_simt.h").write_text(STUB_SIMT_H, encoding="utf-8")
            src = tmp_path / "harness.cpp"
            exe = tmp_path / "harness"
            src.write_text(HARNESS_CPP, encoding="utf-8")
            cmd = [
                cxx,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Werror",
                *extra_flags,
                f"-I{tmp_path}",
                f"-I{KERNEL_HEADER.parent}",
                str(src),
                "-o",
                str(exe),
            ]
            build = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(build.returncode, 0, msg=build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, msg=run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
