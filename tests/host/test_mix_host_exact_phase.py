# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host contract test for the mix host W/twiddle matrix generators
(GenWMatrixForMultiLen / GenTwMatrix in fft_common_core.h, issue #964):
at half-period / quarter-period phases the stored values must be exact
0 / +-1 (RealFftRoot semantics) instead of the ~1e-16 residue left by raw
cos/sin. Layouts are replicated per getTile so every slot is checked;
each turn-bearing section additionally asserts at least one non-zero
turn phase was exercised (twiddle {4,6}/24, last-stage branch 1 {3,4}/12
and {4,3}/12, non-last {4,3}/12, last-stage branch 2 {2,72}/144).
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB_HEADERS = {
    "platform/platform_info.h": "#pragma once\n",
    "tiling/platform/platform_ascendc.h": "#pragma once\n",
    "log/log.h": "#pragma once\n",
    "kernel_operator.h": "#pragma once\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
    "lib/matrix/matmul/matmul.h": "#pragma once\n",
    "lib/matmul_intf.h": "#pragma once\n",
    "acl/acl.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "using aclError = int;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "inline aclError aclrtFree(void*) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtFreeHost(void*) { return ACL_SUCCESS; }\n"
        "constexpr int ACL_RT_THREAD_LEVEL = 0;\n"
        "inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) { return ACL_SUCCESS; }\n"
        "constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;\n"
    ),
}

TEST_DRIVER = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "fft_common_core.h"

static int failures = 0;
static int turnChecked = 0;

// Independent reference for the fallback region: reduced phase then plain
// cos/sin (the old raw-cos/sin generator semantics).
static void RefCosSin(long long ij, long long period, double& c, double& s)
{
    long long phase = ij % period;
    if (phase < 0) {
        phase += period;
    }
    const double angle = -K_2PI * static_cast<double>(phase) / static_cast<double>(period);
    c = std::cos(angle);
    s = std::sin(angle);
}

// RealFftRoot contract values (exact 0/+-1 at turn slots); the turn-slot
// contract itself is regression-tested in test_real_fft_root_phase.py.
static void ContractReIm(long long ij, long long period, float& re, float& im)
{
    RealFftRoot(ij, period, -1.0, re, im);
}

static bool IsTurnPhase(long long phase, long long period)
{
    return (phase == 0) || (period % 2 == 0 && phase == period / 2) ||
           (period % 4 == 0 && (phase == period / 4 || phase == period / 4 * 3));
}

// exact=true forces bit-equality against the RealFftRoot contract value.
static void ExpectSlot(const char* what, long long i, long long j, float got,
                       double exp, bool exact)
{
    bool ok = exact ? (got == static_cast<float>(exp))
                    : (std::fabs(static_cast<double>(got) - exp) <= 1e-6);
    if (!ok) {
        if (failures < 10) {
            std::printf("MISMATCH %s i=%lld j=%lld got=%.9g exp=%.9g exact=%d\n",
                        what, i, j, static_cast<double>(got), exp, exact ? 1 : 0);
        }
        failures++;
    }
}

// Check the four generator slots of one (i, j): real, imag (scaled by
// sinSign), cross imag (-sinSign*imag) and cross real.
static void CheckQuad(const char* what, long long i, long long j, const float* reSlot,
                      const float* imSlot, const float* xImSlot, const float* xReSlot,
                      long long ij, long long period, double sinSign)
{
    long long phase = ij % period;
    if (phase < 0) {
        phase += period;
    }
    float er = 0.0f;
    float ei = 0.0f;
    ContractReIm(ij, period, er, ei);
    if (IsTurnPhase(phase, period)) {
        if (phase != 0) {
            turnChecked++;
        }
        ExpectSlot(what, i, j, *reSlot, er, true);
        ExpectSlot(what, i, j, *imSlot, sinSign * ei, true);
        if (xImSlot != nullptr) {
            ExpectSlot(what, i, j, *xImSlot, -sinSign * ei, true);
        }
        if (xReSlot != nullptr) {
            ExpectSlot(what, i, j, *xReSlot, er, true);
        }
        return;
    }
    double c = 0.0;
    double s = 0.0;
    RefCosSin(ij, period, c, s);
    ExpectSlot(what, i, j, *reSlot, c, false);
    ExpectSlot(what, i, j, *imSlot, sinSign * s, false);
    if (xImSlot != nullptr) {
        ExpectSlot(what, i, j, *xImSlot, -sinSign * s, false);
    }
    if (xReSlot != nullptr) {
        ExpectSlot(what, i, j, *xReSlot, c, false);
    }
}

static void ExpectTurnCoverage(const char* what, int before)
{
    if (turnChecked == before) {
        std::printf("NO NONZERO TURN SLOT CHECKED for %s\n", what);
        failures++;
    }
}

int main()
{
    // 1) Twiddle matrix, fftN = 24, radix {4, 5 -> 6}: stage 0 (n1=4, n2=6),
    //    period 24; i*j reaches 6 (quarter) and 12 (half) so the exact
    //    contract is exercised on non-zero turn phases.
    {
        const std::vector<int64_t> radixVec = {4, 6};
        const int64_t fftN = 24;
        const int64_t twLen = GetTwMatrixLen(fftN, radixVec);
        std::vector<float> host(twLen, 0.0f);
        GenTwMatrix(fftN, radixVec, host.data());
        int32_t tM0, tN0, tK0;
        getTile(4, 6, 0, 2, tM0, tN0, tK0);
        const int before = turnChecked;
        for (int64_t i = 0; i < 4; i++) {
            for (int64_t j = 0; j < 6; j++) {
                const int64_t reIdx = i * 2 * tN0 + (j / tN0) * 2 * 4 * tN0 + (j % tN0);
                const int64_t imIdx = i * 2 * tN0 + tN0 + (j / tN0) * 2 * 4 * tN0 + (j % tN0);
                CheckQuad("tw", i, j, &host[reIdx], &host[imIdx], nullptr, nullptr,
                          i * j, 4 * 6, 1.0);
            }
        }
        ExpectTurnCoverage("tw", before);
    }

    // 2) W matrix, fftN = 12, radix {3, 4}: stage 0 (n1=3 non-last layout,
    //    odd radix -> fallback region) and stage 1 (n1=4 last stage compact
    //    branch 1: batchLen>1, n1<=AUXILSIZE, n0<=8; period 4 all turns).
    for (int forwardIdx = 0; forwardIdx < 2; forwardIdx++) {
        const double sinSign = forwardIdx == 0 ? -1.0 : 1.0;
        const std::vector<int64_t> radixVec = {3, 4};
        const int64_t fftN = 12;
        const int64_t wLen = GetTwiddleMatrixLen(fftN, radixVec);
        std::vector<float> host(wLen, 0.0f);
        GenWMatrixForMultiLen(2, const_cast<int64_t*>(radixVec.data()), fftN, host.data(), forwardIdx == 0);
        // Stage 0: n1=3, n2=4, non-last layout with lda = ROUND_UP(2*3, tM0).
        // Stage 1 base = stage-0 advance ROUND_UP(2*n1_s0, tM0_s0) *
        // ROUND_UP(2*n1_s0, tK0_s0) (generator consumes per-stage blocks).
        int32_t s0M0 = 0, s0N0 = 0, s0K0 = 0;
        {
            int32_t tM0, tN0, tK0;
            getTile(3, 4, 0, 2, tM0, tN0, tK0);
            s0M0 = tM0;
            s0K0 = tK0;
            const int64_t lda = ROUND_UP(TWO_MUL * 3, tM0);
            for (int64_t i = 0; i < 3; i++) {
                for (int64_t j = 0; j < 3; j++) {
                    CheckQuad("w-s0", i, j, &host[i * TWO_MUL * lda + j],
                              &host[i * TWO_MUL * lda + 3 + j],
                              &host[i * TWO_MUL * lda + lda + j],
                              &host[i * TWO_MUL * lda + lda + 3 + j],
                              i * j, 3, sinSign);
                }
            }
        }
        // Stage 1: n1=4, n0=3, last-stage compact branch 1 layout.
        {
            int32_t tM0, tN0, tK0;
            getTile(4, 3, 1, 2, tM0, tN0, tK0);
            const int64_t batchLen = L0AB_BUF * 2 / (tK0 * tN0);
            if (!(batchLen > 1 && 4 <= AUXILSIZE && 3 <= 8)) {
                std::printf("BRANCH1 precondition violated batchLen=%lld\n", (long long)batchLen);
                return 1;
            }
            const int64_t lda = TWO_MUL * ROUND_UP(4, ROUND_16);
            const int64_t base = ROUND_UP(TWO_MUL * 3, s0M0) * ROUND_UP(TWO_MUL * 3, s0K0);
            const int before = turnChecked;
            for (int64_t i = 0; i < 4; i++) {
                for (int64_t j = 0; j < 4; j++) {
                    CheckQuad("w-s1", i, j, &host[base + i * lda + j],
                              &host[base + i * lda + ROUND_UP(4, ROUND_16) + j],
                              &host[base + 4 * lda + i * lda + j],
                              &host[base + 4 * lda + i * lda + ROUND_UP(4, ROUND_16) + j],
                              i * j, 4, sinSign);
                }
            }
            ExpectTurnCoverage("w-s1", before);
        }
    }

    // 3) W matrix, fftN = 12, radix {4, 3}: stage 0 non-last layout with
    //    radix 4 - every phase a turn slot, exact contract there too.
    {
        const std::vector<int64_t> radixVec = {4, 3};
        const int64_t fftN = 12;
        const int64_t wLen = GetTwiddleMatrixLen(fftN, radixVec);
        std::vector<float> host(wLen, 0.0f);
        GenWMatrixForwardForMultiLen(2, const_cast<int64_t*>(radixVec.data()), fftN, host.data());
        int32_t tM0, tN0, tK0;
        getTile(4, 3, 0, 2, tM0, tN0, tK0);
        const int64_t lda = ROUND_UP(TWO_MUL * 4, tM0);
        const int before = turnChecked;
        for (int64_t i = 0; i < 4; i++) {
            for (int64_t j = 0; j < 4; j++) {
                CheckQuad("w4-s0", i, j, &host[i * TWO_MUL * lda + j],
                          &host[i * TWO_MUL * lda + 4 + j],
                          &host[i * TWO_MUL * lda + lda + j],
                          &host[i * TWO_MUL * lda + lda + 4 + j],
                          i * j, 4, -1.0);
            }
        }
        ExpectTurnCoverage("w4-s0", before);
    }

    // 4) W matrix, fftN = 144, radix {2, 72}: last stage n1=72 > AUXILSIZE
    //    forces the tiled branch-2 layout (L0AB_BUF/(tK0*tN0) >= 1), period 72
    //    with i*j reaching 18 (quarter), 36 (half) and 54 (3/4 turn) so the
    //    exact contract is exercised on non-zero turns in branch 2 too.
    {
        const std::vector<int64_t> radixVec = {2, 72};
        const int64_t fftN = 144;
        const int64_t wLen = GetTwiddleMatrixLen(fftN, radixVec);
        std::vector<float> host(wLen, 0.0f);
        GenWMatrixForwardForMultiLen(2, const_cast<int64_t*>(radixVec.data()), fftN, host.data());
        // Stage 0 (n1=2, n2=72) advance fixes the stage-1 base offset.
        int32_t s0M0, s0N0, s0K0;
        getTile(2, 72, 0, 2, s0M0, s0N0, s0K0);
        const int64_t base = ROUND_UP(TWO_MUL * 2, s0M0) * ROUND_UP(TWO_MUL * 2, s0K0);
        int32_t tM0, tN0, tK0;
        getTile(72, 2, 1, 2, tM0, tN0, tK0);
        const int64_t batchLen = L0AB_BUF * 2 / (tK0 * tN0);
        if (!(L0AB_BUF / (tK0 * tN0) >= 1 && 72 > AUXILSIZE && batchLen > 1)) {
            std::printf("BRANCH2 precondition violated batchLen=%lld tK0=%d tN0=%d\n",
                        (long long)batchLen, tK0, tN0);
            return 1;
        }
        const int64_t lda = TWO_MUL * ROUND_UP(72, ROUND_16);
        const int64_t n1Loop = (TWO_MUL * 72 + tM0 - 1) / tM0;
        const int64_t rePad = ROUND_UP(72, ROUND_16);
        const int before = turnChecked;
        for (int64_t i = 0; i < 72; i++) {
            const int64_t n1Idx = i / (tM0 / 2);
            const int64_t n1In = i % (tM0 / 2);
            const int64_t n1Act = (n1Idx == n1Loop - 1) ? (TWO_MUL * 72 - n1Idx * tM0) : tM0;
            for (int64_t j = 0; j < 72; j++) {
                CheckQuad("w72-s1", i, j,
                          &host[base + n1Idx * tM0 * lda + n1In * lda + j],
                          &host[base + n1Idx * tM0 * lda + n1In * lda + rePad + j],
                          &host[base + n1Idx * tM0 * lda + n1In * lda + (n1Act / 2) * lda + j],
                          &host[base + n1Idx * tM0 * lda + n1In * lda + (n1Act / 2) * lda + rePad + j],
                          i * j, 72, -1.0);
            }
        }
        ExpectTurnCoverage("w72-s1", before);
    }

    if (failures != 0) {
        std::printf("FAILED cases=%d\n", failures);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
'''


def test_mix_host_w_twiddle_exact_phase(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required to execute the C++ host mix matrix test")
    for rel_path, content in STUB_HEADERS.items():
        header = tmp_path / rel_path
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(content, encoding="utf-8")
    source = tmp_path / "test_mix_host_exact_phase.cpp"
    source.write_text(TEST_DRIVER, encoding="utf-8")
    executable = tmp_path / "test_mix_host_exact_phase"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{tmp_path}",
            f"-I{ROOT / 'src/common/host'}",
            f"-I{ROOT / 'src/common/tiling'}",
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(executable)], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
