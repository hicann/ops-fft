/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RFFT1_D_R2C_FFT5_TILING_GUARD_H
#define RFFT1_D_R2C_FFT5_TILING_GUARD_H

#include <stdint.h>

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

namespace Rfft1DR2CFft5Kernel {

constexpr int32_t FFT5_STEP_N = 128;
constexpr int32_t FFT5_MAX_N5 = 64;
constexpr int64_t FFT5_DFT4_UB_LIMIT = 8192;

struct Fft5TilingParams {
    int32_t N;
    int32_t batch;
    int32_t n1;
    int32_t n2;
    int32_t n3;
    int32_t n4;
    int32_t n5;
    int blockNum;
};

__aicore__ inline bool IsValidFft5Tiling(const Fft5TilingParams &p)
{
    if (p.N <= 0 || (p.N & 1) != 0 || p.batch <= 0) {
        return false;
    }
    if (p.blockNum <= 0) {
        return false;
    }
    if (p.n1 <= 0 || p.n2 <= 0 || p.n3 <= 0) {
        return false;
    }
    if (p.n4 <= 0 || p.n5 <= 0 || p.n5 > FFT5_MAX_N5) {
        return false;
    }
    const int64_t n45 = static_cast<int64_t>(p.n4) * p.n5;
    if (n45 > FFT5_DFT4_UB_LIMIT) {
        return false;
    }
    const int64_t row64 = static_cast<int64_t>(p.n1) * p.n2;
    if (row64 < FFT5_STEP_N || row64 > INT32_MAX) {
        return false;
    }
    const int64_t n34 = static_cast<int64_t>(p.n3) * p.n4;
    if (n34 > INT32_MAX) {
        return false;
    }
    const int64_t col64 = n34 * p.n5;
    if (col64 < FFT5_STEP_N || col64 > INT32_MAX) {
        return false;
    }
    const int64_t halfN = static_cast<int64_t>(p.N / 2);
    if (row64 > halfN / col64) {
        return false;
    }
    return row64 * col64 == halfN;
}

}  // namespace Rfft1DR2CFft5Kernel

#endif  // RFFT1_D_R2C_FFT5_TILING_GUARD_H
