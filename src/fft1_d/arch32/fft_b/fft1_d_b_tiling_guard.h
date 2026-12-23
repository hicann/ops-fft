/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT1_D_B_TILING_GUARD_H
#define FFT1_D_B_TILING_GUARD_H

#include <cstdint>

#include "fft1_d_b_tilingdata.h"

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

constexpr int32_t FFT_B_MIN_N = 256;
constexpr int32_t FFT_B_MAX_N = 16384;
constexpr int32_t FFT_B_MERGE_N_8K = 8192;
constexpr int32_t FFT_B_EXPECTED_ITER_COUNT = 2;
constexpr int32_t FFT_B_RADIX_16 = 16;
constexpr int32_t FFT_B_RADIX_32 = 32;
constexpr int32_t FFT_B_RADIX_64 = 64;

__aicore__ inline bool IsSupportedFft1DBRadix(int32_t radix)
{
    return radix == FFT_B_RADIX_16 || radix == FFT_B_RADIX_32 || radix == FFT_B_RADIX_64;
}

/**
 * fft_b 核函数 tiling 入口校验（对齐 InitRadixB 档位表与 CUBE/VEC 内核约束）：
 * - tiling_para 判空；
 * - fft_n 仅放行 [256, 16384] 内的 2 的幂次：既避免 [-255, 255] 下 fft_n/256 == 0，
 *   又避免 fft_n >= 3145984 时 batch_size_bulk = 12288 / (fft_n / 256) == 0 导致
 *   CUBE/VEC 两侧 B_num = batch_size / batch_size_bulk 除零，以及非 2 的幂次/超域输入；
 * - batch_size > 0 且 iter_count == 2（保证两级分解下 AIC/VEC 跨核同步计数配对）；
 * - radix0 = tiling_para[4]、radix1 = tiling_para[5] 仅放行 {16, 32, 64}，且满足：
 *   fft_n ∈ {8192, 16384} 时 radix0 == 64 && radix1 == 64；其余档位 radix0 * radix1 == fft_n，
 *   防止非法/零/负/超界 radix 引起 L1/L0 越界或 step_ppmatmul_0_1 中 batch_num <= 0 死循环。
 * 校验失败由 CUBE/VEC 分支在任何核间同步前对称早退。
 */
__aicore__ inline bool ValidateFft1DBTiling(const __gm__ int32_t *tiling_para)
{
    if (tiling_para == nullptr) {
        return false;
    }
    const int32_t fftN = tiling_para[0];
    const int32_t batchSize = tiling_para[1];
    const int32_t iterCount = tiling_para[3];
    if (fftN < FFT_B_MIN_N || fftN > FFT_B_MAX_N || (fftN & (fftN - 1)) != 0) {
        return false;
    }
    if (batchSize <= 0 || iterCount != FFT_B_EXPECTED_ITER_COUNT) {
        return false;
    }
    const int32_t radix0 = tiling_para[4];
    const int32_t radix1 = tiling_para[5];
    if (!IsSupportedFft1DBRadix(radix0) || !IsSupportedFft1DBRadix(radix1)) {
        return false;
    }
    if (fftN == FFT_B_MERGE_N_8K || fftN == FFT_B_MAX_N) {
        return radix0 == FFT_B_RADIX_64 && radix1 == FFT_B_RADIX_64;
    }
    return radix0 * radix1 == fftN;
}

#endif  // FFT1_D_B_TILING_GUARD_H
