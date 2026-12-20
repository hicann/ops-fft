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

#include "fft1_d_b_tilingdata.h"

#ifndef __aicore__
#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

/**
 * fft_b 核函数 tiling 入口校验（issue #849，对齐 #841 ValidateFft1DNTiling 口径）：
 * - fft_n <= 0 或 fft_n / 256 == 0（即 [-255, 255] 全域）直接拒绝，兜底值 128 会
 *   自引入 batch_size_bulk = FFT_B_BULK_SUBBLOCK_BUDGET / (fft_n / 256) 的除零；
 * - iter_count != 2 直接拒绝（issue #902）：AIC/VEC 跨核同步协议仅对两级分解平衡，
 *   CUBE 侧每组循环对 flag 0 做 iter_count 次 WaitFlagDev，VEC 侧每组仅 2 次
 *   FftsCrossCoreSync，iter_count >= 3 时第 3 次 Wait 无配对 Set 将永久死等
 *   （内核计算分支亦仅覆盖 it==0 与 it==1 且 iter_count==2 两档）；仅放行
 *   iter_count == 2 同时消除原上界放行域内 tiling_para[4 + it] 越界读穿
 *   tiling GM 缓冲的隐患（host 正常路径 InitRadixB 恒产出两级分解）；
 * - batch_size <= 0：batch 分桶 B_num = batch_size / batch_size_bulk 与
 *   batchRemain 的语义非法，沿用 #849 口径直接拒绝。
 * 校验失败由 CUBE/VEC 分支在任何核间同步前对称早退。
 */
__aicore__ inline bool ValidateFft1DBTiling(const __gm__ int32_t *tiling_para)
{
    const int32_t fftN = tiling_para[0];
    const int32_t batchSize = tiling_para[1];
    const int32_t iterCount = tiling_para[3];
    if (fftN <= 0 || fftN / 256 == 0 || batchSize <= 0 || iterCount != 2) {
        return false;
    }
    return true;
}

#endif  // FFT1_D_B_TILING_GUARD_H
