/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * PACO FFT — An I/O-Efficient Parallel FFT for Heterogeneous Architectures via a Single Global Exchange and
 * Implementation
 *
 * Copyright (c) 2026 Shina Guo <fs20091003@163.com>, Yuan Tang <yuantang@fudan.edu.cn>
 * All rights reserved.
 *
 * This software is dual-licensed:
 *   1) Community license: use, modify, and redistribute freely under the
 *      GNU General Public License v3 or later (GPL-3.0-or-later);
 *   2) Commercial license: for closed-source or commercial use / redistribution,
 *      contact the copyright holder for a separate license.
 * You may choose either. Default terms are GPL-3.0-or-later.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This program is free software: you may redistribute it and/or modify it under
 * the terms of the GPL. It is distributed "as is", without warranty.
 * See COPYING-PACO (full GPL) and LICENSE-PACO (commercial terms) at the repo root.
 * Commercial licensing contact: yuantang@fudan.edu.cn
 */

#ifndef RFFT1_D_R2C_FFT5_COPY_H
#define RFFT1_D_R2C_FFT5_COPY_H

#include <stdint.h>

#include "../rfft1_d_r2c_schedule_common.h"

namespace Rfft1DR2CFft5Kernel {

using namespace::AscendC;

template<typename T>
class CopyCustom {
    TQue<QuePosition::VECIN, 2> inQueueSrc;
    TQue<QuePosition::VECOUT, 2> outQueueDst;
    int elementsPerBlock = 32 / sizeof(T);
    static constexpr int TILE_LENGTH = 8192;
public:
    __aicore__ inline CopyCustom() {}
    __aicore__ inline void Init(TPipe *pipe) {
        elementsPerBlock = 32 / sizeof(T);

        pipe->InitBuffer(inQueueSrc, 2, TILE_LENGTH * sizeof(T));
        pipe->InitBuffer(outQueueDst, 4, TILE_LENGTH * sizeof(T));
    }
    struct RowSwap2TileSpec {
        int64_t srcOffset;
        int64_t dstOffset;
        uint16_t gatherRepeat;
        DataCopyParams copyInParams;
        DataCopyParams copyOutParams;
    };
    __aicore__ inline bool IsValidRowSwap2Args(int m, int n, int batch, int blockNum) const {
        if (m <= 0 || n <= 0 || batch <= 0) {
            return false;
        }
        return blockNum > 0 && n <= TILE_LENGTH / 2;
    }
    __aicore__ inline void TransferRowSwap2Tile(
        GlobalTensor<T> &srcGlobal, GlobalTensor<T> &dstGlobal1, GlobalTensor<T> &dstGlobal2,
        const RowSwap2TileSpec &spec) {
        LocalTensor<T> srcLocal = inQueueSrc.AllocTensor<T>();
        DataCopy(srcLocal, srcGlobal[spec.srcOffset], spec.copyInParams);
        inQueueSrc.EnQue(srcLocal);

        srcLocal = inQueueSrc.DeQue<T>();
        LocalTensor<T> dstLocal = outQueueDst.AllocTensor<T>();
        uint64_t rsvdCnt = 0;
        GatherMask(dstLocal, srcLocal, 1, false, 0, {1, spec.gatherRepeat, 8, 0}, rsvdCnt);
        GatherMask(dstLocal[TILE_LENGTH / 2], srcLocal, 2, false, 0, {1, spec.gatherRepeat, 8, 0}, rsvdCnt);
        inQueueSrc.FreeTensor(srcLocal);
        outQueueDst.EnQue(dstLocal);

        dstLocal = outQueueDst.DeQue<T>();
        DataCopy(dstGlobal1[spec.dstOffset], dstLocal, spec.copyOutParams);
        DataCopy(dstGlobal2[spec.dstOffset], dstLocal[TILE_LENGTH / 2], spec.copyOutParams);
        outQueueDst.FreeTensor(dstLocal);
    }
    __aicore__ inline void RowSwap2(GlobalTensor<T> srcGlobal, GlobalTensor<T> dstGlobal1, GlobalTensor<T> dstGlobal2,
                                    int m, int n, int batch, int srcStride, int dstStride, int64_t srcBatchStride,
                                    int64_t dstBatchStride, int blockIdx, int blockNum) {
        if (!IsValidRowSwap2Args(m, n, batch, blockNum)) {
            return;
        }
        int averageNum = batch * m / blockNum;
        int remainderNum = batch * m % blockNum;
        int startIdx = blockIdx * averageNum + min(blockIdx, remainderNum);
        int calcNum = averageNum + (blockIdx < remainderNum);

        int64_t srcStride64 = static_cast<int64_t>(srcStride) * 2;
        srcBatchStride *= 2;

        int idx = 0;
        for (int i = startIdx / m; idx < calcNum; ++i) {
            for (int j = !idx ? startIdx % m : 0; j < m; ) {
                int compBatch = min(m - j, calcNum - idx);
                compBatch = min(compBatch, TILE_LENGTH / n / 2);
                if (compBatch <= 0) {
                    return;
                }
                RowSwap2TileSpec spec {
                    static_cast<int64_t>(i) * srcBatchStride + static_cast<int64_t>(j) * srcStride64,
                    static_cast<int64_t>(i) * dstBatchStride + static_cast<int64_t>(j) * dstStride,
                    static_cast<uint16_t>((n * 2 * compBatch * sizeof(T) + 255) / 256),
                    {
                        static_cast<uint16_t>(compBatch),
                        static_cast<uint16_t>(n * 2 / elementsPerBlock),
                        static_cast<uint16_t>((srcStride64 - n * 2) / elementsPerBlock),
                        0
                    },
                    {
                        static_cast<uint16_t>(compBatch),
                        static_cast<uint16_t>(n / elementsPerBlock),
                        0,
                        static_cast<uint16_t>((dstStride - n) / elementsPerBlock)
                    }
                };
                TransferRowSwap2Tile(srcGlobal, dstGlobal1, dstGlobal2, spec);
                idx += compBatch;
                j += compBatch;
                if (idx == calcNum) {
                    break;
                }
            }
        }
    }
};

}  // namespace Rfft1DR2CFft5Kernel

#endif  // RFFT1_D_R2C_FFT5_COPY_H
