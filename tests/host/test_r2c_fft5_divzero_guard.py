# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression tests: r2c fft5 kernel div-by-zero and invalid factor guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_HDR = (
    ROOT / "src" / "rfft1_d" / "arch32" / "r2c_fft5" / "rfft1_d_r2c_fft5_kernel.h"
)

STUB_COMMON_HDR = r"""
#pragma once
#include <algorithm>
#include <cstdint>

#define __gm__
#define __global__
#define __aicore__
#define __restrict__
#define KERNEL_TASK_TYPE_DEFAULT(x) (void)(x)
#define KERNEL_TYPE_MIX_AIC_1_2 0
#define PIPE_MTE3 0
#define PIPE_FIX 0

inline int g_block_num = 1;
inline int g_block_idx = 0;
inline int g_row_swap_calls = 0;
inline int g_last_l2_step = 0;
inline int g_copy_in_calls = 0;
inline int g_dft_process_calls = 0;
inline int g_init_twiddle_calls = 0;

inline int GetBlockNum() { return g_block_num; }
inline int GetBlockIdx() { return g_block_idx; }
inline int min(int a, int b) { return a < b ? a : b; }
inline void CrossCoreWaitFlag(int) {}
template<int A, int B>
inline void CrossCoreSetFlag(int) {}

namespace AscendC {

template<typename T>
struct GlobalTensor {
    uint64_t offset{0};
    GlobalTensor<T> operator[](uint64_t off) const { return GlobalTensor<T>{offset + off}; }
};

struct TPipe {
    template<typename T>
    void InitBuffer(T&, int, int) {}
    void Reset() {}
};

template<typename T>
struct LocalTensor {
    LocalTensor<T> operator[](int) const { return {}; }
};

enum class QuePosition { VECIN, VECOUT };
template<QuePosition P, int D>
struct TQue {
    template<typename T>
    LocalTensor<T> AllocTensor() { return {}; }
    template<typename T>
    void EnQue(LocalTensor<T>) {}
    template<typename T>
    LocalTensor<T> DeQue() { return {}; }
    template<typename T>
    void FreeTensor(LocalTensor<T>) {}
};

struct DataCopyParams {
    uint16_t blockCount;
    uint16_t blockLen;
    uint16_t srcStride;
    uint16_t dstStride;
};

struct GatherMaskParams {
    uint8_t repeatTimes;
    uint16_t srcRepStride;
    uint8_t src0BlockStride;
    uint8_t dstBlockStride;
};

template<typename T>
inline void DataCopy(LocalTensor<T>, GlobalTensor<T>, DataCopyParams) {}
template<typename T>
inline void DataCopy(GlobalTensor<T>, LocalTensor<T>, DataCopyParams) {}
template<typename T>
inline void GatherMask(LocalTensor<T>, LocalTensor<T>, int, bool, int, GatherMaskParams, uint64_t&) {}

}  // namespace AscendC

namespace Rfft1DR2CCommonKernel {

inline int g_tiling_N = 0;
inline int g_tiling_batch = 0;
inline int g_tiling_n1 = 0;
inline int g_tiling_n2 = 0;
inline int g_tiling_n3 = 0;
inline int g_tiling_n4 = 0;
inline int g_tiling_n5 = 0;

template<int K>
struct KernelTiling {
    int32_t N;
    int32_t batch;
    int32_t n1;
    int32_t n2;
    int32_t n3;
    int32_t n4;
    int32_t n5;
    explicit KernelTiling(uint8_t*)
        : N(g_tiling_N), batch(g_tiling_batch),
          n1(g_tiling_n1), n2(g_tiling_n2), n3(g_tiling_n3), n4(g_tiling_n4), n5(g_tiling_n5) {}
};

template<typename T>
inline AscendC::GlobalTensor<T> BindGlobal(uint8_t*) { return {}; }

template<typename T>
struct CMatmulCustom {
    void Init(AscendC::TPipe*) {}
    void CopyInAReside(AscendC::GlobalTensor<T>, int, int) { ++g_copy_in_calls; }
    void FreeAReside() {}
    void SetFMatrix(int, int) {}
    void SetMatrix(AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   int, int, int) {}
    void SetMatrix(AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   int, int, int, int, int) {}
    void SetMatrix(AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>,
                   int, int, int, int, int) {}
    void Process(int, int, int, int, int, int) { ++g_dft_process_calls; }
    void Process(int, int, int, int, int, int, int) { ++g_dft_process_calls; }
    void ProcessWithTranspose2(int, int, int, int, int, int, int) { ++g_dft_process_calls; }
};

template<typename T, bool B>
struct RecurrenceTwiddleMul {
    void Init(AscendC::TPipe*) {}
    void SetMatrix(AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>) {}
    void Process(int, int, int, int, int, int) {}
};

template<typename T>
struct UnpackCustom {
    void Init(AscendC::TPipe*) {}
    void LoadGather(AscendC::GlobalTensor<uint32_t>) {}
    void LoadTwiddle(AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                     AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>, int) {}
    void SetMatrix(AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>,
                   AscendC::GlobalTensor<T>, AscendC::GlobalTensor<T>) {}
    void UnPack(uint64_t, int, int) {}
    void FreeGather() {}
    void FreeTwiddle() {}
};

struct Dft2Layout5 {
    AscendC::GlobalTensor<float> a;
    AscendC::GlobalTensor<float> b;
    uint64_t row64;
    uint64_t col64;
    uint64_t halfN;
    int n1;
    int col;
};

struct Dft2Schedule {
    int n1, n2, l2Step, stepN, blockNum, blockIdx;
};

template<typename T>
inline void ProcessDft2Tiles(CMatmulCustom<T>&, AscendC::GlobalTensor<T>, Dft2Schedule, Dft2Layout5) {}

}  // namespace Rfft1DR2CCommonKernel
"""

TEST_DRIVER = r"""
#define __DAV_C220_VEC__
#define __DAV_C220_CUBE__
#include <cassert>
#include <cstdint>
#include "rfft1_d_r2c_fft5_kernel.h"

int main() {
    using namespace AscendC;
    using namespace Rfft1DR2CFft5Kernel;
    GlobalTensor<float> x{}, w{}, w2{}, tw{};
    CopyCustom<float> opCopy;
    CMatmulCustom<float> opmm;

    // 1. CopyFft5Input: col < 128 must not divide by zero on row / stepN / l2Step
    g_row_swap_calls = 0;
    CopyFft5Input(64, 16, 16, x, 0, 1024, w2, opCopy, 512, 0, 1);

    // 2. CopyFft5Input: row64 > 32768 makes (4194304ULL / row64 / 128) == 0
    //    must clamp l2Step to 1 instead of dividing by zero / looping forever
    CopyFft5Input(256, 65536, 65536, x, 0, 16777216ULL, w2, opCopy, 8388608ULL, 0, 1);

    // 3. CopyFft5Input: row64 == 0 must return safely
    CopyFft5Input(256, 0, 0, x, 0, 1024, w2, opCopy, 512, 0, 1);

    // 4. ComputeFft5Dft3: n5 == 0, n5 > 128, n5 < 0, n4 <= 0, blockNum <= 0, l2Step <= 0
    g_copy_in_calls = 0;
    g_dft_process_calls = 0;
    ComputeFft5Dft3(x, 0, 1, 128, 256, 0, 1024, 0, 4, 1, 0, opmm, tw, 4, 512);
    ComputeFft5Dft3(x, 0, 1, 128, 256, 0, 1024, 129, 4, 1, 0, opmm, tw, 4, 512);
    ComputeFft5Dft3(x, 0, 1, 128, 256, 0, 1024, -1, 4, 1, 0, opmm, tw, 4, 512);
    ComputeFft5Dft3(x, 0, 1, 128, 256, 0, 1024, 4, 0, 1, 0, opmm, tw, 4, 512);
    ComputeFft5Dft3(x, 0, 1, 128, 256, 0, 1024, 4, 4, 0, 0, opmm, tw, 4, 512);
    ComputeFft5Dft3(x, 0, 0, 128, 256, 0, 1024, 4, 4, 1, 0, opmm, tw, 4, 512);
    assert(g_copy_in_calls == 0);
    assert(g_dft_process_calls == 0);

    // 5. ComputeFft5Dft4: n5 == 0, n5 > 128, n4 <= 0, n4 * n5 > 8192, stepN <= 0, blockNum <= 0, l2Step <= 0
    ComputeFft5Dft4(tw, 4, w, 0, 128, 256, x, 1, 0, 1024, 0, 1, 0, opmm, 4, 512);
    ComputeFft5Dft4(tw, 4, w, 0, 128, 256, x, 1, 0, 1024, 129, 1, 0, opmm, 4, 512);
    ComputeFft5Dft4(tw, 4, w, 0, 128, 256, x, 1, 0, 1024, 4, 1, 0, opmm, 0, 512);
    ComputeFft5Dft4(tw, 4, w, 0, 128, 256, x, 1, 0, 1024, 33, 1, 0, opmm, 256, 512);
    ComputeFft5Dft4(tw, 4, w, 0, 0, 256, x, 1, 0, 1024, 4, 1, 0, opmm, 4, 512);
    ComputeFft5Dft4(tw, 4, w, 0, 128, 256, x, 1, 0, 1024, 4, 0, 0, opmm, 4, 512);
    ComputeFft5Dft4(tw, 4, w, 0, 128, 256, x, 0, 0, 1024, 4, 1, 0, opmm, 4, 512);
    assert(g_copy_in_calls == 0);
    assert(g_dft_process_calls == 0);

    // 6. ComputeFft5Dft5: n5 == 0, n5 == 65, n5 == 128, n5 > 128, n4 <= 0, stepN <= 0, blockNum <= 0
    ComputeFft5Dft5(tw, 4, 4, w2, 0, 128, w, 256, 0, 1, 0, opmm, 16, 512, 4, 4);
    ComputeFft5Dft5(tw, 4, 4, w2, 0, 128, w, 256, 65, 1, 0, opmm, 16, 512, 4, 4);
    ComputeFft5Dft5(tw, 4, 4, w2, 0, 128, w, 256, 128, 1, 0, opmm, 16, 512, 4, 4);
    ComputeFft5Dft5(tw, 4, 4, w2, 0, 128, w, 256, 129, 1, 0, opmm, 16, 512, 4, 4);
    ComputeFft5Dft5(tw, 4, 0, w2, 0, 128, w, 256, 4, 1, 0, opmm, 16, 512, 4, 4);
    ComputeFft5Dft5(tw, 4, 4, w2, 0, 0, w, 256, 4, 1, 0, opmm, 16, 512, 4, 4);
    ComputeFft5Dft5(tw, 4, 4, w2, 0, 128, w, 256, 4, 0, 0, opmm, 16, 512, 4, 4);
    assert(g_dft_process_calls == 0);

    // 7. ComputeFft5FirstStages: row64 == 0 and row64 > 32768
    ComputeFft5FirstStages(256, 0, opmm, tw, 4, w2, 4, 1, 0, 512, w, 256);

    // 8. fft5_r2c entry rejects invalid factors, n5 > 64, n4 * n5 > 8192, and blockNum <= 0
    auto set_tiling = [](int N, int b, int n1, int n2, int n3, int n4, int n5, int bn) {
        Rfft1DR2CCommonKernel::g_tiling_N = N;
        Rfft1DR2CCommonKernel::g_tiling_batch = b;
        Rfft1DR2CCommonKernel::g_tiling_n1 = n1;
        Rfft1DR2CCommonKernel::g_tiling_n2 = n2;
        Rfft1DR2CCommonKernel::g_tiling_n3 = n3;
        Rfft1DR2CCommonKernel::g_tiling_n4 = n4;
        Rfft1DR2CCommonKernel::g_tiling_n5 = n5;
        g_block_num = bn;
    };

    const int bad_cases[][8] = {
        {1024, 1, 0, 4, 4, 4, 4, 1},
        {1024, 1, 4, 0, 4, 4, 4, 1},
        {1024, 1, 4, 4, 0, 4, 4, 1},
        {1024, 1, 4, 4, 4, 0, 4, 1},
        {1024, 1, 4, 4, 4, 4, 0, 1},
        {1024, 1, 4, 4, 4, 4, -2, 1},
        {1024, 1, 4, 4, 4, 4, 65, 1},
        {1024, 1, 4, 4, 4, 4, 128, 1},
        {1024, 1, 4, 4, 4, 4, 129, 1},
        {1024, 1, 4, 4, 4, 256, 33, 1},
        {1024, 1, 4, 4, 4, 4, 4, 0},
        {1024, 1, 4, 4, 4, 4, 4, -1},
    };
    for (const auto& c : bad_cases) {
        set_tiling(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
        g_copy_in_calls = 0;
        g_dft_process_calls = 0;
        fft5_r2c(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        assert(g_copy_in_calls == 0);
        assert(g_dft_process_calls == 0);
    }

    // 9. Valid DFT3 call still executes normally
    ComputeFft5Dft3(x, 0, 1, 128, 256, 0, 1024, 4, 4, 1, 0, opmm, tw, 4, 512);
    assert(g_copy_in_calls == 1);
    assert(g_dft_process_calls > 0);
    return 0;
}
"""


def test_r2c_fft5_source_guards():
    """Verify source-level guards in rfft1_d_r2c_fft5_kernel.h."""
    src = KERNEL_HDR.read_text(encoding="utf-8")
    assert "if (l2Step <= 0) l2Step = 1;" in src
    assert "if (n5 <= 0 || n5 > 128 || n4 <= 0 || blockNum <= 0 || l2Step <= 0) return;" in src
    assert (
        "if (n5 <= 0 || n5 > 128 || n4 <= 0 || n4 > 8192 / n5 || stepN <= 0 || blockNum <= 0 || l2Step <= 0) return;"
        in src
    )
    assert (
        "if (n5 <= 0 || n5 > 64 || n4 <= 0 || stepN <= 0 || n5 > 8192 / stepN || blockNum <= 0) return;"
        in src
    )
    assert (
        "if (N <= 0 || batch <= 0 || n1 <= 0 || n2 <= 0 || n3 <= 0 || n4 <= 0 || n5 <= 0 || n5 > 64) return;"
        in src
    )
    assert "if (n4 > 8192 / n5) return;" in src
    assert "if (blockNum <= 0) return;" in src


def test_r2c_fft5_host_divzero_guards(tmp_path):
    """Compile and execute rfft1_d_r2c_fft5_kernel.h on host with stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for r2c fft5 div-by-zero guard test")

    stub_hdr = tmp_path / "rfft1_d_r2c_schedule_common.h"
    stub_hdr.write_text(STUB_COMMON_HDR, encoding="utf-8")

    # Copy kernel header into tmp_path/sub so ../rfft1_d_r2c_schedule_common.h resolves to our stub.
    sub = tmp_path / "r2c_fft5"
    sub.mkdir()
    for hdr in KERNEL_HDR.parent.glob("*.h"):
        (sub / hdr.name).write_text(hdr.read_text(encoding="utf-8"), encoding="utf-8")

    driver = tmp_path / "driver.cpp"
    driver.write_text(TEST_DRIVER, encoding="utf-8")
    exe = tmp_path / "test_fft5_divzero"

    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I" + str(sub), str(driver), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True, timeout=10)
