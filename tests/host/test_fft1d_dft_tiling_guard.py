# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests for fft1_d_dft_kernel.h tiling and blockNum guards."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB_COMMON_HEADER = r"""#ifndef FFT_COMMON_KERNEL_H
#define FFT_COMMON_KERNEL_H

#include <cstdint>

#define __global__
#define __aicore__
#define __gm__
#define __restrict__
#define __CCE_AICORE__ 220

#define KERNEL_TYPE_AIC_ONLY 0
#define KERNEL_TASK_TYPE_DEFAULT(x) do { (void)(x); } while (0)
#define EVENT_ID0 0
#define EVENT_ID1 1
#define EVENT_ID2 2
#define EVENT_ID3 3
#define inc 0

extern int32_t g_block_num;
extern int32_t g_block_idx;
extern int32_t g_set_flag_count;
extern int32_t g_fixpipe_count;
extern int32_t g_mmad_count;

inline void SetPadding(int32_t) {}
#define SET_FLAG(src, dst, id) do { g_set_flag_count++; (void)(id); } while (0)
#define WAIT_FLAG(src, dst, id) do { (void)(id); } while (0)
#define PIPE_BARRIER(p) do {} while (0)

enum class ArchType { ASCEND_V220 };
enum class BufferType { ASCEND_CB, ASCEND_L0A, ASCEND_L0B, ASCEND_L0C };
enum class QuantMode_t { NoQuant };

constexpr int32_t FFT_BLOCK_SIZE = 16;
constexpr int32_t FFT_C0_SIZE = 32 / sizeof(float);
constexpr int32_t FFT_CUBE_MATRIX_SIZE = FFT_BLOCK_SIZE * FFT_C0_SIZE;
constexpr int32_t FFT_L0AB_PINGPONG_LEN = 32 * 1024 / sizeof(float);
constexpr int32_t FFT_L0C_PINGPONG_LEN = 64 * 1024 / sizeof(float);
constexpr int32_t FFT_L1_PINGPONG_LEN = 256 * 1024 / sizeof(float);

namespace AscendC {
inline void SetAtomicNone() {}
inline void SetNdParaImpl(uint64_t) {}
inline int32_t GetBlockNum() { return g_block_num; }
inline int32_t GetBlockIdx() { return g_block_idx; }

template <typename T>
struct LocalTensor {
    LocalTensor<T> operator[](int64_t) const { return *this; }
};

template <typename T>
struct GlobalTensor {
    void SetGlobalBuffer(T *) {}
    GlobalTensor<T> operator[](int64_t) const { return *this; }
};

struct DataCopyParams {
    DataCopyParams(int32_t, int32_t, int32_t, int32_t) {}
};
struct LoadData2dParams {
    LoadData2dParams(int32_t, int32_t, int32_t, int32_t, int32_t, bool, int32_t) {}
};
struct LoadData2dTransposeParams {
    LoadData2dTransposeParams(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {}
};
struct MmadParams {
    bool kDirectionAlign{false};
    MmadParams(int32_t, int32_t, int32_t, int32_t, bool, bool) {}
};
struct FixpipeParamsV220 {
    QuantMode_t quantPre{QuantMode_t::NoQuant};
    FixpipeParamsV220(int32_t, int32_t, int32_t, int32_t, bool) {}
};

template <typename T>
inline void DataCopy(LocalTensor<T>, GlobalTensor<T>, DataCopyParams) {}
template <typename T>
inline void LoadData(LocalTensor<T>, LocalTensor<T>, LoadData2dParams) {}
template <typename T>
inline void LoadDataWithTranspose(LocalTensor<T>, LocalTensor<T>, LoadData2dTransposeParams) {}
template <typename T>
inline void Mmad(LocalTensor<float>, LocalTensor<T>, LocalTensor<T>, MmadParams)
{
    g_mmad_count++;
}
template <typename T>
inline void Fixpipe(GlobalTensor<T>, LocalTensor<float>, FixpipeParamsV220)
{
    g_fixpipe_count++;
}
}  // namespace AscendC

template <ArchType Arch>
struct AsdopsBuffer {
    template <BufferType Buf, typename T>
    AscendC::LocalTensor<T> GetBuffer(uintptr_t) { return {}; }
};

template <typename DTYPE = float>
inline void load_matrix_zZ(
    AscendC::LocalTensor<DTYPE>, AscendC::GlobalTensor<DTYPE>,
    int32_t, int32_t, int32_t, int32_t, int32_t) {}

#endif  // FFT_COMMON_KERNEL_H
"""

DRIVER_CPP = r"""#include <cassert>
#include <cstdint>
#include <iostream>

#include "fft1_d_dft_kernel.h"

int32_t g_block_num = 1;
int32_t g_block_idx = 0;
int32_t g_set_flag_count = 0;
int32_t g_fixpipe_count = 0;
int32_t g_mmad_count = 0;

static void RunDft(int32_t batchSize, int32_t m, int32_t n, int32_t k,
                   int32_t m0, int32_t n0, int32_t k0, int32_t blockNum)
{
    g_block_num = blockNum;
    g_block_idx = 0;
    g_set_flag_count = 0;
    g_fixpipe_count = 0;
    g_mmad_count = 0;

    float a = 0.0f;
    float b = 0.0f;
    float c = 0.0f;
    uint8_t ws = 0;

    Fft1DDFTTilingData td{};
    td.batchSize = batchSize;
    td.m = m;
    td.n = n;
    td.k = k;
    td.m0 = m0;
    td.n0 = n0;
    td.k0 = k0;

    dft(&a, &b, &c, &ws, td);
}

int main()
{
    // Invalid dimensions must return early before any SET_FLAG/compute.
    RunDft(0, 16, 16, 16, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(-1, 16, 16, 16, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 0, 16, 16, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, -8, 16, 16, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, 0, 16, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, -8, 16, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, 16, 0, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, 16, -8, 16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);

    // Invalid blockNum must return early without division by zero.
    RunDft(1, 16, 16, 16, 16, 16, 16, 0);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, 16, 16, 16, 16, 16, -2);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);

    // Negative tiles must return early.
    RunDft(1, 16, 16, 16, -16, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, 16, 16, 16, -16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, 16, 16, 16, 16, -16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);

    // Over-limit M0/N0 (> kMaxTile = 512) must return early instead of truncating k_part_len to 0.
    RunDft(1, 513, 16, 16, 513, 16, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 16, 513, 16, 16, 513, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);
    RunDft(1, 600, 600, 16, 600, 600, 16, 1);
    assert(g_set_flag_count == 0 && g_fixpipe_count == 0 && g_mmad_count == 0);

    // Zero tiles default to 128 and remain valid.
    RunDft(1, 32, 32, 32, 0, 0, 0, 1);
    assert(g_set_flag_count > 0 && g_mmad_count > 0 && g_fixpipe_count == 1);

    // Boundary tile M0 == N0 == 512 remains valid and executes without div-by-zero.
    RunDft(1, 512, 512, 16, 512, 512, 16, 1);
    assert(g_set_flag_count > 0 && g_mmad_count > 0 && g_fixpipe_count == 1);

    std::cout << "FFT1D_DFT_TILING_GUARD_PASS\n";
    return 0;
}
"""


def test_fft1d_dft_tiling_guard_rejects_invalid_tiling(tmp_path):
    """dft() rejects non-positive dims/blockNum and negative/over-limit tiles."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft1_d DFT tiling guard test")

    stub_dir = tmp_path / "kernel"
    stub_dir.mkdir()
    (stub_dir / "fft_common_kernel.h").write_text(STUB_COMMON_HEADER, encoding="utf-8")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_CPP, encoding="utf-8")
    binary = tmp_path / "test_fft1d_dft_tiling_guard"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(tmp_path),
        "-I" + str(ROOT / "src" / "fft1_d" / "arch32" / "dft"),
        str(driver),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    assert "FFT1D_DFT_TILING_GUARD_PASS" in proc.stdout, proc.stdout + proc.stderr
