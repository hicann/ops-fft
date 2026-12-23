# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: division-by-zero guards in fft1_d_b_kernel.h and fft_c2r_common.h."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
FFT_B_HDR = ROOT / "src/fft1_d/arch32/fft_b/fft1_d_b_kernel.h"

STUBS = {
    "kernel_operator.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "#define __aicore__\n"
        "#define __gm__\n"
        "constexpr int PIPE_ALL = 0;\n"
        "constexpr int PIPE_MTE3 = 0;\n"
        "namespace AscendC {\n"
        "template <typename T> struct GlobalTensor {\n"
        "    uint64_t base = 0;\n"
        "    void SetGlobalBuffer(__gm__ T* p) { base = reinterpret_cast<uint64_t>(p); }\n"
        "    GlobalTensor<T> operator[](int64_t off) const { return {base + static_cast<uint64_t>(off)}; }\n"
        "    __gm__ T* GetPhyAddr(int64_t) const { return reinterpret_cast<__gm__ T*>(base); }\n"
        "};\n"
        "template <int> inline void PipeBarrier() {}\n"
        "template <int, int> inline void CrossCoreSetFlag(int) {}\n"
        "inline void CrossCoreWaitFlag(int) {}\n"
        "}\n"
    ),
    "fft_all_common.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "constexpr int ASCENDFFT_FORWARD = 1;\n"
        "constexpr int ASCENDFFT_INVERSE = -1;\n"
        "inline int g_c2r_calls = 0;\n"
        "inline int64_t g_last_fft_n = 0;\n"
        "namespace OpsFft {\n"
        "struct FftAllMixTilingData {\n"
        "    int64_t batchSize;\n"
        "    int64_t fftN;\n"
        "    int32_t radixListLen;\n"
        "    int32_t isInverse;\n"
        "    int64_t workspaceOffsets[5];\n"
        "};\n"
        "}\n"
        "inline void Init4Cube(__gm__ uint8_t*) {}\n"
        "inline void Init4Vector(__gm__ uint8_t*) {}\n"
        "inline void InitTilingData(__gm__ uint8_t* p, OpsFft::FftAllMixTilingData* d) {\n"
        "    *d = *reinterpret_cast<const OpsFft::FftAllMixTilingData*>(p);\n"
        "}\n"
    ),
    "fft_r2c_c2r_common.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "inline void stock_fft_mix_aic(float*, float*, float*, float*, float*, float*,\n"
        "                              int32_t*, float*, float*, int64_t, int64_t fn,\n"
        "                              int32_t, int, int64_t) { ++g_c2r_calls; g_last_fft_n = fn; }\n"
        "template <bool, int> inline void stock_fft_mix_aiv(\n"
        "    float*, float*, float*, float*, float*, float*, int32_t*, float*,\n"
        "    float*, int64_t, int64_t fn, int32_t, int, int32_t) { ++g_c2r_calls; g_last_fft_n = fn; }\n"
        "template <bool, int> inline void stock_fft_c2r_mix_even_aiv(\n"
        "    float*, float*, float*, float*, float*, float*, int32_t*, float*,\n"
        "    float*, int64_t, int64_t fn, int32_t, int, int64_t) { ++g_c2r_calls; g_last_fft_n = fn; }\n"
        "inline void C2R_odd(float*, uint32_t*, float*, float*, uint32_t*, float*,\n"
        "                    int64_t, int64_t, int64_t, int64_t) {}\n"
        "inline void C2R_even(float*, uint32_t*, float*, float*, uint32_t*, float*,\n"
        "                     int64_t, int64_t, int64_t, int64_t) {}\n"
    ),
}


def _extract_fft_b_helper() -> str:
    txt = FFT_B_HDR.read_text(encoding="utf-8")
    budget_line = [ln for ln in txt.splitlines() if "FFT_B_BULK_SUBBLOCK_BUDGET =" in ln][0]
    start = txt.index("__aicore__ __inline__ bool ComputeFftBBulkParams(")
    end = txt.index("__aicore__ __inline__ void loop_tiling(", start)
    return budget_line + "\n" + txt[start:end]


DRIVER_TAIL = r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include "fft_c2r_common.h"

int main() {
    int32_t bulk = -1, last = -1;
    assert(!ComputeFftBBulkParams(0, 4, 2, bulk, last));
    assert(!ComputeFftBBulkParams(128, 4, 2, bulk, last));
    assert(!ComputeFftBBulkParams(-256, 4, 2, bulk, last));
    assert(!ComputeFftBBulkParams(256, 0, 2, bulk, last));
    assert(!ComputeFftBBulkParams(256, 4, 1, bulk, last));
    assert(ComputeFftBBulkParams(4000000, 4, 2, bulk, last) && bulk == 1);
    assert(ComputeFftBBulkParams(1024, 10, 2, bulk, last) && bulk == 3072 && last == 3072);
    assert(ComputeFftBBulkParams(1024, 10, 3, bulk, last) && bulk == 10 && last == 10);

    float buf[16]{};
    uint32_t idx[4]{};
    int32_t rad[4]{};
    uint8_t ws[64]{};
    for (int64_t fft_n : {int64_t(-2097151), int64_t(-1), int64_t(0), int64_t(1024)}) {
        OpsFft::FftAllMixTilingData td{4, fft_n, 1, 0, {0, 0, 0, 0, 0}};
        g_c2r_calls = 0;
        common_fft_c2r_mix_cube_by_batch(ws, buf, buf, buf, rad, buf, buf,
                                         reinterpret_cast<uint8_t*>(&td), 1);
        common_fft_c2r_mix_vector_by_batch<0>(ws, buf, idx, buf, buf, idx, buf, buf, rad, buf, buf,
                                              reinterpret_cast<uint8_t*>(&td), 1);
        common_fft_c2r_mix_even_vector_by_batch<0>(ws, buf, idx, buf, buf, idx, buf, buf, rad, buf, buf,
                                                   reinterpret_cast<uint8_t*>(&td), int64_t(1) << 21);
        assert(g_c2r_calls == 3 && g_last_fft_n == fft_n);
    }
    return 0;
}
"""


def test_fft_b_and_c2r_divzero_guards(tmp_path):
    """Ensure fft1_d_b_kernel.h and fft_c2r_common.h guard non-positive FFT sizes."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft_b/c2r divzero guard tests")
    inc = tmp_path / "c2r_inc"
    inc.mkdir()
    for name, body in STUBS.items():
        (inc / name).write_text(body, encoding="utf-8")
    shutil.copy2(ROOT / "src/common/kernel/fft/fft_c2r_common.h", inc / "fft_c2r_common.h")
    drv = tmp_path / "divzero_guard.cpp"
    exe = tmp_path / "divzero_guard"
    drv.write_text("#include <cstdint>\n#define __aicore__\n#define __inline__ inline\n"
                   + _extract_fft_b_helper() + DRIVER_TAIL, encoding="utf-8")
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        str(drv),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)
