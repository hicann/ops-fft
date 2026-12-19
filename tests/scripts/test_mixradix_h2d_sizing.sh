# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# mix 族 H2D/编排层（fft_mix_host_common.h）尺寸契约回归：Build 产物与尺寸函数一致、tiling
# 前缀偏移、Alloc 分配尺寸（#299/#235）、Copy 上行字节数（#85/#88/#309 空表兜底）、析构无泄漏
# 无双重释放。该层有六次修复史，此前宿主侧零直接覆盖（bad_alloc 测试将整层打桩替换）。

if ! command -v g++ >/dev/null 2>&1; then
    echo "test_mixradix_h2d_sizing: SKIP (g++ not found)"
    exit 0
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
sandbox=$(mktemp -d)
trap 'rm -rf -- "${sandbox}"' EXIT
mkdir -p "${sandbox}"/stubs/{acl,platform,log,tiling/platform,lib/matrix/matmul}
for h in platform/platform_info.h log/log.h kernel_operator.h kernel_tiling/kernel_tiling.h \
    lib/matrix/matmul/matmul.h lib/matmul_intf.h tiling/platform/platform_ascendc.h; do
    mkdir -p "${sandbox}/stubs/$(dirname "${h}")"
    printf '#pragma once\n' > "${sandbox}/stubs/${h}"
done
cat > "${sandbox}/stubs/acl/acl.h" <<'STUB_ACL'
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_INVALID_PARAM = 100000;
constexpr int ACL_RT_THREAD_LEVEL = 0, ACL_MEMCPY_HOST_TO_DEVICE = 0, ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
inline std::map<void*, size_t> g_allocSize;
inline std::vector<void*> g_freed;
inline std::vector<std::tuple<void*, size_t, size_t, int>> g_copies;
inline aclError aclrtMalloc(void** p, size_t s, int) { *p = malloc(s ? s : 1); g_allocSize[*p] = s; return 0; }
inline aclError aclrtFree(void* p) { g_freed.push_back(p); free(p); return 0; }
inline aclError aclrtFreeHost(void* p) { g_freed.push_back(p); free(p); return 0; }
inline aclError aclrtGetLastError(int) { return 0; }
inline aclError aclrtSynchronizeStream(void*) { return 0; }
inline aclError aclrtMemcpy(void* d, size_t ds, const void* s, size_t ss, int k)
{ g_copies.push_back({d, ds, ss, k}); return 0; }
STUB_ACL
cat > "${sandbox}/driver.cpp" <<'DRIVER'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>
#include "fft_mix_host_common.h"

namespace {
int g_fail = 0;
void Fail(int tag, const char* what) { std::printf("FAIL: [%d] %s\n", tag, what); g_fail = 1; }
void Reset() { g_allocSize.clear(); g_freed.clear(); g_copies.clear(); }

void CheckConfig(int i, int64_t fftN, int64_t batch, int parity, bool emptyTables, bool fallback, int isInverse)
{
    Reset();
    std::vector<int64_t> radixVec;
    std::vector<float> dftHost, twHost;
    std::vector<int32_t> radixListHost;
    int64_t wsIn = 0, wsOut = 0, wsSync = 0, wsC2c = 0, wsAux = 0, radixListLen = 0;
    if (FftMixHostCommon::BuildMixFftHostData(fftN, batch, parity, true, "h2d-test", radixVec, dftHost, twHost,
                                              radixListHost, wsIn, wsOut, wsSync, wsC2c, wsAux, radixListLen)
        != ACL_SUCCESS)
        Fail(i, "build rejected valid config");
    if (dftHost.size() != static_cast<size_t>(GetTwiddleMatrixLen(fftN, radixVec))
        || twHost.size() != static_cast<size_t>(GetTwMatrixLen(fftN, radixVec))
        || radixListLen != static_cast<int64_t>(radixVec.size()) || radixListHost.size() != radixVec.size())
        Fail(i, "host tables/radixList inconsistent with sizing");
    if (wsIn <= 0 || wsOut <= 0 || wsSync <= 0 || wsC2c <= 0 || wsAux <= 0) Fail(i, "non-positive ws");
    OpsFft::FftAllMixTilingData til{};
    FftMixHostCommon::FillMixFftTiling(til, fftN, batch, radixListLen, isInverse, wsIn, wsOut, wsSync, wsC2c);
    if (til.batchSize != batch || til.fftN != fftN || til.radixListLen != radixListLen || til.isInverse != isInverse
        || til.workspaceOffsets[0] != 0 || til.workspaceOffsets[1] != wsIn
        || til.workspaceOffsets[2] != wsIn + wsOut || til.workspaceOffsets[3] != wsIn + wsOut + wsSync
        || til.workspaceOffsets[4] != wsIn + wsOut + wsSync + wsC2c)
        Fail(i, "tiling passthrough/prefix sums");
    const int64_t totalWs = wsIn + wsOut + wsSync + wsC2c + wsAux;
    const size_t inputSize = static_cast<size_t>(batch) * fftN * sizeof(float);
    const size_t outputSize = static_cast<size_t>(batch) * (fftN / 2 + 1) * sizeof(float) * 2;
    std::vector<uint32_t> inputIndex, outputIndex;
    std::vector<float> aTable, bTable;
    if (!emptyTables) {
        const size_t idxN = static_cast<size_t>(std::min<int64_t>(fftN, 128));
        for (size_t k = 0; k < idxN; ++k) inputIndex.push_back(static_cast<uint32_t>(k * 4));
        for (size_t k = 0; k < idxN / 2 + 1; ++k) outputIndex.push_back(static_cast<uint32_t>(k * 4));
        aTable.assign(static_cast<size_t>(fftN) + 1, 0.5f);
        bTable = aTable;
    }
    const size_t inIdxAlloc = std::max(sizeof(float), inputIndex.size() * 4);
    const size_t tabAlloc = std::max(sizeof(float), aTable.size() * sizeof(float));
    const size_t outIdxAlloc = std::max(sizeof(float), outputIndex.size() * 4);
    std::vector<float> xbuf(inputSize / sizeof(float) + 1, 1.0f);
    {
        FftMixHostCommon::MixFftDevBuffers dev;
        if (FftMixHostCommon::AllocMixFftDevBuffers(dev, inputSize, outputSize, dftHost.size(), twHost.size(),
                                                    radixListHost.size(), inIdxAlloc, tabAlloc, tabAlloc, outIdxAlloc,
                                                    totalWs)
            != ACL_SUCCESS)
            Fail(i, "alloc rejected");
        if (g_allocSize.size() != (twHost.empty() ? 10 : 11)) Fail(i, "alloc count != 10/11");
        if (twHost.empty() && dev.tw.get() != nullptr) Fail(i, "empty tw holds ptr (#235)");
        std::map<void*, size_t> expectAlloc = {
            {dev.in.get(), inputSize}, {dev.out.get(), outputSize},
            {dev.dft.get(), dftHost.size() * sizeof(float)}, {dev.radix.get(), radixListHost.size() * 4u},
            {dev.ws.get(), static_cast<size_t>(totalWs)}, {dev.til.get(), 96}, {dev.inIdx.get(), inIdxAlloc},
            {dev.a.get(), tabAlloc}, {dev.b.get(), tabAlloc}, {dev.outIdx.get(), outIdxAlloc}};
        if (!twHost.empty()) expectAlloc[dev.tw.get()] = twHost.size() * sizeof(float);
        for (const auto& kv : expectAlloc) if (g_allocSize[kv.first] != kv.second) Fail(i, "alloc size (#299 til=96)");
        if (FftMixHostCommon::CopyMixFftHostToDevice(dev, xbuf.data(), inputSize, dftHost, twHost, radixListHost,
                                                     inputIndex, aTable, bTable, outputIndex, til, fallback)
            != ACL_SUCCESS)
            Fail(i, "copy rejected");
        std::map<void*, size_t> copied, expect = {
            {dev.in.get(), inputSize}, {dev.dft.get(), dftHost.size() * sizeof(float)},
            {dev.radix.get(), radixListHost.size() * 4u}, {dev.til.get(), sizeof(OpsFft::FftAllMixTilingData)},
            {dev.a.get(), aTable.empty() ? sizeof(float) : aTable.size() * sizeof(float)},
            {dev.b.get(), bTable.empty() ? sizeof(float) : bTable.size() * sizeof(float)},
            {dev.outIdx.get(), outputIndex.empty() ? sizeof(float) : outputIndex.size() * 4}};
        if (!twHost.empty()) expect[dev.tw.get()] = twHost.size() * sizeof(float);
        const size_t expIn = inputIndex.empty() ? (fallback ? sizeof(float) : 0) : inputIndex.size() * 4;
        if (expIn > 0) expect[dev.inIdx.get()] = expIn;
        for (const auto& rec : g_copies) {
            const auto& [dst, ds, ss, kind] = rec;
            if (kind != ACL_MEMCPY_HOST_TO_DEVICE || ds != ss) Fail(i, "copy kind/size");
            copied[dst] += ds;
            if (g_allocSize.count(dst) == 0 || copied[dst] > g_allocSize[dst]) Fail(i, "copy exceeds alloc");
        }
        if (copied != expect) Fail(i, "per-buffer copy totals (#85/#88/#309)");
    }
    std::vector<void*> alloced, freed = g_freed;
    for (const auto& kv : g_allocSize) alloced.push_back(kv.first);
    std::sort(alloced.begin(), alloced.end()); std::sort(freed.begin(), freed.end());
    if (alloced != freed) Fail(i, "freed set != allocated set (leak/double-free, #235)");
}
}  // namespace

int main()
{
    CheckConfig(0, 8, 1, 0, false, true, 0);
    CheckConfig(1, 256, 7, 1, false, true, 1);
    CheckConfig(2, 64, 1, 0, true, true, 0);
    CheckConfig(3, 512, 3, 1, true, false, 1);
    Reset();
    FftMixHostCommon::MixFftDevBuffers dev;
    if (FftMixHostCommon::AllocMixFftDevBuffers(dev, 0, 16, 4, 0, 4, 4, 4, 4, 4, 64) != ACL_ERROR_INVALID_PARAM
        || FftMixHostCommon::AllocMixFftDevBuffers(dev, 16, 16, 0, 0, 4, 4, 4, 4, 4, 64) != ACL_ERROR_INVALID_PARAM
        || FftMixHostCommon::AllocMixFftDevBuffers(dev, 16, 16, 4, 0, 4, 4, 4, 4, 4, 0) != ACL_ERROR_INVALID_PARAM
        || !g_allocSize.empty())
        Fail(110, "alloc zero-guards");
    Reset();
    std::vector<float> dft(4, 0.f), tw, at, bt; std::vector<int32_t> rlOk(2, 2), rlEmpty; std::vector<uint32_t> ii, oi;
    OpsFft::FftAllMixTilingData til{};
    const auto copyGuard = [&](const float* x, size_t sz, const std::vector<float>& dh,
                               const std::vector<int32_t>& rh) {
        return FftMixHostCommon::CopyMixFftHostToDevice(dev, x, sz, dh, tw, rh, ii, at, bt, oi, til, true);
    };
    if (copyGuard(nullptr, 16, dft, rlOk) != ACL_ERROR_INVALID_PARAM) Fail(120, "copy null x");
    if (copyGuard(dft.data(), 0, dft, rlOk) != ACL_ERROR_INVALID_PARAM) Fail(121, "copy zero inputSize");
    if (copyGuard(dft.data(), 16, tw, rlOk) != ACL_ERROR_INVALID_PARAM) Fail(122, "copy empty dftHost");
    if (copyGuard(dft.data(), 16, dft, rlEmpty) != ACL_ERROR_INVALID_PARAM) Fail(123, "copy empty radixList");
    Reset();
    float dummy[4] = {0};
    std::vector<float> empty, three{1.f, 2.f, 3.f};
    FftMixHostCommon::CopyMixTableOrZero(dummy, empty);
    FftMixHostCommon::CopyMixTableOrZero(dummy, three);
    if (g_copies.size() != 2 || std::get<1>(g_copies[0]) != sizeof(float)
        || std::get<1>(g_copies[1]) != three.size() * sizeof(float))
        Fail(130, "CopyMixTableOrZero sizing (#88)");
    if (FftMixHostCommon::ResolveMixCoreNum(0, 5) != 1 || FftMixHostCommon::ResolveMixCoreNum(64, 5) != 5
        || FftMixHostCommon::ResolveMixCoreNum(64, 100) != 20 || FftMixHostCommon::ResolveMixCoreNum(2, 0) != 1)
        Fail(140, "ResolveMixCoreNum mapping");
    if (g_fail != 0) return 1;
    std::printf("mix-radix h2d sizing contract: OK\n");
    return 0;
}
DRIVER
g++ -std=c++17 -O1 -I "${sandbox}/stubs" -I "${repo_root}/include" -I "${repo_root}/lib" \
    -I "${repo_root}/src/common/host" -I "${repo_root}/src/common/tiling" "${sandbox}/driver.cpp" -o "${sandbox}/driver"
"${sandbox}/driver" || { echo "test_mixradix_h2d_sizing: FAIL (see driver output above)" >&2; exit 1; }
echo "test_mixradix_h2d_sizing: PASS"
