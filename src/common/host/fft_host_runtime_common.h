/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_FFT_HOST_RUNTIME_COMMON_H
#define OPS_FFT_HOST_RUNTIME_COMMON_H

#include <cstddef>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "acl/acl.h"

// ACL 错误检查宏：失败时返回真实 aclError 而非魔数 1，使导出入口的运行期错误
// 可按 acl 错误码体系判读（issue #93）。#964 自 fft_common_core.h 迁出（触碰
// 存量门禁：头文件 nbnc 超限，按自包含簇拆分到本头，语义逐字保留）
#define CHECK_ACL(call)                                                                              \
    do {                                                                                             \
        aclError err = (call);                                                                       \
        if (err != ACL_SUCCESS) {                                                                    \
            std::cerr << "ACL error: " << err << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return err;                                                                              \
        }                                                                                            \
    } while (0)

// 直调内核发射状态读取（issue #715）：aicore 编译器限制 <<<>>> 发射表达式不可作
// 右值，发射必须保持独立语句，无法用 CHECK_ACL 直接包裹；统一口径为发射前由调用方
// (void)FftReadLaunchStatus() 预清线程残留错误（避免误吞历史失败），发射后经
// CHECK_ACL(FftReadLaunchStatus()) 消费发射状态，失败带 [ops-fft] 日志并返回真实
// 发射错误码，调用方不再进入同步/回拷阶段（对齐 ops-blas #1788/#1789 整改口径）。
// 以 inline 函数而非函数式宏承载失败分支（宏内 return 属禁用形态）
inline aclError FftReadLaunchStatus()
{
    aclError status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (status != ACL_SUCCESS) {
        std::cerr << "[ops-fft] kernel launch failed: " << status << std::endl;
    }
    return status;
}

// 自定义删除器，安全处理空指针
struct AclrtFreeDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

// 自定义删除器（host 固定内存），安全处理空指针（issue #223，与 AclrtFreeDeleter 同口径）
struct AclrtFreeHostDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFreeHost(ptr);
        }
    }
};

// 同步失败滞留（issue #811）：同步失败时在途内核可能仍读写设备缓冲，随 return
// 展开的 RAII 守卫会立即 aclrtFree 回收在途缓冲构成 Use-After-Free。按"有界泄漏
// 优于 UAF"口径（对齐 ops-solver #325/#350 系列结论），失败路径先解除守卫所有权
// （故意滞留），成功路径维持既有 RAII 释放语义。pinned host 缓冲仅经发射前的
// 同步 H2D 拷贝访问、内核不读取，不存在在途访问，无需滞留
inline void FftRetainGuard(std::unique_ptr<void, AclrtFreeDeleter>& guard)
{
    guard.release();
}

template <typename Holder>
inline auto FftRetainGuard(Holder& holder) -> decltype(holder.Retain(), void())
{
    holder.Retain();
}

// 设备侧收尾公共助手（issue #715 配套收敛）：同步流 + D2H 回拷输出，供直调发射点
// 所在设备阶段函数以单行调用替代尾部 sync/copy 二段式，收敛触碰函数规模。
// guards 传入当前栈上仍守卫着本次发射内核可读写缓冲的守卫/聚合对象（issue #811）：
// 同步失败时逐个滞留后返回错误码；回拷失败时同步已成功、内核已落定，守卫随栈
// 展开释放安全。不传 guards 时退化为原同步回拷语义
template <typename... Guards>
inline aclError FftSyncCopyOutput(void* stream, void* y, const void* devOutput, size_t outputSize, Guards&... guards)
{
    aclError err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) {
        (FftRetainGuard(guards), ...);
        std::cerr << "[ops-fft] stream sync failed: " << err << ", in-flight device buffers retained" << std::endl;
        return err;
    }
    CHECK_ACL(aclrtMemcpy(y, outputSize, devOutput, outputSize, ACL_MEMCPY_DEVICE_TO_HOST));
    return ACL_SUCCESS;
}

/* ======================== 宿主矩阵缓存（issue #701，模式照抄 fft1_d_dft.cpp #616 实现） ======================== */

// 缓存状态由调用方自持（各入口文件内 static mutex + map，互不共享），本函数
// 只收敛"查找-构建-登记"流程：命中直接返回；未命中锁外构建（O(n^2) 级数秒最坏
// 开销不阻塞并发调用），构建完成后再加锁登记。条目以 shared_ptr 存活，替换/
// 清空时在途持有者（aclrtMemcpy 期间不持缓存锁）仍安全读取；条目数超限时清空
// 重建，交替多 shape 场景退化为逐次构建（与无缓存行为一致）
template <typename Build>
inline std::shared_ptr<const std::vector<float>> GetOrBuildHostMatrixCached(
    std::mutex& cacheMutex, std::map<uint64_t, std::shared_ptr<const std::vector<float>>>& cache,
    size_t maxEntries, uint64_t key, Build build)
{
    {
        std::lock_guard<std::mutex> lock(cacheMutex);
        auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }
    }
    std::shared_ptr<const std::vector<float>> matrix =
        std::make_shared<const std::vector<float>>(build());
    std::lock_guard<std::mutex> lock(cacheMutex);
    if (cache.size() >= maxEntries) {
        cache.clear();
    }
    cache[key] = matrix;
    return matrix;
}

#endif // OPS_FFT_HOST_RUNTIME_COMMON_H
