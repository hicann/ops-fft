/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_FFT_ENTRY_GUARD_H
#define OPS_FFT_ENTRY_GUARD_H

#include <exception>
#include <iostream>
#include <new>

#include "acl/acl.h"

// extern "C" 导出入口异常屏障公共实现（issue #72：异常不得穿透 extern "C" 边界导致
// C 调用方进程终止；#1019 批次触碰收敛——fft_stride 与 r2c_fft5 两入口的三段 catch
// 样板逐字同构，触碰文件对全文件校验触发 DUP-BLOCK，收敛到本单实现）：entry 为
// 日志前缀定位入口，inner 为入口 Inner 调用闭包；日志文案与返回码与原内联样板
// 逐字一致。独立成头而非并入 fft_host_runtime_common.h：宿主矩阵/桩编译契约测试
// 经 fft_common_core.h 链包含该头，其 acl stub 不含本屏障所需的错误码符号，
// 独立头仅由编译完整 ACL 头的入口翻译单元包含
template <typename Inner>
inline aclError FftEntryCatchGuard(const char* entry, Inner&& inner)
{
    try {
        return inner();
    } catch (const std::bad_alloc& e) {
        std::cerr << "[ops-fft] " << entry << ": host memory allocation failed: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (const std::exception& e) {
        std::cerr << "[ops-fft] " << entry << ": unexpected exception: " << e.what() << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    } catch (...) {
        std::cerr << "[ops-fft] " << entry << ": unknown exception" << std::endl;
        return ACL_ERROR_INTERNAL_ERROR;
    }
}

#endif // OPS_FFT_ENTRY_GUARD_H
