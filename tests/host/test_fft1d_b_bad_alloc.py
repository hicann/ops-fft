# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host unit tests: aclfftFft1DB catches std::bad_alloc at extern C boundary."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "fft1_d" / "arch32" / "fft_b" / "fft1_d_b.cpp"

STUB_HEADERS = {
    "platform/platform_info.h": "#pragma once\n",
    "log/log.h": "#pragma once\n",
    "kernel_operator.h": "#pragma once\n",
    "kernel_tiling/kernel_tiling.h": "#pragma once\n",
    "lib/matrix/matmul/matmul.h": "#pragma once\n",
    "lib/matmul_intf.h": "#pragma once\n",
    "fft1_d_b_kernel.h": "#pragma once\n",
    "tiling/platform/platform_ascendc.h": (
        "#pragma once\n"
        "#include <cstdint>\n"
        "namespace platform_ascendc {\n"
        "struct PlatformAscendCManager {\n"
        "    static PlatformAscendCManager* GetInstance() {\n"
        "        static PlatformAscendCManager inst;\n"
        "        return &inst;\n"
        "    }\n"
        "    uint32_t GetCoreNumAic() { return 2; }\n"
        "    uint32_t GetCoreNumAiv() { return 4; }\n"
        "};\n"
        "}\n"
    ),
    "acl/acl.h": (
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <cstdlib>\n"
        "using aclError = int;\n"
        "constexpr aclError ACL_SUCCESS = 0;\n"
        "constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;\n"
        "constexpr aclError ACL_ERROR_INTERNAL_ERROR = 500000;\n"
        "constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;\n"
        "constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;\n"
        "constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;\n"
        "constexpr int ACL_RT_THREAD_LEVEL = 0;\n"
        "inline aclError aclrtGetLastError(int) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtMalloc(void** p, size_t n, int) {\n"
        "    *p = std::malloc(n ? n : 1);\n"
        "    return *p ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;\n"
        "}\n"
        "inline aclError aclrtFree(void* p) { std::free(p); return ACL_SUCCESS; }\n"
        "inline aclError aclrtFreeHost(void* p) { std::free(p); return ACL_SUCCESS; }\n"
        "inline aclError aclrtMemcpy(void*, size_t, const void*, size_t, int) {\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
        "inline aclError aclrtSynchronizeStream(void*) { return ACL_SUCCESS; }\n"
        "inline aclError aclrtGetHardwareSyncAddr(void** addr) {\n"
        "    *addr = reinterpret_cast<void*>(0x1);\n"
        "    return ACL_SUCCESS;\n"
        "}\n"
    ),
}

# n 域为 [2^8, 2^14]，表分配量小；触发点选 InitIndexB 的固定 128*128 int
# （65536 字节，对一切合法 n 确定性分配），阈值取其下的 1<<15。
TEST_DRIVER = r"""
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>

#include "fft1_d.h"

static bool throwUnknown = false;

void* operator new(std::size_t size) {
    if (size > (1u << 15)) {
        if (throwUnknown) {
            throw 1;
        }
        throw std::bad_alloc();
    }
    void* ptr = std::malloc(size ? size : 1);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

int main(int argc, char** argv) {
    throwUnknown = argc > 1 && std::strcmp(argv[1], "unknown") == 0;
    float dummy_in[4] = {};
    float dummy_out[4] = {};
    const aclError err = aclfftFft1DB(dummy_in, dummy_out, 256u, 0, 1, 0, nullptr);
    std::cout << "STATUS " << err << std::endl;
    assert(err == 500000);
    return 0;
}
"""


def _prepare_host_tu(src_text: str) -> str:
    """Neutralize the device launch and normalize the fft1_d header include path."""
    text = src_text.replace('#include "../../fft1_d.h"', '#include "fft1_d.h"')
    pattern = re.compile(r"FFT1DBKernel::fft_b<<<[^>]*>>>\s*\([^;]*\);\n", re.DOTALL)
    patched, count = pattern.subn("", text, count=1)
    assert count == 1, "fft_b launch pattern did not match"
    return patched


def test_aclfft_fft1d_b_wraps_try_catch():
    """Verify extern C aclfftFft1DB delegates to Inner inside try/catch."""
    src = SOURCE.read_text(encoding="utf-8")
    tail = src[src.index('extern "C" aclError aclfftFft1DB('):]
    assert "AclfftFft1DBInner(" in tail
    assert "catch (const std::bad_alloc& e)" in tail
    assert "catch (const std::exception& e)" in tail
    assert "catch (...)" in tail


@pytest.fixture(scope="module")
def fft1d_b_test_binary(tmp_path_factory):
    """Build the fft1_d b entry against host stubs."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for fft1d b bad_alloc boundary test")
    tmp_path = tmp_path_factory.mktemp("fft1d_b_exceptions")
    inc = tmp_path / "stubs"
    for rel, content in STUB_HEADERS.items():
        path = inc / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    tu = tmp_path / "fft1_d_b_host.cpp"
    tu.write_text(
        _prepare_host_tu(SOURCE.read_text(encoding="utf-8")), encoding="utf-8"
    )
    driver = tmp_path / "driver.cpp"
    driver.write_text(TEST_DRIVER, encoding="utf-8")
    exe = tmp_path / "test_fft1d_b_bad_alloc"

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-I" + str(inc),
        "-I" + str(ROOT / "src" / "fft1_d"),
        "-I" + str(ROOT / "src" / "fft1_d" / "arch32" / "fft_b"),
        "-I" + str(ROOT / "src" / "common" / "host"),
        "-I" + str(ROOT / "src" / "common" / "tiling"),
        str(tu),
        str(driver),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    return exe


@pytest.mark.parametrize("failure", ["bad_alloc", "unknown"])
def test_aclfft_fft1d_b_catches_all_exceptions(fft1d_b_test_binary, failure):
    """Translate both standard and nonstandard exceptions to an ACL error."""
    run = subprocess.run(
        [str(fft1d_b_test_binary), failure],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STATUS 500000" in run.stdout, run.stdout + run.stderr
