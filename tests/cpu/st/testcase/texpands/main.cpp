
/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "test_common.h"
#include <pto/pto-inst.hpp>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

using namespace PtoTestCommon;

void LaunchTexpands(float* v1Device, void* stream);

class TEXPANDSTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

template <typename T>
static void FillDeterministic(std::vector<T>& buf)
{
    for (size_t i = 0; i < buf.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            buf[i] = static_cast<T>(((i * 1315423911u) ^ 0x9e3779b9u) % 1000) / static_cast<T>(37.0);
        } else {
            buf[i] = static_cast<T>((i * 1103515245u + 12345u) & 0x7fffffff);
        }
    }
}

TEST_F(TEXPANDSTest, deterministic_twice)
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);
        constexpr size_t v1Bytes = 32768;

float* v1Host = nullptr;
float* v1Device = nullptr;
aclrtMallocHost((void**)&v1Host, v1Bytes);
aclrtMalloc((void**)&v1Device, v1Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

std::memset(v1Host, 0, v1Bytes);
aclrtMemcpy(v1Device, v1Bytes, v1Host, v1Bytes, ACL_MEMCPY_HOST_TO_DEVICE);

LaunchTexpands(v1Device, stream);
aclrtSynchronizeStream(stream);

std::vector<uint8_t> v1Out1(v1Bytes);
aclrtMemcpy(v1Out1.data(), v1Bytes, v1Device, v1Bytes, ACL_MEMCPY_DEVICE_TO_HOST);

std::memset(v1Host, 0, v1Bytes);
aclrtMemcpy(v1Device, v1Bytes, v1Host, v1Bytes, ACL_MEMCPY_HOST_TO_DEVICE);

LaunchTexpands(v1Device, stream);
aclrtSynchronizeStream(stream);

std::vector<uint8_t> v1Out2(v1Bytes);
aclrtMemcpy(v1Out2.data(), v1Bytes, v1Device, v1Bytes, ACL_MEMCPY_DEVICE_TO_HOST);
EXPECT_EQ(0, std::memcmp(v1Out1.data(), v1Out2.data(), v1Bytes));

aclrtFree(v1Device);
aclrtFreeHost(v1Host);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
}
