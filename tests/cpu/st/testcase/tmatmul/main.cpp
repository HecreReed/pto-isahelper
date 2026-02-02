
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

void LaunchTmatmul(float* v4Device, float* v1Device, float* v2Device, float* v3Device, void* stream);

class TMATMULTest : public testing::Test {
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

TEST_F(TMATMULTest, deterministic_twice)
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);
        constexpr size_t v4Bytes = 32768;
        constexpr size_t v1Bytes = 32768;
        constexpr size_t v2Bytes = 32768;
        constexpr size_t v3Bytes = 32768;

float* v4Host = nullptr;
float* v4Device = nullptr;
aclrtMallocHost((void**)&v4Host, v4Bytes);
aclrtMalloc((void**)&v4Device, v4Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

float* v1Host = nullptr;
float* v1Device = nullptr;
aclrtMallocHost((void**)&v1Host, v1Bytes);
aclrtMalloc((void**)&v1Device, v1Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

float* v2Host = nullptr;
float* v2Device = nullptr;
aclrtMallocHost((void**)&v2Host, v2Bytes);
aclrtMalloc((void**)&v2Device, v2Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

float* v3Host = nullptr;
float* v3Device = nullptr;
aclrtMallocHost((void**)&v3Host, v3Bytes);
aclrtMalloc((void**)&v3Device, v3Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

{
    std::vector<float> tmp(v1Bytes / sizeof(float));
    FillDeterministic(tmp);
    std::memcpy(v1Host, tmp.data(), v1Bytes);
    aclrtMemcpy(v1Device, v1Bytes, v1Host, v1Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

{
    std::vector<float> tmp(v2Bytes / sizeof(float));
    FillDeterministic(tmp);
    std::memcpy(v2Host, tmp.data(), v2Bytes);
    aclrtMemcpy(v2Device, v2Bytes, v2Host, v2Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

{
    std::vector<float> tmp(v3Bytes / sizeof(float));
    FillDeterministic(tmp);
    std::memcpy(v3Host, tmp.data(), v3Bytes);
    aclrtMemcpy(v3Device, v3Bytes, v3Host, v3Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

std::memset(v4Host, 0, v4Bytes);
aclrtMemcpy(v4Device, v4Bytes, v4Host, v4Bytes, ACL_MEMCPY_HOST_TO_DEVICE);

LaunchTmatmul(v4Device, v1Device, v2Device, v3Device, stream);
aclrtSynchronizeStream(stream);

std::vector<uint8_t> v4Out1(v4Bytes);
aclrtMemcpy(v4Out1.data(), v4Bytes, v4Device, v4Bytes, ACL_MEMCPY_DEVICE_TO_HOST);

std::memset(v4Host, 0, v4Bytes);
aclrtMemcpy(v4Device, v4Bytes, v4Host, v4Bytes, ACL_MEMCPY_HOST_TO_DEVICE);

LaunchTmatmul(v4Device, v1Device, v2Device, v3Device, stream);
aclrtSynchronizeStream(stream);

std::vector<uint8_t> v4Out2(v4Bytes);
aclrtMemcpy(v4Out2.data(), v4Bytes, v4Device, v4Bytes, ACL_MEMCPY_DEVICE_TO_HOST);
EXPECT_EQ(0, std::memcmp(v4Out1.data(), v4Out2.data(), v4Bytes));

aclrtFree(v4Device);
aclrtFreeHost(v4Host);

aclrtFree(v1Device);
aclrtFreeHost(v1Host);

aclrtFree(v2Device);
aclrtFreeHost(v2Host);

aclrtFree(v3Device);
aclrtFreeHost(v3Host);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
}
