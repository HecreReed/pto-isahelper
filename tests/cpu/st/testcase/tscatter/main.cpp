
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

void LaunchTscatter(float* v3Device, float* v1Device, int32_t* v2Device, void* stream);

class TSCATTERTest : public testing::Test {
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

TEST_F(TSCATTERTest, deterministic_twice)
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);
        constexpr size_t v3Bytes = 32768;
        constexpr size_t v1Bytes = 32768;
        constexpr size_t v2Bytes = 32768;

float* v3Host = nullptr;
float* v3Device = nullptr;
aclrtMallocHost((void**)&v3Host, v3Bytes);
aclrtMalloc((void**)&v3Device, v3Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

float* v1Host = nullptr;
float* v1Device = nullptr;
aclrtMallocHost((void**)&v1Host, v1Bytes);
aclrtMalloc((void**)&v1Device, v1Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

int32_t* v2Host = nullptr;
int32_t* v2Device = nullptr;
aclrtMallocHost((void**)&v2Host, v2Bytes);
aclrtMalloc((void**)&v2Device, v2Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

{
    std::vector<float> tmp(v1Bytes / sizeof(float));
    FillDeterministic(tmp);
    std::memcpy(v1Host, tmp.data(), v1Bytes);
    aclrtMemcpy(v1Device, v1Bytes, v1Host, v1Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

{
    std::vector<int32_t> tmp(v2Bytes / sizeof(int32_t));
    for (size_t i = 0; i < tmp.size(); ++i) {
        tmp[i] = static_cast<int32_t>(i % 32);
    }
    std::memcpy(v2Host, tmp.data(), v2Bytes);
    aclrtMemcpy(v2Device, v2Bytes, v2Host, v2Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

std::memset(v3Host, 0, v3Bytes);
aclrtMemcpy(v3Device, v3Bytes, v3Host, v3Bytes, ACL_MEMCPY_HOST_TO_DEVICE);

LaunchTscatter(v3Device, v1Device, v2Device, stream);
aclrtSynchronizeStream(stream);

std::vector<uint8_t> v3Out1(v3Bytes);
aclrtMemcpy(v3Out1.data(), v3Bytes, v3Device, v3Bytes, ACL_MEMCPY_DEVICE_TO_HOST);

std::memset(v3Host, 0, v3Bytes);
aclrtMemcpy(v3Device, v3Bytes, v3Host, v3Bytes, ACL_MEMCPY_HOST_TO_DEVICE);

LaunchTscatter(v3Device, v1Device, v2Device, stream);
aclrtSynchronizeStream(stream);

std::vector<uint8_t> v3Out2(v3Bytes);
aclrtMemcpy(v3Out2.data(), v3Bytes, v3Device, v3Bytes, ACL_MEMCPY_DEVICE_TO_HOST);
EXPECT_EQ(0, std::memcmp(v3Out1.data(), v3Out2.data(), v3Bytes));

aclrtFree(v3Device);
aclrtFreeHost(v3Host);

aclrtFree(v1Device);
aclrtFreeHost(v1Host);

aclrtFree(v2Device);
aclrtFreeHost(v2Host);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
}
