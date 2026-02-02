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
#include "acl/acl.h"
#include <gtest/gtest.h>

using namespace std;
using namespace PtoTestCommon;

// PTOAS matmul kernel fixed shape:
// A: 32x256 (row-major, stride 256)
// B: 256x32 (row-major, stride 32)
// Bias: 1x32
// Out: 32x32
constexpr int kM = 32;
constexpr int kK = 256;
constexpr int kN = 32;

void LaunchTMATMUL(float *out, float *a, float *b, float *bias, bool useBias, void *stream);

static std::string GetGoldenDir()
{
    const testing::TestInfo *testInfo = testing::UnitTest::GetInstance()->current_test_info();
    return "../" + std::string(testInfo->test_suite_name()) + "." + testInfo->name();
}

static void RunCase(bool useBias)
{
    const size_t aBytes = static_cast<size_t>(kM) * static_cast<size_t>(kK) * sizeof(float);
    const size_t bBytes = static_cast<size_t>(kK) * static_cast<size_t>(kN) * sizeof(float);
    const size_t biasBytes = static_cast<size_t>(kN) * sizeof(float);
    const size_t outBytes = static_cast<size_t>(kM) * static_cast<size_t>(kN) * sizeof(float);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    float *aHost = nullptr;
    float *bHost = nullptr;
    float *biasHost = nullptr;
    float *outHost = nullptr;
    float *aDevice = nullptr;
    float *bDevice = nullptr;
    float *biasDevice = nullptr;
    float *outDevice = nullptr;

    aclrtMallocHost((void **)(&aHost), aBytes);
    aclrtMallocHost((void **)(&bHost), bBytes);
    aclrtMallocHost((void **)(&biasHost), biasBytes);
    aclrtMallocHost((void **)(&outHost), outBytes);

    aclrtMalloc((void **)&aDevice, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void **)&bDevice, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void **)&biasDevice, biasBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void **)&outDevice, outBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/a.bin", aBytes, aHost, aBytes);
    ReadFile(GetGoldenDir() + "/b.bin", bBytes, bHost, bBytes);
    ReadFile(GetGoldenDir() + "/bias.bin", biasBytes, biasHost, biasBytes);

    aclrtMemcpy(aDevice, aBytes, aHost, aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bDevice, bBytes, bHost, bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(biasDevice, biasBytes, biasHost, biasBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    LaunchTMATMUL(outDevice, aDevice, bDevice, biasDevice, useBias, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(outHost, outBytes, outDevice, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output.bin", outHost, outBytes);

    aclrtFree(outDevice);
    aclrtFree(aDevice);
    aclrtFree(bDevice);
    aclrtFree(biasDevice);

    aclrtFreeHost(outHost);
    aclrtFreeHost(aHost);
    aclrtFreeHost(bHost);
    aclrtFreeHost(biasHost);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<float> golden(static_cast<size_t>(kM) * static_cast<size_t>(kN));
    std::vector<float> result(static_cast<size_t>(kM) * static_cast<size_t>(kN));
    ReadFile(GetGoldenDir() + "/golden.bin", outBytes, golden.data(), outBytes);
    ReadFile(GetGoldenDir() + "/output.bin", outBytes, result.data(), outBytes);

    EXPECT_TRUE(ResultCmp(golden, result, 0.001f));
}

class TMATMULTest : public testing::Test {};

TEST_F(TMATMULTest, case_no_bias)
{
    RunCase(false);
}

TEST_F(TMATMULTest, case_bias)
{
    RunCase(true);
}

