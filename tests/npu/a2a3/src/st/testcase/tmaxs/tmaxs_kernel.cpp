/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/common/constants.hpp>
#include <acl/acl.h>

using namespace std;
using namespace pto;


__global__ AICORE void maxs_kernel_2d(__gm__ float* v1, __gm__ float* v2) {
  unsigned v3 = 1;
  unsigned v4 = 0;
  float v5 = 3.1400001f;
  int32_t v6 = 32;
  int32_t v7 = 1;
  int64_t v8 = 0;
  int64_t v9 = 4096;
  using T = float;
  unsigned v10 = (unsigned) v6;
  unsigned v11 = v4 * v10;
  unsigned v12 = v4 + v11;
  unsigned v13 = (unsigned) v7;
  unsigned v14 = v4 * v13;
  unsigned v15 = v12 + v14;
  __gm__ float* v16 = v1 + v15;
  using GTShape_5504100208 = pto::Shape<32, 32>;
  using GTStride_5504100208 = pto::Stride<32, 1>;
  GTShape_5504100208 v17 = GTShape_5504100208();
  GTStride_5504100208 v18 = GTStride_5504100208();
  using GT_5504100208 = GlobalTensor<float, GTShape_5504100208, GTStride_5504100208>;
  GT_5504100208 v19 = GT_5504100208(v16, v17, v18);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v21;
  TASSIGN(v21, v9);
  TLOAD(v20, v19);
  TMAXS(v21, v20, v5);
  unsigned v22 = (unsigned) v6;
  unsigned v23 = v4 * v22;
  unsigned v24 = v4 + v23;
  unsigned v25 = (unsigned) v7;
  unsigned v26 = v4 * v25;
  unsigned v27 = v24 + v26;
  __gm__ float* v28 = v2 + v27;
  using GTShape_5504100768 = pto::Shape<32, 32>;
  using GTStride_5504100768 = pto::Stride<32, 1>;
  GTShape_5504100768 v29 = GTShape_5504100768();
  GTStride_5504100768 v30 = GTStride_5504100768();
  using GT_5504100768 = GlobalTensor<float, GTShape_5504100768, GTStride_5504100768>;
  GT_5504100768 v31 = GT_5504100768(v28, v29, v30);
  TSTORE(v31, v21);
  return;
}

template<typename T, int dstTileRow, int dstTileCol, int row, int validRow, int col, int validCol>
PTO_INTERNAL void runTMAXS(__gm__ T *out, __gm__  T *src, T scalar) {
    using DynDim2Shape = Shape<1, 1, 1, -1, -1>;
    using DynDim2Stride = pto::Stride<1, 1, -1, -1, 1>;
    using GlobalData = GlobalTensor<T, DynDim2Shape, DynDim2Stride>;
    GlobalData srcGlobal(src, DynDim2Shape(validRow, validCol), DynDim2Stride(row, col));
    GlobalData dstGlobal(out, DynDim2Shape(validRow, validCol), DynDim2Stride(dstTileRow, dstTileCol));

    using srcTileData = Tile<TileType::Vec, T, row, col, BLayout::RowMajor, -1, -1>;
    using dstTileData = Tile<TileType::Vec, T, dstTileRow, dstTileCol, BLayout::RowMajor, -1, -1>;
    srcTileData srcTile(validRow, validCol);
    dstTileData dstTile(validRow, validCol);
    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTile, 0x28000);

    TLOAD(dstTile, dstGlobal);

    TLOAD(srcTile, srcGlobal);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TMAXS(dstTile, srcTile, scalar);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

extern "C" __global__ AICORE void launchTMAXSCase1(__gm__ float *out, __gm__ float *src, float scalar)
{
    runTMAXS<float, 32, 64, 32, 32, 64, 64>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase2(__gm__ aclFloat16 *out, __gm__ aclFloat16 *src, float scalar)
{
    runTMAXS<half, 63, 64, 63, 63, 64, 64>((__gm__ half*)out, (__gm__ half*)src, (half)scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase3(__gm__ int32_t *out, __gm__ int32_t *src, int32_t scalar)
{
    runTMAXS<int32_t, 31, 128, 31, 31, 128, 128>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase4(__gm__ int16_t *out, __gm__ int16_t *src, int16_t scalar)
{
    runTMAXS<int16_t, 15, 192, 15, 15, 192, 192>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase5(__gm__ float *out, __gm__ float *src, float scalar)
{
    runTMAXS<float, 7, 448, 7, 7, 448, 448>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase6(__gm__ float *out, __gm__ float *src, float scalar)
{
    runTMAXS<float, 256, 16, 256, 256, 16, 16>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase7(__gm__ float *out, __gm__ float *src, float scalar)
{
    runTMAXS<float, 32, 128, 32, 32, 64, 64>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase8(__gm__ aclFloat16 *out, __gm__ aclFloat16 *src, float scalar)
{
    runTMAXS<half, 63, 128, 63, 63, 64, 64>((__gm__ half*)out, (__gm__ half*)src, (half)scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase9(__gm__ int32_t *out, __gm__ int32_t *src, int32_t scalar)
{
    runTMAXS<int32_t, 31, 256, 31, 31, 128, 128>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase10(__gm__ int16_t *out, __gm__ int16_t *src, int16_t scalar)
{
    runTMAXS<int16_t, 15, 192, 15, 15, 192, 192>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase11(__gm__ float *out, __gm__ float *src, float scalar)
{
    runTMAXS<float, 7, 512, 7, 7, 448, 448>(out, src, scalar);
}
extern "C" __global__ AICORE void launchTMAXSCase12(__gm__ float *out, __gm__ float *src, float scalar)
{
    runTMAXS<float, 256, 32, 256, 256, 16, 16>(out, src, scalar);
}

template <uint32_t caseId>
void launchTMAXSTestCase(void *out, void *src, float scalar, aclrtStream stream) {
    switch(caseId) {
        case 1: {
            launchTMAXSCase1<<<1, nullptr, stream>>>((float *)out, (float *)src, scalar);
            break;
        }
        case 2: {
            launchTMAXSCase2<<<1, nullptr, stream>>>((aclFloat16 *)out, (aclFloat16 *)src, scalar);
            break;
        }
        case 3: {
            launchTMAXSCase3<<<1, nullptr, stream>>>((int32_t *)out, (int32_t *)src, scalar);
            break;
        }
        case 4: {
            launchTMAXSCase4<<<1, nullptr, stream>>>((int16_t *)out, (int16_t *)src, scalar);
            break;
        }
        case 5: {
            launchTMAXSCase5<<<1, nullptr, stream>>>((float *)out, (float *)src, scalar);
            break;
        }
        case 6: {
            launchTMAXSCase6<<<1, nullptr, stream>>>((float *)out, (float *)src, scalar);
            break;
        }
        case 7: {
            launchTMAXSCase7<<<1, nullptr, stream>>>((float *)out, (float *)src, scalar);
            break;
        }
        case 8: {
            launchTMAXSCase8<<<1, nullptr, stream>>>((aclFloat16 *)out, (aclFloat16 *)src, scalar);
            break;
        }
        case 9: {
            launchTMAXSCase9<<<1, nullptr, stream>>>((int32_t *)out, (int32_t *)src, scalar);
            break;
        }
        case 10: {
            launchTMAXSCase10<<<1, nullptr, stream>>>((int16_t *)out, (int16_t *)src, scalar);
            break;
        }
        case 11: {
            launchTMAXSCase11<<<1, nullptr, stream>>>((float *)out, (float *)src, scalar);
            break;
        }
        case 12: {
            launchTMAXSCase12<<<1, nullptr, stream>>>((float *)out, (float *)src, scalar);
            break;
        }
        default: {
        }
    }
}


template void launchTMAXSTestCase<1>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<2>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<3>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<4>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<5>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<6>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<7>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<8>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<9>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<10>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<11>(void *out, void *src, float scalar, aclrtStream stream);
template void launchTMAXSTestCase<12>(void *out, void *src, float scalar, aclrtStream stream);