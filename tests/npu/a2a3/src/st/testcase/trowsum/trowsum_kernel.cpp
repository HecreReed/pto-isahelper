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


__global__ AICORE void rowsum_kernel_2d(__gm__ float* v1, __gm__ float* v2) {
  unsigned v3 = 1;
  unsigned v4 = 0;
  int32_t v5 = 32;
  int32_t v6 = 1;
  int64_t v7 = 0;
  int64_t v8 = 4096;
  using T = float;
  unsigned v9 = (unsigned) v5;
  unsigned v10 = v4 * v9;
  unsigned v11 = v4 + v10;
  unsigned v12 = (unsigned) v6;
  unsigned v13 = v4 * v12;
  unsigned v14 = v11 + v13;
  __gm__ float* v15 = v1 + v14;
  using GTShape_5602778768 = pto::Shape<32, 32>;
  using GTStride_5602778768 = pto::Stride<32, 1>;
  GTShape_5602778768 v16 = GTShape_5602778768();
  GTStride_5602778768 v17 = GTStride_5602778768();
  using GT_5602778768 = GlobalTensor<float, GTShape_5602778768, GTStride_5602778768>;
  GT_5602778768 v18 = GT_5602778768(v15, v16, v17);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v19;
  TASSIGN(v19, v7);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v8);
  TLOAD(v19, v18);
  TROWSUM(v20, v19);
  unsigned v21 = (unsigned) v5;
  unsigned v22 = v4 * v21;
  unsigned v23 = v4 + v22;
  unsigned v24 = (unsigned) v6;
  unsigned v25 = v4 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_5602780288 = pto::Shape<32, 32>;
  using GTStride_5602780288 = pto::Stride<32, 1>;
  GTShape_5602780288 v28 = GTShape_5602780288();
  GTStride_5602780288 v29 = GTStride_5602780288();
  using GT_5602780288 = GlobalTensor<float, GTShape_5602780288, GTStride_5602780288>;
  GT_5602780288 v30 = GT_5602780288(v27, v28, v29);
  TSTORE(v30, v20);
  return;
}

template <typename T, int row, int validRow, int srcCol, int srcValidCol, int dstCol>
PTO_INTERNAL void runTRowSum(__gm__ T __out__ *out, __gm__ T __in__ *src) {
  using DynDim2Shape = Shape<1, 1, 1, -1, -1>;
  using DynDim2StrideSrc = pto::Stride<1, 1, -1, -1, 1>;
  using DynDim2StrideDst = pto::Stride<1, 1, 1, -1, -1>;

  using GlobalDataSrc = GlobalTensor<T, DynDim2Shape, DynDim2StrideSrc>;
  using GlobalDataDst = GlobalTensor<T, DynDim2Shape, DynDim2StrideDst>;
  GlobalDataSrc srcGlobal(src, DynDim2Shape(validRow, srcValidCol),
                          DynDim2StrideSrc(row, srcCol));
  GlobalDataDst dstGlobal(out, DynDim2Shape(validRow, dstCol),
                          DynDim2StrideDst(dstCol, row));
  using srcTileData =
      Tile<TileType::Vec, T, row, srcCol, BLayout::RowMajor, -1, -1>;
  using dstTileData =
      Tile<TileType::Vec, T, row, 16, BLayout::RowMajor, -1, -1>;
  srcTileData srcTile(validRow, srcValidCol);
  srcTileData tmpTile(validRow, srcValidCol);
  dstTileData dstTile(validRow, dstCol);
  TASSIGN(srcTile, 0x0);
  TASSIGN(tmpTile, row * srcCol * sizeof(T));
  TASSIGN(dstTile, 2 * row * srcCol * sizeof(T));

  // 搬运数据
  TLOAD(srcTile, srcGlobal);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWSUM(dstTile, srcTile, tmpTile);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(dstGlobal, dstTile);
}

template <typename T, int row, int validRow, int srcCol, int srcValidCol,
          int dstCol>
PTO_INTERNAL void runTRowSumDNDst(__gm__ T *out, __gm__ T *src) {
  using ValidSrcShape = TileShape2D<T, validRow, srcValidCol>;
  using NDSrcShape = BaseShape2D<T, row, srcCol>;
  using GlobalDataSrc = GlobalTensor<T, ValidSrcShape, NDSrcShape>;
  GlobalDataSrc srcGlobal(src);

  using ValidDstShape = TileShape2D<T, dstCol, validRow>;
  using NDDstShape = BaseShape2D<T, row, dstCol>;
  using GlobalDataDst = GlobalTensor<T, ValidDstShape, NDDstShape>;
  GlobalDataDst dstGlobal(out);

  using srcTileData =
      Tile<TileType::Vec, T, row, srcCol, BLayout::RowMajor, row, srcCol>;
  using dstTileDataDN =
      Tile<TileType::Vec, T, row, 1, BLayout::ColMajor, row, 1>;
  srcTileData srcTile;
  srcTileData tmpTile;
  dstTileDataDN dstTile;
  TASSIGN(srcTile, 0x0);
  TASSIGN(tmpTile, row * srcCol * sizeof(T));
  TASSIGN(dstTile, 2 * row * srcCol * sizeof(T));

  // 搬运数据
  TLOAD(srcTile, srcGlobal);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TROWSUM(dstTile, srcTile, tmpTile);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  using dstTileDataND =
      Tile<TileType::Vec, T, 1, row, BLayout::RowMajor, 1, row>;
  dstTileDataND dstTileND;
  TRESHAPE(dstTileND, dstTile);
  TSTORE(dstGlobal, dstTileND);
}


extern "C" __global__ AICORE void launchTROWSUMCase1(__gm__ float *out, __gm__ float *src)
{
    runTRowSum<float, 127, 127, 64, 63, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase2(__gm__ float *out, __gm__ float *src)
{
    runTRowSum<float, 63, 63, 64, 64, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase3(__gm__ float *out, __gm__ float *src)
{
    runTRowSum<float, 31, 31, 128, 127, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase4(__gm__ float *out, __gm__ float *src)
{
    runTRowSum<float, 15, 15, 192, 192, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase5(__gm__ float *out, __gm__ float *src)
{
    runTRowSum<float, 7, 7, 448, 447, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase6(__gm__ half *out, __gm__ half *src)
{
    runTRowSum<half, 256, 256, 16, 15, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase7(__gm__ float *out, __gm__ float *src)
{
    runTRowSumDNDst<float, 64, 64, 128, 128, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase8(__gm__ float *out, __gm__ float *src)
{
    runTRowSumDNDst<float, 32, 32, 256, 256, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase9(__gm__ float *out, __gm__ float *src)
{
    runTRowSumDNDst<float, 16, 16, 512, 512, 1>(out, src);
}
extern "C" __global__ AICORE void launchTROWSUMCase10(__gm__ float *out, __gm__ float *src)
{
    runTRowSumDNDst<float, 8, 8, 1024, 1024, 1>(out, src);
}


template <uint32_t caseId>
void launchTROWSUMTestCase(void *out, void *src, aclrtStream stream) {
    switch (caseId) {
        case 1: {
            launchTROWSUMCase1<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 2: {
            launchTROWSUMCase2<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 3: {
            launchTROWSUMCase3<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 4: {
            launchTROWSUMCase4<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 5: {
            launchTROWSUMCase5<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 6: {
            launchTROWSUMCase6<<<1, nullptr, stream>>>((half *)out, (half *)src);
            break;
        }
        case 7: {
            launchTROWSUMCase7<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 8: {
            launchTROWSUMCase8<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 9: {
            launchTROWSUMCase9<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        case 10: {
            launchTROWSUMCase10<<<1, nullptr, stream>>>((float *)out, (float *)src);
            break;
        }
        default: {
        }
    }
}

template void launchTROWSUMTestCase<1>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<2>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<3>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<4>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<5>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<6>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<7>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<8>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<9>(void *out, void *src, aclrtStream stream);
template void launchTROWSUMTestCase<10>(void *out, void *src, aclrtStream stream);