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
#include <iostream>

using namespace std;
using namespace pto;


__global__ AICORE void vec_colsum_kernel_2d(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  bool v4 = false;
  unsigned v5 = 1;
  unsigned v6 = 0;
  int32_t v7 = 32;
  int32_t v8 = 1;
  int64_t v9 = 0;
  int64_t v10 = 4096;
  int64_t v11 = 8192;
  using T = float;
  unsigned v12 = (unsigned) v7;
  unsigned v13 = v6 * v12;
  unsigned v14 = v6 + v13;
  unsigned v15 = (unsigned) v8;
  unsigned v16 = v6 * v15;
  unsigned v17 = v14 + v16;
  __gm__ float* v18 = v1 + v17;
  using GTShape_4999647744 = pto::Shape<32, 32>;
  using GTStride_4999647744 = pto::Stride<32, 1>;
  GTShape_4999647744 v19 = GTShape_4999647744();
  GTStride_4999647744 v20 = GTStride_4999647744();
  using GT_4999647744 = GlobalTensor<float, GTShape_4999647744, GTStride_4999647744>;
  GT_4999647744 v21 = GT_4999647744(v18, v19, v20);
  unsigned v22 = (unsigned) v7;
  unsigned v23 = v6 * v22;
  unsigned v24 = v6 + v23;
  unsigned v25 = (unsigned) v8;
  unsigned v26 = v6 * v25;
  unsigned v27 = v24 + v26;
  __gm__ float* v28 = v2 + v27;
  using GTShape_4999647920 = pto::Shape<32, 32>;
  using GTStride_4999647920 = pto::Stride<32, 1>;
  GTShape_4999647920 v29 = GTShape_4999647920();
  GTStride_4999647920 v30 = GTStride_4999647920();
  using GT_4999647920 = GlobalTensor<float, GTShape_4999647920, GTStride_4999647920>;
  GT_4999647920 v31 = GT_4999647920(v28, v29, v30);
  unsigned v32 = (unsigned) v7;
  unsigned v33 = v6 * v32;
  unsigned v34 = v6 + v33;
  unsigned v35 = (unsigned) v8;
  unsigned v36 = v6 * v35;
  unsigned v37 = v34 + v36;
  __gm__ float* v38 = v3 + v37;
  using GTShape_4999648304 = pto::Shape<1, 32>;
  using GTStride_4999648304 = pto::Stride<32, 1>;
  GTShape_4999648304 v39 = GTShape_4999648304();
  GTStride_4999648304 v40 = GTStride_4999648304();
  using GT_4999648304 = GlobalTensor<float, GTShape_4999648304, GTStride_4999648304>;
  GT_4999648304 v41 = GT_4999648304(v38, v39, v40);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v42;
  TASSIGN(v42, v9);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v43;
  TASSIGN(v43, v10);
  Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null> v44;
  TASSIGN(v44, v11);
  TLOAD(v42, v21);
  TLOAD(v43, v31);
  TLOAD(v44, v41);
  TCOLSUM(v44, v42, v43, v4);
  TSTORE(v41, v44);
  return;
}

template <typename T, int cols, int src_row, int src_validRow, bool IsBinary>
__global__ AICORE void runTCOLSUM(__gm__ T __out__ *out, __gm__ T __in__ *src) {
    using DynDim2Shape = Shape<1, 1, 1, -1, -1>;
    using DynDim2Stride = pto::Stride<1, 1, -1, -1, 1>;
    using GlobalData = GlobalTensor<T, DynDim2Shape, DynDim2Stride>;
    GlobalData srcGlobal(src, DynDim2Shape(src_validRow, cols), DynDim2Stride(src_row, cols));
    GlobalData dstGlobal(out, DynDim2Shape(1, cols), DynDim2Stride(1, cols));

    using srcTileData = Tile<TileType::Vec, T, src_row, cols, BLayout::RowMajor, -1, -1>;
    using tmpTileData = Tile<TileType::Vec, T, src_row, cols, BLayout::RowMajor, -1, -1>;
    using dstTileData = Tile<TileType::Vec, T, 1, cols, BLayout::RowMajor, -1, -1>;
    srcTileData srcTile(src_validRow, cols);
    tmpTileData tmpTile(src_validRow / 2, cols);
    dstTileData dstTile(1, cols);
    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTile, 0x14000);
    TASSIGN(tmpTile, 0x28000);

    // 清除脏数据
    TLOAD(dstTile, dstGlobal);

    // 搬运数据
    TLOAD(srcTile, srcGlobal);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCOLSUM(dstTile, srcTile, tmpTile, IsBinary);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int cols, int src_row, int src_validRow, bool IsBinary>
void launchTCOLSUM(T *out, T *src, void *stream)
{
    cout << "launchTCOLSUM start!" << endl;

    runTCOLSUM<T, cols, src_row, src_validRow, IsBinary><<<1, nullptr, stream>>>(out, src);

    cout << "launchTCOLSUM end!" << endl;
}

template void launchTCOLSUM<int16_t, 16, 16, 8, false>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 16, 16, 8, false>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 16, 16, 8, false>(float *out, float *src, void *stream);
template void launchTCOLSUM<int16_t, 128, 16, 8, false>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 64, 16, 8, false>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 64, 16, 8, false>(float *out, float *src, void *stream);
template void launchTCOLSUM<int16_t, 512, 16, 8, false>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 256, 16, 8, false>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 256, 16, 8, false>(float *out, float *src, void *stream);
template void launchTCOLSUM<int16_t, 512, 16, 7, false>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 256, 32, 31, false>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 256, 32, 31, false>(float *out, float *src, void *stream);
template void launchTCOLSUM<float, 256, 16, 1, false>(float *out, float *src, void *stream);

template void launchTCOLSUM<int16_t, 16, 16, 8, true>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 16, 16, 8, true>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 16, 16, 8, true>(float *out, float *src, void *stream);
template void launchTCOLSUM<int16_t, 128, 16, 8, true>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 64, 16, 8, true>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 64, 16, 8, true>(float *out, float *src, void *stream);
template void launchTCOLSUM<int16_t, 512, 16, 8, true>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 256, 16, 8, true>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 256, 16, 8, true>(float *out, float *src, void *stream);
template void launchTCOLSUM<int16_t, 512, 16, 7, true>(int16_t *out, int16_t *src, void *stream);
template void launchTCOLSUM<int32_t, 256, 32, 31, true>(int32_t *out, int32_t *src, void *stream);
template void launchTCOLSUM<float, 256, 32, 31, true>(float *out, float *src, void *stream);
template void launchTCOLSUM<float, 256, 16, 1, true>(float *out, float *src, void *stream);