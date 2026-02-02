/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/common/constants.hpp>
#include "acl/acl.h"

using namespace pto;


__global__ AICORE void ors_kernel_2d(__gm__ int32_t* v1, __gm__ int32_t* v2) {
  unsigned v3 = 1;
  unsigned v4 = 0;
  int32_t v5 = 88;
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
  __gm__ int32_t* v16 = v1 + v15;
  using GTShape_5015605744 = pto::Shape<32, 32>;
  using GTStride_5015605744 = pto::Stride<32, 1>;
  GTShape_5015605744 v17 = GTShape_5015605744();
  GTStride_5015605744 v18 = GTStride_5015605744();
  using GT_5015605744 = GlobalTensor<int32_t, GTShape_5015605744, GTStride_5015605744>;
  GT_5015605744 v19 = GT_5015605744(v16, v17, v18);
  unsigned v20 = (unsigned) v6;
  unsigned v21 = v4 * v20;
  unsigned v22 = v4 + v21;
  unsigned v23 = (unsigned) v7;
  unsigned v24 = v4 * v23;
  unsigned v25 = v22 + v24;
  __gm__ int32_t* v26 = v2 + v25;
  using GTShape_5015606992 = pto::Shape<32, 32>;
  using GTStride_5015606992 = pto::Stride<32, 1>;
  GTShape_5015606992 v27 = GTShape_5015606992();
  GTStride_5015606992 v28 = GTStride_5015606992();
  using GT_5015606992 = GlobalTensor<int32_t, GTShape_5015606992, GTStride_5015606992>;
  GT_5015606992 v29 = GT_5015606992(v26, v27, v28);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v30;
  TASSIGN(v30, v8);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v31;
  TASSIGN(v31, v9);
  TLOAD(v30, v19);
  TORS(v31, v30, v5);
  TSTORE(v29, v31);
  return;
}

template <typename T, int dstTileH, int dstTileW, int srcTileH, int srcTileW, int vRows, int vCols>
__global__ AICORE void runTOrS( __gm__ T __out__ *out, __gm__ T __in__ *src0, T scalar) {
    using DynShape = pto::Shape<-1, -1, -1, -1, -1>;
    using DynStride = pto::Stride<-1, -1, -1, -1, -1>;
    using GlobalData = GlobalTensor<T, DynShape, DynStride>;
    GlobalData dstGlobal(out, pto::Shape(1, 1, 1, vRows, vCols),
        pto::Stride(dstTileH * dstTileW, dstTileH * dstTileW, dstTileH * dstTileW, dstTileW, 1));
    GlobalData src0Global(src0, pto::Shape(1, 1, 1, vRows, vCols),
        pto::Stride(srcTileH * srcTileW, srcTileH * srcTileW, srcTileH * srcTileW, srcTileW, 1));

    using TileDataDst = Tile<TileType::Vec, T, dstTileH, dstTileW, BLayout::RowMajor, -1, -1>;
    using TileDataSrc = Tile<TileType::Vec, T, srcTileH, srcTileW, BLayout::RowMajor, -1, -1>;
    TileDataDst dstTile(vRows, vCols);
    TileDataSrc src0Tile(vRows, vCols);
    TASSIGN(src0Tile, 0x0);
    TASSIGN(dstTile, 0x20000);

    TLOAD(src0Tile, src0Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TORS(dstTile, src0Tile, scalar);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int dstTileH, int dstTileW, int srcTileH, int srcTileW, int vRows, int vCols>
void LaunchTOrS(T *out, T *src, T scalar, void *stream)
{
    runTOrS<T, dstTileH, dstTileW, srcTileH, srcTileW, vRows, vCols><<<1, nullptr, stream>>>(out, src, scalar);
}

template void LaunchTOrS<int16_t, 64, 64, 64, 64, 64, 64>
    (int16_t *out, int16_t *src, int16_t scalar, void *stream);
template void LaunchTOrS<int16_t, 32, 128, 32, 128, 32, 128>
    (int16_t *out, int16_t *src, int16_t scalar, void *stream);
template void LaunchTOrS<int16_t, 32, 112, 32, 128, 32, 111>
    (int16_t *out, int16_t *src, int16_t scalar, void *stream);
template void LaunchTOrS<uint16_t, 64, 64, 64, 64, 64, 64>
    (uint16_t *out, uint16_t *src, uint16_t scalar, void *stream);
template void LaunchTOrS<uint16_t, 32, 128, 32, 128, 32, 128>
    (uint16_t *out, uint16_t *src, uint16_t scalar, void *stream);
template void LaunchTOrS<uint16_t, 32, 112, 32, 128, 32, 111>
    (uint16_t *out, uint16_t *src, uint16_t scalar, void *stream);
