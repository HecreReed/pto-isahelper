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


__global__ AICORE void XorS_kernel_2d(__gm__ int32_t* v1, __gm__ int32_t* v2) {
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
  using GTShape_5065018864 = pto::Shape<32, 32>;
  using GTStride_5065018864 = pto::Stride<32, 1>;
  GTShape_5065018864 v17 = GTShape_5065018864();
  GTStride_5065018864 v18 = GTStride_5065018864();
  using GT_5065018864 = GlobalTensor<int32_t, GTShape_5065018864, GTStride_5065018864>;
  GT_5065018864 v19 = GT_5065018864(v16, v17, v18);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v8);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v21;
  TASSIGN(v21, v9);
  TLOAD(v20, v19);
  TXORS(v21, v20, v5);
  unsigned v22 = (unsigned) v6;
  unsigned v23 = v4 * v22;
  unsigned v24 = v4 + v23;
  unsigned v25 = (unsigned) v7;
  unsigned v26 = v4 * v25;
  unsigned v27 = v24 + v26;
  __gm__ int32_t* v28 = v2 + v27;
  using GTShape_5064998624 = pto::Shape<32, 32>;
  using GTStride_5064998624 = pto::Stride<32, 1>;
  GTShape_5064998624 v29 = GTShape_5064998624();
  GTStride_5064998624 v30 = GTStride_5064998624();
  using GT_5064998624 = GlobalTensor<int32_t, GTShape_5064998624, GTStride_5064998624>;
  GT_5064998624 v31 = GT_5064998624(v28, v29, v30);
  TSTORE(v31, v21);
  return;
}

template <typename T, int dstTileH, int dstTileW, int srcTileH, int srcTileW, int vRows, int vCols>
__global__ AICORE void runTXorS( __gm__ T __out__ *out, __gm__ T __in__ *src0, T scalar) {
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
    TileDataSrc srcTile(vRows, vCols);
    TileDataDst tmpTile(vRows, vCols);

    size_t dstSize = sizeof(T) * dstTileH * dstTileW;
    size_t srcSize = sizeof(T) * srcTileH * srcTileW;
    size_t srcOffset = dstSize;
    size_t tmpOffset = srcOffset + srcSize;
    TASSIGN(dstTile, 0x0);
    TASSIGN(srcTile, srcOffset);
    TASSIGN(tmpTile, tmpOffset);

    TLOAD(srcTile, src0Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TXORS(dstTile, srcTile, scalar, tmpTile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int dstTileH, int dstTileW, int srcTileH, int srcTileW, int vRows, int vCols>
void LaunchTXorS(T *out, T *src, T scalar, void *stream)
{
    runTXorS<T, dstTileH, dstTileW, srcTileH, srcTileW, vRows, vCols><<<1, nullptr, stream>>>(out, src, scalar);
}

template void LaunchTXorS<int16_t, 64, 64, 64, 64, 64, 64>
    (int16_t *out, int16_t *src, int16_t scalar, void *stream);
template void LaunchTXorS<int16_t, 32, 128, 32, 128, 32, 128>
    (int16_t *out, int16_t *src, int16_t scalar, void *stream);
template void LaunchTXorS<int16_t, 32, 112, 32, 128, 32, 111>
    (int16_t *out, int16_t *src, int16_t scalar, void *stream);
template void LaunchTXorS<uint16_t, 64, 64, 64, 64, 64, 64>
    (uint16_t *out, uint16_t *src, uint16_t scalar, void *stream);
template void LaunchTXorS<uint16_t, 32, 128, 32, 128, 32, 128>
    (uint16_t *out, uint16_t *src, uint16_t scalar, void *stream);
template void LaunchTXorS<uint16_t, 32, 112, 32, 128, 32, 111>
    (uint16_t *out, uint16_t *src, uint16_t scalar, void *stream);
