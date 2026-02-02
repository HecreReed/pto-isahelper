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
#include "acl/acl.h"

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
  using GTShape_5694846160 = pto::Shape<32, 32>;
  using GTStride_5694846160 = pto::Stride<32, 1>;
  GTShape_5694846160 v17 = GTShape_5694846160();
  GTStride_5694846160 v18 = GTStride_5694846160();
  using GT_5694846160 = GlobalTensor<float, GTShape_5694846160, GTStride_5694846160>;
  GT_5694846160 v19 = GT_5694846160(v16, v17, v18);
  unsigned v20 = (unsigned) v6;
  unsigned v21 = v4 * v20;
  unsigned v22 = v4 + v21;
  unsigned v23 = (unsigned) v7;
  unsigned v24 = v4 * v23;
  unsigned v25 = v22 + v24;
  __gm__ float* v26 = v2 + v25;
  using GTShape_5694846336 = pto::Shape<32, 32>;
  using GTStride_5694846336 = pto::Stride<32, 1>;
  GTShape_5694846336 v27 = GTShape_5694846336();
  GTStride_5694846336 v28 = GTStride_5694846336();
  using GT_5694846336 = GlobalTensor<float, GTShape_5694846336, GTStride_5694846336>;
  GT_5694846336 v29 = GT_5694846336(v26, v27, v28);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v30;
  TASSIGN(v30, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v31;
  TASSIGN(v31, v9);
  TLOAD(v30, v19);
  TLOAD(v31, v29);
  TMINS(v31, v30, v5);
  TSTORE(v29, v31);
  return;
}

#define PAD_VALUE_NULL (-100)
#define PAD_VALUE_MAX (1)
#define PAD_VALUE_MIN (-1)

template <typename T, int TRows, int TCols, int vRows, int vCols, int paddingValueType>
struct TileDataSelector;

template <typename T, int TRows, int TCols, int vRows, int vCols>
struct TileDataSelector<T, TRows, TCols, vRows, vCols ,PAD_VALUE_NULL> {
    using Type =
        Tile<TileType::Vec, T, TRows, TCols, BLayout::RowMajor, vRows, vCols, SLayout::NoneBox, 512, PadValue::Null>;
};

template <typename T, int TRows, int TCols, int vRows, int vCols>
struct TileDataSelector<T, TRows, TCols, vRows, vCols, PAD_VALUE_MIN> {
    using Type =
        Tile<TileType::Vec, T, TRows, TCols, BLayout::RowMajor, vRows, vCols, SLayout::NoneBox, 512, PadValue::Min>;
};

template <typename T, int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW,
          int vRows, int vCols, int padValueType>
__global__ AICORE void runTMins(__gm__ T __out__ *out, __gm__ T __in__ *src0, __gm__ T __in__ *src1) {
    using DynShape = pto::Shape<-1, -1, -1, -1, -1>;
    using DynStride = pto::Stride<-1, -1, -1, -1, -1>;
    using GlobalData = GlobalTensor<T, DynShape, DynStride>;
    
    GlobalData dstGlobal(out, pto::Shape(1, 1, 1, vRows, vCols), pto::Stride(1, 1, 1, dstTileW, 1));
    GlobalData src0Global(src0, pto::Shape(1, 1, 1, vRows, vCols), pto::Stride(1, 1, 1, src0TileW, 1));
    GlobalData src1Global(src1, pto::Shape(1, 1, 1, vRows, vCols), pto::Stride(1, 1, 1, src1TileW, 1));
    TASSIGN(dstGlobal, out);
    TASSIGN(src0Global, src0);
    TASSIGN(src1Global, src1);

    using TileDataDst = typename TileDataSelector<T, dstTileH, dstTileW, vRows, vCols, padValueType>::Type;
    using TileDataSrc0 = typename TileDataSelector<T, src0TileH, src0TileW, vRows, vCols, padValueType>::Type;
    using TileDataSrc1 = typename TileDataSelector<T, src1TileH, src1TileW, vRows, vCols, padValueType>::Type;

    TileDataSrc0 src0Tile;
    TileDataSrc1 src1Tile;
    TileDataDst dstTile;
    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, 0x10000);
    TASSIGN(dstTile, 0x20000);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TMIN(dstTile, src0Tile, src1Tile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW, int vRows,
    int vCols, int padValueType>
void LaunchTMins(T *out, T *src0, T *src1, void *stream)
{
    if constexpr ( std::is_same_v<T, aclFloat16> ) {
        runTMins<half, dstTileH, dstTileW, src0TileH, src0TileW, src1TileH, src1TileW, vRows, vCols, padValueType>
            <<<1, nullptr, stream>>>((half *)(out), (half *)(src0), (half *)(src1));
    } else {
        runTMins<T, dstTileH, dstTileW, src0TileH, src0TileW, src1TileH, src1TileW, vRows, vCols, padValueType>
            <<<1, nullptr, stream>>>(out, src0, src1);
    }
}

template void LaunchTMins<float, 64, 64, 64, 64, 64, 64, 64, 64, PAD_VALUE_NULL>(
    float *out, float *src0, float *src1, void *stream);
template void LaunchTMins<int32_t, 64, 64, 64, 64, 64, 64, 64, 64, PAD_VALUE_NULL>(
    int32_t *out, int32_t *src0, int32_t *src1, void *stream);
template void LaunchTMins<aclFloat16, 64, 64, 64, 64, 64, 64, 64, 64, PAD_VALUE_NULL>(
    aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTMins<int16_t, 64, 64, 64, 64, 64, 64, 64, 64, PAD_VALUE_NULL>(
    int16_t *out, int16_t *src0, int16_t *src1, void *stream);
template void LaunchTMins<float, 60, 128, 64, 64, 60, 128, 60, 60, PAD_VALUE_MIN>(
    float *out, float *src0, float *src1, void *stream);
template void LaunchTMins<int32_t, 60, 128, 64, 64, 60, 128, 60, 60, PAD_VALUE_MIN>(
    int32_t *out, int32_t *src0, int32_t *src1, void *stream);
template void LaunchTMins<aclFloat16, 1, 3600, 2, 4096, 1, 3600, 1, 3600, PAD_VALUE_MIN>(
    aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTMins<int16_t, 16, 256, 20, 512, 16, 256, 16, 200, PAD_VALUE_MIN>(
    int16_t *out, int16_t *src0, int16_t *src1, void *stream);