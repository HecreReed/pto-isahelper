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


__global__ AICORE void shr_kernel_2d(__gm__ int32_t* v1, __gm__ int32_t* v2) {
  unsigned v3 = 1;
  unsigned v4 = 0;
  int32_t v5 = 32;
  int32_t v6 = 1;
  int64_t v7 = 0;
  int64_t v8 = 4096;
  int64_t v9 = 8192;
  using T = float;
  unsigned v10 = (unsigned) v5;
  unsigned v11 = v4 * v10;
  unsigned v12 = v4 + v11;
  unsigned v13 = (unsigned) v6;
  unsigned v14 = v4 * v13;
  unsigned v15 = v12 + v14;
  __gm__ int32_t* v16 = v1 + v15;
  using GTShape_5467651040 = pto::Shape<32, 32>;
  using GTStride_5467651040 = pto::Stride<32, 1>;
  GTShape_5467651040 v17 = GTShape_5467651040();
  GTStride_5467651040 v18 = GTStride_5467651040();
  using GT_5467651040 = GlobalTensor<int32_t, GTShape_5467651040, GTStride_5467651040>;
  GT_5467651040 v19 = GT_5467651040(v16, v17, v18);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v7);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v21;
  TASSIGN(v21, v8);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v22;
  TASSIGN(v22, v9);
  TLOAD(v20, v19);
  TLOAD(v21, v19);
  TSHR(v22, v20, v21);
  unsigned v23 = (unsigned) v5;
  unsigned v24 = v4 * v23;
  unsigned v25 = v4 + v24;
  unsigned v26 = (unsigned) v6;
  unsigned v27 = v4 * v26;
  unsigned v28 = v25 + v27;
  __gm__ int32_t* v29 = v2 + v28;
  using GTShape_5467652640 = pto::Shape<32, 32>;
  using GTStride_5467652640 = pto::Stride<32, 1>;
  GTShape_5467652640 v30 = GTShape_5467652640();
  GTStride_5467652640 v31 = GTStride_5467652640();
  using GT_5467652640 = GlobalTensor<int32_t, GTShape_5467652640, GTStride_5467652640>;
  GT_5467652640 v32 = GT_5467652640(v29, v30, v31);
  TSTORE(v32, v22);
  return;
}

template <typename T, int kTRows_, int kTCols_, int vRows, int vCols>
__global__ AICORE void runTShr( __gm__ T __out__ *out, __gm__ T __in__ *src0,  __gm__ T __in__ *src1) {
    using DynShapeDim5 = Shape<1, 1, 1, vRows, vCols>;
    using DynStridDim5 = pto::Stride<1, 1, 1, vCols, 1>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    TileData src0Tile(vRows, vCols);
    TileData src1Tile(vRows, vCols);
    TileData dstTile(vRows, vCols);
    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, 0x10000);
    TASSIGN(dstTile, 0x20000);

    GlobalData src0Global(src0);
    GlobalData src1Global(src1);
    GlobalData dstGlobal(out);

    Event<Op::TLOAD, Op::TSHR> event0;
    Event<Op::TSHR, Op::TSTORE_VEC> event1;

    TLOAD(src0Tile, src0Global);
    event0 = TLOAD(src1Tile, src1Global);
    event1 = TSHR(dstTile, src0Tile, src1Tile, event0);
    TSTORE(dstGlobal, dstTile, event1);
    out = dstGlobal.data();
}

template <typename T, int kTRows_, int kTCols_, int vRows, int vCols>
void LaunchTShr(T *out, T *src0, T *src1, void *stream)
{
    runTShr<T, kTRows_, kTCols_, vRows, vCols><<<1, nullptr, stream>>>(out, src0, src1);
}

template void LaunchTShr<uint16_t, 64, 64, 64, 64>(uint16_t *out, uint16_t *src0, uint16_t *src1, void *stream);
template void LaunchTShr<uint16_t, 64, 64, 63, 63>(uint16_t *out, uint16_t *src0, uint16_t *src1, void *stream);
template void LaunchTShr<uint16_t, 1, 16384, 1, 16384>(uint16_t *out, uint16_t *src0, uint16_t *src1, void *stream);
template void LaunchTShr<uint16_t, 2048, 16, 2048, 16>(uint16_t *out, uint16_t *src0, uint16_t *src1, void *stream);
template void LaunchTShr<uint8_t, 32, 32, 32, 32>(uint8_t *out, uint8_t *src0, uint8_t *src1, void *stream);
template void LaunchTShr<uint32_t, 8, 8, 8, 8>(uint32_t *out, uint32_t *src0, uint32_t *src1, void *stream);
template void LaunchTShr<int8_t, 32, 32, 32, 32>(int8_t *out, int8_t *src0, int8_t *src1, void *stream);
template void LaunchTShr<int16_t, 16, 16, 16, 16>(int16_t *out, int16_t *src0, int16_t *src1, void *stream);
template void LaunchTShr<int32_t, 8, 8, 8, 8>(int32_t *out, int32_t *src0, int32_t *src1, void *stream);