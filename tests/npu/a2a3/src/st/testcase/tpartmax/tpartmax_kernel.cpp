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


__global__ AICORE void partmax_kernel_2d(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  unsigned v4 = 1;
  unsigned v5 = 0;
  int32_t v6 = 32;
  int32_t v7 = 1;
  int64_t v8 = 0;
  int64_t v9 = 4096;
  int64_t v10 = 8192;
  using T = float;
  unsigned v11 = (unsigned) v6;
  unsigned v12 = v5 * v11;
  unsigned v13 = v5 + v12;
  unsigned v14 = (unsigned) v7;
  unsigned v15 = v5 * v14;
  unsigned v16 = v13 + v15;
  __gm__ float* v17 = v1 + v16;
  using GTShape_4973704096 = pto::Shape<32, 32>;
  using GTStride_4973704096 = pto::Stride<32, 1>;
  GTShape_4973704096 v18 = GTShape_4973704096();
  GTStride_4973704096 v19 = GTStride_4973704096();
  using GT_4973704096 = GlobalTensor<float, GTShape_4973704096, GTStride_4973704096>;
  GT_4973704096 v20 = GT_4973704096(v17, v18, v19);
  unsigned v21 = (unsigned) v6;
  unsigned v22 = v5 * v21;
  unsigned v23 = v5 + v22;
  unsigned v24 = (unsigned) v7;
  unsigned v25 = v5 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_4973704656 = pto::Shape<32, 32>;
  using GTStride_4973704656 = pto::Stride<32, 1>;
  GTShape_4973704656 v28 = GTShape_4973704656();
  GTStride_4973704656 v29 = GTStride_4973704656();
  using GT_4973704656 = GlobalTensor<float, GTShape_4973704656, GTStride_4973704656>;
  GT_4973704656 v30 = GT_4973704656(v27, v28, v29);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v31;
  TASSIGN(v31, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v32;
  TASSIGN(v32, v9);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v33;
  TASSIGN(v33, v10);
  TLOAD(v31, v20);
  TLOAD(v32, v30);
  TPARTMAX(v33, v31, v32);
  unsigned v34 = (unsigned) v6;
  unsigned v35 = v5 * v34;
  unsigned v36 = v5 + v35;
  unsigned v37 = (unsigned) v7;
  unsigned v38 = v5 * v37;
  unsigned v39 = v36 + v38;
  __gm__ float* v40 = v3 + v39;
  using GTShape_4973705072 = pto::Shape<32, 32>;
  using GTStride_4973705072 = pto::Stride<32, 1>;
  GTShape_4973705072 v41 = GTShape_4973705072();
  GTStride_4973705072 v42 = GTStride_4973705072();
  using GT_4973705072 = GlobalTensor<float, GTShape_4973705072, GTStride_4973705072>;
  GT_4973705072 v43 = GT_4973705072(v40, v41, v42);
  TSTORE(v43, v33);
  return;
}

template <typename T,
    int kGRowsD_, int kGColsD_, int kGRowsS0_, int kGColsS0_, int kGRowsS1_, int kGColsS1_,
    int kTRowsD_, int kTColsD_, int kTRowsS0_, int kTColsS0_, int kTRowsS1_, int kTColsS1_>
__global__ AICORE void runTPartMax(__gm__ T __out__ *out, __gm__ T __in__ *src0, __gm__ T __in__ *src1)
{
    using DynShapeDim4 = pto::Shape<-1, -1, -1, -1, -1>;
    using DynStridDim4 = pto::Stride<-1, -1, -1, -1, -1>;
    using GlobalData = GlobalTensor<T, DynShapeDim4, DynStridDim4>;
    using dstTileData = Tile<TileType::Vec, T, kTRowsD_, kTColsD_, BLayout::RowMajor, -1, -1>;
    using src0TileData = Tile<TileType::Vec, T, kTRowsS0_, kTColsS0_, BLayout::RowMajor, -1, -1>;
    using src1TileData = Tile<TileType::Vec, T, kTRowsS1_, kTColsS1_, BLayout::RowMajor, -1, -1>;
    dstTileData dstTile(kGRowsD_, kGColsD_);
    src0TileData src0Tile(kGRowsS0_, kGColsS0_);
    src1TileData src1Tile(kGRowsS1_, kGColsS1_);
    constexpr unsigned src0Offset = kTRowsD_ * kTColsD_;
    constexpr unsigned src1Offset = src0Offset + kTRowsS0_ * kTColsS0_;
    constexpr unsigned blockDataElems = src1Offset + kTRowsS1_ * kTColsS1_;
    TASSIGN(dstTile, (blockDataElems * block_idx) * sizeof(T));
    TASSIGN(src0Tile, (blockDataElems * block_idx + src0Offset) * sizeof(T));
    TASSIGN(src1Tile, (blockDataElems * block_idx + src1Offset) * sizeof(T));
    GlobalData dstGlobal(out + kTRowsD_ * kTColsD_ * block_idx,
        Shape(1, 1, 1, kGRowsD_, kGColsD_), pto::Stride(1, 1, kGRowsD_, kGColsD_, 1));
    GlobalData src0Global(src0 + kTRowsS0_ * kTColsS0_ * block_idx,
        Shape(1, 1, 1, kGRowsS0_, kGColsS0_), pto::Stride(1, 1, kGRowsS0_, kGColsS0_, 1));
    GlobalData src1Global(src1 + kTRowsS1_ * kTColsS1_ * block_idx,
        Shape(1, 1, 1, kGRowsS1_, kGColsS1_), pto::Stride(1, 1, kGRowsS1_, kGColsS1_, 1));

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TPARTMAX<dstTileData, src0TileData, src1TileData>(dstTile, src0Tile, src1Tile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T,
    int kGRowsD_, int kGColsD_, int kGRowsS0_, int kGColsS0_, int kGRowsS1_, int kGColsS1_,
    int kTRowsD_, int kTColsD_, int kTRowsS0_, int kTColsS0_, int kTRowsS1_, int kTColsS1_>
void LaunchTPartMax(T *out, T *src0, T *src1, aclrtStream stream)
{
    runTPartMax<T, kGRowsD_, kGColsD_, kGRowsS0_, kGColsS0_, kGRowsS1_, kGColsS1_,
        kTRowsD_, kTColsD_, kTRowsS0_, kTColsS0_, kTRowsS1_, kTColsS1_><<<1, nullptr, stream>>>(out, src0, src1);
}

template void LaunchTPartMax<float, 16, 32, 16, 16, 16, 32, 16, 32, 16, 16, 16, 32>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 22, 32, 22, 32, 16, 32, 22, 32, 22, 32, 16, 32>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 22, 40, 22, 40, 22, 32, 22, 40, 22, 40, 22, 32>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 22, 40, 22, 40, 8, 40, 22, 40, 22, 40, 8, 40>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 64, 128, 64, 128, 64, 128, 64, 128, 64, 128, 64, 128>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 16, 32, 16, 0, 16, 32, 16, 32, 16, 8, 16, 32>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 16, 32, 0, 32, 16, 32, 16, 32, 8, 32, 16, 32>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 16, 32, 16, 32, 16, 0, 16, 32, 16, 32, 16, 8>(float *out, float *src0,
    float *src1, aclrtStream stream);
template void LaunchTPartMax<float, 16, 32, 16, 32, 0, 32, 16, 32, 16, 32, 8, 32>(float *out, float *src0,
    float *src1, aclrtStream stream);
