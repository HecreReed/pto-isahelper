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


__global__ AICORE void vec_cmp_kernel_2d(__gm__ float* v1, __gm__ float* v2, __gm__ int32_t* v3) {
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
  using GTShape_5081776592 = pto::Shape<32, 32>;
  using GTStride_5081776592 = pto::Stride<32, 1>;
  GTShape_5081776592 v18 = GTShape_5081776592();
  GTStride_5081776592 v19 = GTStride_5081776592();
  using GT_5081776592 = GlobalTensor<float, GTShape_5081776592, GTStride_5081776592>;
  GT_5081776592 v20 = GT_5081776592(v17, v18, v19);
  unsigned v21 = (unsigned) v6;
  unsigned v22 = v5 * v21;
  unsigned v23 = v5 + v22;
  unsigned v24 = (unsigned) v7;
  unsigned v25 = v5 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_5081777216 = pto::Shape<32, 32>;
  using GTStride_5081777216 = pto::Stride<32, 1>;
  GTShape_5081777216 v28 = GTShape_5081777216();
  GTStride_5081777216 v29 = GTStride_5081777216();
  using GT_5081777216 = GlobalTensor<float, GTShape_5081777216, GTStride_5081777216>;
  GT_5081777216 v30 = GT_5081777216(v27, v28, v29);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v31;
  TASSIGN(v31, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v32;
  TASSIGN(v32, v9);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v33;
  TASSIGN(v33, v10);
  TLOAD(v31, v20);
  TLOAD(v32, v30);
  __ub__ int32_t* v34 = TCMP(pto::CmpMode::EQ);
  unsigned v35 = (unsigned) v6;
  unsigned v36 = v5 * v35;
  unsigned v37 = v5 + v36;
  unsigned v38 = (unsigned) v7;
  unsigned v39 = v5 * v38;
  unsigned v40 = v37 + v39;
  __gm__ int32_t* v41 = v3 + v40;
  using GTShape_5081776032 = pto::Shape<32, 32>;
  using GTStride_5081776032 = pto::Stride<32, 1>;
  GTShape_5081776032 v42 = GTShape_5081776032();
  GTStride_5081776032 v43 = GTStride_5081776032();
  using GT_5081776032 = GlobalTensor<int32_t, GTShape_5081776032, GTStride_5081776032>;
  GT_5081776032 v44 = GT_5081776032(v41, v42, v43);
  TSTORE(v44, v33);
  return;
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_, CmpMode cmpMode>
__global__ AICORE void runTCmp( __gm__ uint8_t __out__ *out, __gm__ T __in__ *src0, __gm__ T __in__ *src1) {
    using DynShapeDim5 = Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim5 = pto::Stride<1, 1, 1, kGCols_, 1>;
    using GlobalData_src = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using GlobalData_dst = GlobalTensor<uint8_t, DynShapeDim5, DynStridDim5>;
    using TileData_src = Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    using TileData_dst = Tile<TileType::Vec, uint8_t, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;

    TileData_src src0Tile(kTRows_, kTCols_);
    TileData_src src1Tile(kTRows_, kTCols_);
    TileData_dst dstTile(kTRows_, kTCols_ / 8);

    TASSIGN(src0Tile, 0x0 + 0x400 * block_idx);
    TASSIGN(src1Tile, 0x8000 + 0x400 * block_idx);
    TASSIGN(dstTile, 0x16000 + 0x400 * block_idx);

    GlobalData_src src0Global(src0);
    GlobalData_src src1Global(src1);
    GlobalData_dst dstGlobal(out);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCMP(dstTile, src0Tile, src1Tile, cmpMode);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_, CmpMode cmpMode>
void LaunchTCmp(uint8_t *out, T *src0, T *src1, void *stream)
{
    if constexpr (std::is_same_v<T, aclFloat16> )
        runTCmp<half, kGRows_, kGCols_, kTRows_, kTCols_, cmpMode><<<1, nullptr, stream>>>((out),
                                                                                  (half*)(src0),
                                                                                  (half*)(src1));
    else 
        runTCmp<T, kGRows_, kGCols_, kTRows_, kTCols_, cmpMode><<<1, nullptr, stream>>>(out, src0, src1);
}

template void LaunchTCmp<float, 1, 64, 1, 64, CmpMode::EQ>(uint8_t *out, float *src0, float *src1, void *stream);
template void LaunchTCmp<float, 8, 64, 8, 64, CmpMode::GT>(uint8_t *out, float *src0, float *src1, void *stream);
template void LaunchTCmp<int32_t, 64, 64, 32, 32, CmpMode::EQ>(uint8_t *out, int32_t *src0, int32_t *src1, void *stream);
template void LaunchTCmp<int32_t, 16, 32, 16, 32, CmpMode::EQ>(uint8_t *out, int32_t *src0, int32_t *src1, void *stream);
template void LaunchTCmp<float, 128, 128, 64, 64, CmpMode::LE>(uint8_t *out, float *src0, float *src1, void *stream);
template void LaunchTCmp<int32_t, 77, 81, 32, 32, CmpMode::EQ>(uint8_t *out, int32_t *src0, int32_t *src1, void *stream);
template void LaunchTCmp<int32_t, 32, 32, 32, 32, CmpMode::EQ>(uint8_t *out, int32_t *src0, int32_t *src1, void *stream);