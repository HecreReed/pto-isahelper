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


__global__ AICORE void vec_add_scalar_kernel_2d(__gm__ int32_t* v1, __gm__ int32_t* v2) {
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
  __gm__ int32_t* v15 = v1 + v14;
  using GTShape_4989499200 = pto::Shape<32, 32>;
  using GTStride_4989499200 = pto::Stride<32, 1>;
  GTShape_4989499200 v16 = GTShape_4989499200();
  GTStride_4989499200 v17 = GTStride_4989499200();
  using GT_4989499200 = GlobalTensor<int32_t, GTShape_4989499200, GTStride_4989499200>;
  GT_4989499200 v18 = GT_4989499200(v15, v16, v17);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v19;
  TASSIGN(v19, v7);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v8);
  TLOAD(v19, v18);
  TNOT(v20, v19);
  unsigned v21 = (unsigned) v5;
  unsigned v22 = v4 * v21;
  unsigned v23 = v4 + v22;
  unsigned v24 = (unsigned) v6;
  unsigned v25 = v4 * v24;
  unsigned v26 = v23 + v25;
  __gm__ int32_t* v27 = v2 + v26;
  using GTShape_4989500736 = pto::Shape<32, 32>;
  using GTStride_4989500736 = pto::Stride<32, 1>;
  GTShape_4989500736 v28 = GTShape_4989500736();
  GTStride_4989500736 v29 = GTStride_4989500736();
  using GT_4989500736 = GlobalTensor<int32_t, GTShape_4989500736, GTStride_4989500736>;
  GT_4989500736 v30 = GT_4989500736(v27, v28, v29);
  TSTORE(v30, v20);
  return;
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
__global__ AICORE void runTNOT(__gm__ T __out__ *out, __gm__ T __in__ *input) {
    using DynShapeDim5 = Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim5 = pto::Stride<1, 1, 1, kGCols_, 1>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;

    TileData srcTile(kGRows_, kGCols_);
    TileData dstTile(kGRows_, kGCols_);

    TASSIGN(srcTile, 0x0 + 0x400 * block_idx);
    TASSIGN(dstTile, 0x4000 + 0x400 * block_idx);

    int offset = (block_idx / 4) * (64 * 16) + (block_idx % 4) * 16;
    GlobalData srcGlobal(input + offset);
    GlobalData dstGlobal(out + offset);

    TLOAD(srcTile, srcGlobal);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TNOT(dstTile, srcTile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void LaunchTNot(T *out, T *input, void *stream)
{
    runTNOT<T, kGRows_, kGCols_, kTRows_, kTCols_><<<1, nullptr, stream>>>((T *) out, (T *) input);
}

template void LaunchTNot<int16_t, 64, 64, 64, 64>(int16_t *out, int16_t *input, void *stream);
template void LaunchTNot<uint16_t, 60, 60, 64, 64>(uint16_t *out, uint16_t *input, void *stream);
