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


__global__ AICORE void sels_kernel_2d(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  unsigned v4 = 1;
  unsigned v5 = 0;
  int32_t v6 = 64;
  int32_t v7 = 32;
  int32_t v8 = 1;
  int64_t v9 = 0;
  int64_t v10 = 4096;
  int64_t v11 = 8192;
  using T = float;
  unsigned v12 = (unsigned) v7;
  unsigned v13 = v5 * v12;
  unsigned v14 = v5 + v13;
  unsigned v15 = (unsigned) v8;
  unsigned v16 = v5 * v15;
  unsigned v17 = v14 + v16;
  __gm__ float* v18 = v1 + v17;
  using GTShape_5073386384 = pto::Shape<32, 32>;
  using GTStride_5073386384 = pto::Stride<32, 1>;
  GTShape_5073386384 v19 = GTShape_5073386384();
  GTStride_5073386384 v20 = GTStride_5073386384();
  using GT_5073386384 = GlobalTensor<float, GTShape_5073386384, GTStride_5073386384>;
  GT_5073386384 v21 = GT_5073386384(v18, v19, v20);
  unsigned v22 = (unsigned) v7;
  unsigned v23 = v5 * v22;
  unsigned v24 = v5 + v23;
  unsigned v25 = (unsigned) v8;
  unsigned v26 = v5 * v25;
  unsigned v27 = v24 + v26;
  __gm__ float* v28 = v2 + v27;
  using GTShape_5073388496 = pto::Shape<32, 32>;
  using GTStride_5073388496 = pto::Stride<32, 1>;
  GTShape_5073388496 v29 = GTShape_5073388496();
  GTStride_5073388496 v30 = GTStride_5073388496();
  using GT_5073388496 = GlobalTensor<float, GTShape_5073388496, GTStride_5073388496>;
  GT_5073388496 v31 = GT_5073388496(v28, v29, v30);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v32;
  TASSIGN(v32, v9);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v33;
  TASSIGN(v33, v10);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v34;
  TASSIGN(v34, v11);
  TLOAD(v32, v21);
  TLOAD(v33, v31);
  TSELS(v34, v32, v33, v6);
  unsigned v35 = (unsigned) v7;
  unsigned v36 = v5 * v35;
  unsigned v37 = v5 + v36;
  unsigned v38 = (unsigned) v8;
  unsigned v39 = v5 * v38;
  unsigned v40 = v37 + v39;
  __gm__ float* v41 = v3 + v40;
  using GTShape_5073388912 = pto::Shape<32, 32>;
  using GTStride_5073388912 = pto::Stride<32, 1>;
  GTShape_5073388912 v42 = GTShape_5073388912();
  GTStride_5073388912 v43 = GTStride_5073388912();
  using GT_5073388912 = GlobalTensor<float, GTShape_5073388912, GTStride_5073388912>;
  GT_5073388912 v44 = GT_5073388912(v41, v42, v43);
  TSTORE(v44, v34);
  return;
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
__global__ AICORE void runTSels(__gm__ T __out__ *out, __gm__ T __in__ *src0, __gm__ T __in__ *src1, uint8_t selectMode) {
    using DynShapeDim5 = Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim5 = Stride<1, 1, 1, kGCols_, 1>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    TileData src0Tile(kTRows_, kTCols_);
    TileData src1Tile(kTRows_, kTCols_);
    TileData dstTile(kTRows_, kTCols_);
    TASSIGN(src0Tile, 0x0 + 0x400 * block_idx);
    TASSIGN(src1Tile, 0x4000 + 0x400 * block_idx);
    TASSIGN(dstTile, 0x8000 + 0x400 * block_idx);

    GlobalData src0Global(src0);
    GlobalData src1Global(src1);
    GlobalData dstGlobal(out);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TSELS(dstTile, src0Tile, src1Tile, selectMode);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void LaunchTSels(T *out, T *src0, T *src1, uint8_t selectMode, void *stream)
{
    if constexpr ( std::is_same_v<T, aclFloat16> ) {
        runTSels<half, kGRows_, kGCols_, kTRows_, kTCols_><<<1, nullptr, stream>>>((half*)(out),
                                                                                  (half*)(src0),
                                                                                  (half*)(src1),
                                                                                  selectMode);
    } else { 
        runTSels<T, kGRows_, kGCols_, kTRows_, kTCols_><<<1, nullptr, stream>>>(out, src0, src1, selectMode);
    }
}

template void LaunchTSels<float, 64, 64, 64, 64>(float *out, float *src0, float *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<float, 16, 256, 16, 256>(float *out, float *src0, float *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<float, 2, 128, 2, 128>(float *out, float *src0, float *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<float, 2, 32, 2, 32>(float *out, float *src0, float *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<float, 2, 160, 2, 160>(float *out, float *src0, float *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<aclFloat16, 64, 64, 64, 64>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<aclFloat16, 16, 256, 16, 256>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<aclFloat16, 2, 128, 2, 128>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<aclFloat16, 2, 32, 2, 32>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, uint8_t selectMode, void *stream);
template void LaunchTSels<aclFloat16, 2, 160, 2, 160>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, uint8_t selectMode, void *stream);