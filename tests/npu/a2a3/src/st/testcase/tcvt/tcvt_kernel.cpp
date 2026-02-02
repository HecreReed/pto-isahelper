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

using namespace std;
using namespace pto;


__global__ AICORE void vec_cvt_kernel_2d(__gm__ float* v1, __gm__ float* v2) {
  bool v3 = RoundMode::CAST_RINT;
  unsigned v4 = 1;
  unsigned v5 = 0;
  int32_t v6 = 32;
  int32_t v7 = 1;
  int64_t v8 = 0;
  int64_t v9 = 4096;
  using T = float;
  unsigned v10 = (unsigned) v6;
  unsigned v11 = v5 * v10;
  unsigned v12 = v5 + v11;
  unsigned v13 = (unsigned) v7;
  unsigned v14 = v5 * v13;
  unsigned v15 = v12 + v14;
  __gm__ float* v16 = v1 + v15;
  using GTShape_5803194432 = pto::Shape<32, 32>;
  using GTStride_5803194432 = pto::Stride<32, 1>;
  GTShape_5803194432 v17 = GTShape_5803194432();
  GTStride_5803194432 v18 = GTStride_5803194432();
  using GT_5803194432 = GlobalTensor<float, GTShape_5803194432, GTStride_5803194432>;
  GT_5803194432 v19 = GT_5803194432(v16, v17, v18);
  unsigned v20 = (unsigned) v6;
  unsigned v21 = v5 * v20;
  unsigned v22 = v5 + v21;
  unsigned v23 = (unsigned) v7;
  unsigned v24 = v5 * v23;
  unsigned v25 = v22 + v24;
  __gm__ float* v26 = v2 + v25;
  using GTShape_5803195952 = pto::Shape<32, 32>;
  using GTStride_5803195952 = pto::Stride<32, 1>;
  GTShape_5803195952 v27 = GTShape_5803195952();
  GTStride_5803195952 v28 = GTStride_5803195952();
  using GT_5803195952 = GlobalTensor<float, GTShape_5803195952, GTStride_5803195952>;
  GT_5803195952 v29 = GT_5803195952(v26, v27, v28);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v30;
  TASSIGN(v30, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v31;
  TASSIGN(v31, v9);
  TLOAD(v30, v19);
  TCVT(v31, v30, v3);
  TSTORE(v29, v31);
  return;
}

template <typename T, typename S, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
__global__ AICORE void runTCVT(__gm__ T *out, __gm__ S *src) {

    //if (block_idx > 0) return;

    using DynShapeDim4 = pto::Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim4 = pto::Stride<1, 1, 1, kGCols_, 1>;
    using GlobalData_src = GlobalTensor<S, DynShapeDim4, DynStridDim4>;
    using GlobalData_dst = GlobalTensor<T, DynShapeDim4, DynStridDim4>;

    using TileDataSrc = Tile<TileType::Vec, S, kTRows_, kTCols_, BLayout::RowMajor>;
    using TileDataDst = Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor>;

    TileDataSrc srcTile;
    TileDataDst dstTile;


    TASSIGN(srcTile, 0x0 + 0x400 * block_idx);
    TASSIGN(dstTile, 0x20000 + 0x400 * block_idx);

    GlobalData_src srcGlobal(src);

    GlobalData_dst dstGlobal(out);

    TLOAD(srcTile, srcGlobal);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    TCVT(dstTile, srcTile, RoundMode::CAST_RINT);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    TSTORE(dstGlobal, dstTile);
    
    out = dstGlobal.data();
}

template <typename D, typename S, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void launchTCVT(D *dst, S *src, void *stream) {
    if constexpr ( std::is_same_v<D, aclFloat16> ) {
        runTCVT<half, S, kGRows_, kGCols_, kTRows_, kTCols_><<<1, nullptr, stream>>>((half*) dst, src);
    } else if constexpr ( std::is_same_v<S, aclFloat16> ) {
        runTCVT<D, half, kGRows_, kGCols_, kTRows_, kTCols_><<<1, nullptr, stream>>>(dst, (half*)src);
    } else {
         runTCVT<D, S, kGRows_, kGCols_, kTRows_, kTCols_><<<1, nullptr, stream>>>(dst, src);
    }
}

// Macro to generate template instantiations for all shapes for a given type pair
#define INSTANTIATE_TCVT(dst_type, src_type) \
    template void launchTCVT<dst_type, src_type, 2, 128, 2, 128>(dst_type *dst, src_type *src, void *stream); \
    template void launchTCVT<dst_type, src_type, 2, 32, 2, 32>(dst_type *dst, src_type *src, void *stream); \
    template void launchTCVT<dst_type, src_type, 1, 64, 1, 64>(dst_type *dst, src_type *src, void *stream); \
    template void launchTCVT<dst_type, src_type, 4, 64, 4, 64>(dst_type *dst, src_type *src, void *stream);

// FP32 Source
INSTANTIATE_TCVT(float, float)
INSTANTIATE_TCVT(aclFloat16, float)
INSTANTIATE_TCVT(int32_t, float)
INSTANTIATE_TCVT(int16_t, float)
INSTANTIATE_TCVT(int64_t, float)

// FP16 Source
INSTANTIATE_TCVT(float, aclFloat16)
INSTANTIATE_TCVT(int32_t, aclFloat16)
INSTANTIATE_TCVT(int16_t, aclFloat16)
INSTANTIATE_TCVT(int8_t, aclFloat16)
INSTANTIATE_TCVT(uint8_t, aclFloat16)

// INT32 Source
INSTANTIATE_TCVT(float, int32_t)
INSTANTIATE_TCVT(int16_t, int32_t)
INSTANTIATE_TCVT(int64_t, int32_t)

// INT16 Source
INSTANTIATE_TCVT(aclFloat16, int16_t)
INSTANTIATE_TCVT(float, int16_t)

// INT8 Source
INSTANTIATE_TCVT(aclFloat16, int8_t)

// UINT8 Source
INSTANTIATE_TCVT(aclFloat16, uint8_t)

// INT64 Source
INSTANTIATE_TCVT(float, int64_t)
INSTANTIATE_TCVT(int32_t, int64_t)
