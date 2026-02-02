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


__global__ AICORE void partadd_kernel_2d(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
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
  using GTShape_5140314592 = pto::Shape<32, 32>;
  using GTStride_5140314592 = pto::Stride<32, 1>;
  GTShape_5140314592 v18 = GTShape_5140314592();
  GTStride_5140314592 v19 = GTStride_5140314592();
  using GT_5140314592 = GlobalTensor<float, GTShape_5140314592, GTStride_5140314592>;
  GT_5140314592 v20 = GT_5140314592(v17, v18, v19);
  unsigned v21 = (unsigned) v6;
  unsigned v22 = v5 * v21;
  unsigned v23 = v5 + v22;
  unsigned v24 = (unsigned) v7;
  unsigned v25 = v5 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_5140314768 = pto::Shape<32, 32>;
  using GTStride_5140314768 = pto::Stride<32, 1>;
  GTShape_5140314768 v28 = GTShape_5140314768();
  GTStride_5140314768 v29 = GTStride_5140314768();
  using GT_5140314768 = GlobalTensor<float, GTShape_5140314768, GTStride_5140314768>;
  GT_5140314768 v30 = GT_5140314768(v27, v28, v29);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v31;
  TASSIGN(v31, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v32;
  TASSIGN(v32, v9);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v33;
  TASSIGN(v33, v10);
  TLOAD(v31, v20);
  TLOAD(v32, v30);
  TPARTADD(v33, v31, v32);
  unsigned v34 = (unsigned) v6;
  unsigned v35 = v5 * v34;
  unsigned v36 = v5 + v35;
  unsigned v37 = (unsigned) v7;
  unsigned v38 = v5 * v37;
  unsigned v39 = v36 + v38;
  __gm__ float* v40 = v3 + v39;
  using GTShape_5140314944 = pto::Shape<32, 32>;
  using GTStride_5140314944 = pto::Stride<32, 1>;
  GTShape_5140314944 v41 = GTShape_5140314944();
  GTStride_5140314944 v42 = GTStride_5140314944();
  using GT_5140314944 = GlobalTensor<float, GTShape_5140314944, GTStride_5140314944>;
  GT_5140314944 v43 = GT_5140314944(v40, v41, v42);
  TSTORE(v43, v33);
  return;
}

template <typename T, int dstVR, int dstVC, int src0VR, int src0VC, int src1VR, int src1VC>
__global__ AICORE void runTPartAdd( __gm__ T __out__ *out, __gm__ T __in__ *src0,  __gm__ T __in__ *src1) {
    constexpr uint16_t alignedSrc0VC=((src0VC*sizeof(T)+31)/32)*(32/sizeof(T));
    constexpr uint16_t alignedSrc1VC=((src1VC*sizeof(T)+31)/32)*(32/sizeof(T));
    using GlobalDataDst = GlobalTensor<T, Shape<1, 1, 1, dstVR, dstVC>, Stride<1, 1, 1, dstVC, 1>>;
    using GlobalDataSrc0 = GlobalTensor<T, Shape<1, 1, 1, src0VR, src0VC>, Stride<1, 1, 1, src0VC, 1>>;
    using GlobalDataSrc1 = GlobalTensor<T, Shape<1, 1, 1, src1VR, src1VC>, Stride<1, 1, 1, src1VC, 1>>;
    using TileDataDst = Tile<TileType::Vec, T, dstVR, dstVC, BLayout::RowMajor, -1, -1>;
    using TileDataSrc0 = Tile<TileType::Vec, T, src0VR, alignedSrc0VC, BLayout::RowMajor, -1, -1>;
    using TileDataSrc1 = Tile<TileType::Vec, T, src1VR, alignedSrc1VC, BLayout::RowMajor, -1, -1>;
    TileDataSrc0 src0Tile(src0VR, src0VC);
    TileDataSrc1 src1Tile(src1VR, src1VC);
    TileDataDst dstTile(dstVR, dstVC);
    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, 0x10000);
    TASSIGN(dstTile, 0x20000);

    GlobalDataSrc0 src0Global(src0);
    GlobalDataSrc1 src1Global(src1);
    GlobalDataDst dstGlobal(out);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TPARTADD<TileDataDst, TileDataSrc0, TileDataSrc1>(dstTile, src0Tile, src1Tile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int dstVR, int dstVC, int src0VR, int src0VC, int src1VR, int src1VC>
void LaunchTPartAdd(T *out, T *src0, T *src1, void *stream)
{
    if constexpr ( std::is_same_v<T, aclFloat16> )
        runTPartAdd<half, dstVR, dstVC, src0VR, src0VC, src1VR, src1VC><<<1, nullptr, stream>>>((half*)(out),
                                                                                                (half*)(src0),
                                                                                                (half*)(src1));
    else 
        runTPartAdd<T, dstVR, dstVC, src0VR, src0VC, src1VR, src1VC><<<1, nullptr, stream>>>(out, src0, src1);
}

template void LaunchTPartAdd<float, 64, 64, 64, 64, 64, 64>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPartAdd<float, 64, 64,  8, 64, 64, 64>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPartAdd<float, 64, 64, 64,  8, 64, 64>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPartAdd<float, 64, 64, 64, 64,  8, 64>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPartAdd<float, 64, 64, 64, 64, 64,  8>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPartAdd<aclFloat16, 8, 48, 8, 16, 8, 48>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1,
    void *stream);
template void LaunchTPartAdd<aclFloat16, 8, 768, 8, 512, 8, 768>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1,
    void *stream);
template void LaunchTPartAdd<int16_t, 8, 48, 8, 48, 8, 16>(int16_t *out, int16_t *src0, int16_t *src1, void *stream);
template void LaunchTPartAdd<int32_t, 64, 64, 8, 64, 64, 64>(int32_t *out, int32_t *src0, int32_t *src1, void *stream);

