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


__global__ AICORE void prelu_kernel_2d(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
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
  using GTShape_5174071328 = pto::Shape<32, 32>;
  using GTStride_5174071328 = pto::Stride<32, 1>;
  GTShape_5174071328 v18 = GTShape_5174071328();
  GTStride_5174071328 v19 = GTStride_5174071328();
  using GT_5174071328 = GlobalTensor<float, GTShape_5174071328, GTStride_5174071328>;
  GT_5174071328 v20 = GT_5174071328(v17, v18, v19);
  unsigned v21 = (unsigned) v6;
  unsigned v22 = v5 * v21;
  unsigned v23 = v5 + v22;
  unsigned v24 = (unsigned) v7;
  unsigned v25 = v5 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_5174050832 = pto::Shape<32, 32>;
  using GTStride_5174050832 = pto::Stride<32, 1>;
  GTShape_5174050832 v28 = GTShape_5174050832();
  GTStride_5174050832 v29 = GTStride_5174050832();
  using GT_5174050832 = GlobalTensor<float, GTShape_5174050832, GTStride_5174050832>;
  GT_5174050832 v30 = GT_5174050832(v27, v28, v29);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v31;
  TASSIGN(v31, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v32;
  TASSIGN(v32, v9);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v33;
  TASSIGN(v33, v10);
  TLOAD(v31, v20);
  TLOAD(v32, v30);
  TPRELU(v33, v31, v32);
  unsigned v34 = (unsigned) v6;
  unsigned v35 = v5 * v34;
  unsigned v36 = v5 + v35;
  unsigned v37 = (unsigned) v7;
  unsigned v38 = v5 * v37;
  unsigned v39 = v36 + v38;
  __gm__ float* v40 = v3 + v39;
  using GTShape_5174051248 = pto::Shape<32, 32>;
  using GTStride_5174051248 = pto::Stride<32, 1>;
  GTShape_5174051248 v41 = GTShape_5174051248();
  GTStride_5174051248 v42 = GTStride_5174051248();
  using GT_5174051248 = GlobalTensor<float, GTShape_5174051248, GTStride_5174051248>;
  GT_5174051248 v43 = GT_5174051248(v40, v41, v42);
  TSTORE(v43, v33);
  return;
}

template <typename T, int kTRows_, int kTCols_, int vRows, int vCols>
__global__ AICORE void runTPrelu( __gm__ T __out__ *out, __gm__ T __in__ *src0,  __gm__ T __in__ *src1) {
    using DynShapeDim5 = Shape<1, 1, 1, vRows, vCols>;
    using DynStridDim5 = pto::Stride<1, 1, 1, vCols, 1>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    TileData src0Tile(vRows, vCols);
    TileData src1Tile(vRows, vCols);
    TileData dstTile(vRows, vCols);
    TileData tmpTile(vRows, vCols);
    size_t size = kTRows_ * kTCols_ * sizeof(T);
    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, size);
    TASSIGN(dstTile, size * 2);
    TASSIGN(tmpTile, size * 3);

    GlobalData src0Global(src0);
    GlobalData src1Global(src1);
    GlobalData dstGlobal(out);

    Event<Op::TLOAD, Op::TPRELU> event0;
    Event<Op::TPRELU, Op::TSTORE_VEC> event1;

    TLOAD(src0Tile, src0Global);
    event0 = TLOAD(src1Tile, src1Global);
    event1 = TPRELU(dstTile, src0Tile, src1Tile, tmpTile, event0);
    TSTORE(dstGlobal, dstTile, event1);
    out = dstGlobal.data();
}

template <typename T, int kTRows_, int kTCols_, int vRows, int vCols>
void LaunchTPrelu(T *out, T *src0, T *src1, void *stream)
{
    if constexpr (std::is_same_v<T, aclFloat16>) {
        runTPrelu<half, kTRows_, kTCols_, vRows, vCols><<<1, nullptr, stream>>>((half*)out, (half*)src0, (half*)src1);
    } else {
        runTPrelu<T, kTRows_, kTCols_, vRows, vCols><<<1, nullptr, stream>>>(out, src0, src1);
    }
}

template void LaunchTPrelu<aclFloat16, 64, 64, 64, 64>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTPrelu<aclFloat16, 64, 64, 63, 63>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTPrelu<aclFloat16, 1, 16384, 1, 16384>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTPrelu<aclFloat16, 1024, 16, 1024, 16>(aclFloat16 *out, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTPrelu<float, 64, 64, 64, 64>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPrelu<float, 64, 64, 63, 63>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPrelu<float, 1, 8192, 1, 8192>(float *out, float *src0, float *src1, void *stream);
template void LaunchTPrelu<float, 1024, 8, 1024, 8>(float *out, float *src0, float *src1, void *stream);