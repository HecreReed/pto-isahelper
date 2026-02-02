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


__global__ AICORE void Sel_kernel_2d(__gm__ int8_t* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
  unsigned v5 = 1;
  unsigned v6 = 0;
  int32_t v7 = 32;
  int32_t v8 = 1;
  int64_t v9 = 0;
  int64_t v10 = 1024;
  int64_t v11 = 5120;
  int64_t v12 = 9216;
  using T = float;
  unsigned v13 = (unsigned) v7;
  unsigned v14 = v6 * v13;
  unsigned v15 = v6 + v14;
  unsigned v16 = (unsigned) v8;
  unsigned v17 = v6 * v16;
  unsigned v18 = v15 + v17;
  __gm__ int32_t* v19 = v1 + v18;
  using GTShape_5266325152 = pto::Shape<32, 32>;
  using GTStride_5266325152 = pto::Stride<32, 1>;
  GTShape_5266325152 v20 = GTShape_5266325152();
  GTStride_5266325152 v21 = GTStride_5266325152();
  using GT_5266325152 = GlobalTensor<int8_t, GTShape_5266325152, GTStride_5266325152>;
  GT_5266325152 v22 = GT_5266325152(v19, v20, v21);
  unsigned v23 = (unsigned) v7;
  unsigned v24 = v6 * v23;
  unsigned v25 = v6 + v24;
  unsigned v26 = (unsigned) v8;
  unsigned v27 = v6 * v26;
  unsigned v28 = v25 + v27;
  __gm__ float* v29 = v2 + v28;
  using GTShape_5266326736 = pto::Shape<32, 32>;
  using GTStride_5266326736 = pto::Stride<32, 1>;
  GTShape_5266326736 v30 = GTShape_5266326736();
  GTStride_5266326736 v31 = GTStride_5266326736();
  using GT_5266326736 = GlobalTensor<float, GTShape_5266326736, GTStride_5266326736>;
  GT_5266326736 v32 = GT_5266326736(v29, v30, v31);
  unsigned v33 = (unsigned) v7;
  unsigned v34 = v6 * v33;
  unsigned v35 = v6 + v34;
  unsigned v36 = (unsigned) v8;
  unsigned v37 = v6 * v36;
  unsigned v38 = v35 + v37;
  __gm__ float* v39 = v3 + v38;
  using GTShape_5266327616 = pto::Shape<32, 32>;
  using GTStride_5266327616 = pto::Stride<32, 1>;
  GTShape_5266327616 v40 = GTShape_5266327616();
  GTStride_5266327616 v41 = GTStride_5266327616();
  using GT_5266327616 = GlobalTensor<float, GTShape_5266327616, GTStride_5266327616>;
  GT_5266327616 v42 = GT_5266327616(v39, v40, v41);
  Tile<TileType::Vec, int8_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v43;
  TASSIGN(v43, v9);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v44;
  TASSIGN(v44, v10);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v45;
  TASSIGN(v45, v11);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v46;
  TASSIGN(v46, v12);
  TLOAD(v43, v22);
  TLOAD(v44, v32);
  TLOAD(v45, v42);
  TSEL(v46, v43, v44, v45);
  unsigned v47 = (unsigned) v7;
  unsigned v48 = v6 * v47;
  unsigned v49 = v6 + v48;
  unsigned v50 = (unsigned) v8;
  unsigned v51 = v6 * v50;
  unsigned v52 = v49 + v51;
  __gm__ float* v53 = v4 + v52;
  using GTShape_5266328688 = pto::Shape<32, 32>;
  using GTStride_5266328688 = pto::Stride<32, 1>;
  GTShape_5266328688 v54 = GTShape_5266328688();
  GTStride_5266328688 v55 = GTStride_5266328688();
  using GT_5266328688 = GlobalTensor<float, GTShape_5266328688, GTStride_5266328688>;
  GT_5266328688 v56 = GT_5266328688(v53, v54, v55);
  TSTORE(v56, v46);
  return;
}

template <typename T, int Rows, int Cols, int ValidRows, int ValidCols>
__global__ AICORE void runTSel( __gm__ T __out__ *out, __gm__ uint8_t __in__ *mask, __gm__ T __in__ *src0, __gm__ T __in__ *src1) {
    constexpr unsigned maskRow = Rows;
    constexpr unsigned maskCol = ((((Cols+7)/8)+31)/32) * 32;
    constexpr unsigned maskVRow = ValidRows;
    constexpr unsigned maskVCol = (ValidCols+7)/8;

    using DynShapeDim5 = Shape<1, 1, 1, ValidRows, ValidCols>;
    using DynStridDim5 = Stride<1, 1, 1, ValidCols, 1>;

    using DynShapeDim5m = Shape<1, 1, 1, maskVRow, maskVCol>;
    using DynStridDim5m = Stride<1, 1, 1, maskVCol, 1>;
    

    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, T, Rows, Cols, BLayout::RowMajor, -1, -1>;
    using MaskGlobal = GlobalTensor<uint8_t, DynShapeDim5m, DynStridDim5m>;


    using MaskTile = Tile<TileType::Vec, uint8_t, maskRow, maskCol, BLayout::RowMajor, -1, -1>;
    TileData src0Tile(ValidRows, ValidCols);
    TileData src1Tile(ValidRows, ValidCols);
    TileData dstTile(ValidRows, ValidCols);
    MaskTile maskTile(maskVRow, maskVCol);
    constexpr uint64_t tileSize = Rows*Cols*sizeof(T);
    constexpr uint64_t maskSize = maskRow*maskCol;
    constexpr uint64_t totalSize = tileSize * 3 + maskSize;
    static_assert(totalSize <= 184*1024, "UB size overflow, should be less than 192KB.");

    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, (uint64_t)(tileSize));
    TASSIGN(dstTile, (uint64_t)(tileSize*2));
    TASSIGN(maskTile, (uint64_t)(tileSize*3));

    GlobalData src0Global(src0);
    GlobalData src1Global(src1);
    GlobalData dstGlobal(out);
    MaskGlobal maskGlobal(mask);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    TLOAD(maskTile, maskGlobal);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TSEL<TileData, MaskTile>(dstTile, maskTile, src0Tile, src1Tile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int Rows, int Cols, int ValidRows, int ValidCols>
void LaunchTSel(T *out, uint8_t *mask, T *src0, T *src1, void *stream)
{
    if constexpr ( std::is_same_v<T, aclFloat16> ) {
        runTSel<half, Rows, Cols, ValidRows, ValidCols><<<1, nullptr, stream>>>((half*)(out), mask,
                                                                                (half*)(src0), (half*)(src1));
    } else {
        runTSel<T, Rows, Cols, ValidRows, ValidCols><<<1, nullptr, stream>>>(out, mask, src0, src1);
    }
}

template void LaunchTSel<float, 2, 128, 2, 128>(float *out, uint8_t *mask, float *src0, float *src1, void *stream);
template void LaunchTSel<float, 2, 32, 2, 32>(float *out, uint8_t *mask, float *src0, float *src1, void *stream);
template void LaunchTSel<float, 2, 160, 2, 160>(float *out, uint8_t *mask, float *src0, float *src1, void *stream);
template void LaunchTSel<aclFloat16, 2, 128, 2, 128>(aclFloat16 *out, uint8_t *mask, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTSel<aclFloat16, 2, 32, 2, 32>(aclFloat16 *out, uint8_t *mask, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTSel<aclFloat16, 2, 160, 2, 160>(aclFloat16 *out, uint8_t *mask, aclFloat16 *src0, aclFloat16 *src1, void *stream);
template void LaunchTSel<float, 10, 64, 10, 54>(float *out, uint8_t *mask, float *src0, float *src1, void *stream);
template void LaunchTSel<float, 2, 4096, 2, 4096>(float *out, uint8_t *mask, float *src0, float *src1, void *stream);
template void LaunchTSel<float, 1024, 8, 1024, 8>(float *out, uint8_t *mask, float *src0, float *src1, void *stream);
template void LaunchTSel<int32_t, 2, 128, 2, 128>(int32_t *out, uint8_t *mask, int32_t *src0, int32_t *src1, void *stream);
template void LaunchTSel<int16_t, 2, 128, 2, 128>(int16_t *out, uint8_t *mask, int16_t *src0, int16_t *src1, void *stream);
template void LaunchTSel<float, 2, 8, 2, 8>(float *out, uint8_t *mask, float *src0, float *src1, void *stream);
template void LaunchTSel<aclFloat16, 2, 16, 2, 8>(aclFloat16 *out, uint8_t *mask, aclFloat16 *src0, aclFloat16 *src1, void *stream);
