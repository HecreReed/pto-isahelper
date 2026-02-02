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
#include <pto/common/pto_tile.hpp>
#include <pto/common/constants.hpp>
#include <pto/npu/a2a3/TSort32.hpp>
#include <pto/npu/a2a3/TLoad.hpp>
#include <pto/npu/a2a3/TStore.hpp>
#include <pto/npu/a2a3/TAssign.hpp>
#include <iostream>

using namespace std;
using namespace pto;


__global__ AICORE void sort32_kernel_2d(__gm__ float* v1, __gm__ float* v2, __gm__ int32_t* v3) {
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
  using GTShape_5308290272 = pto::Shape<32, 32>;
  using GTStride_5308290272 = pto::Stride<32, 1>;
  GTShape_5308290272 v18 = GTShape_5308290272();
  GTStride_5308290272 v19 = GTStride_5308290272();
  using GT_5308290272 = GlobalTensor<float, GTShape_5308290272, GTStride_5308290272>;
  GT_5308290272 v20 = GT_5308290272(v17, v18, v19);
  unsigned v21 = (unsigned) v6;
  unsigned v22 = v5 * v21;
  unsigned v23 = v5 + v22;
  unsigned v24 = (unsigned) v7;
  unsigned v25 = v5 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_5308269072 = pto::Shape<32, 32>;
  using GTStride_5308269072 = pto::Stride<32, 1>;
  GTShape_5308269072 v28 = GTShape_5308269072();
  GTStride_5308269072 v29 = GTStride_5308269072();
  using GT_5308269072 = GlobalTensor<float, GTShape_5308269072, GTStride_5308269072>;
  GT_5308269072 v30 = GT_5308269072(v27, v28, v29);
  unsigned v31 = (unsigned) v6;
  unsigned v32 = v5 * v31;
  unsigned v33 = v5 + v32;
  unsigned v34 = (unsigned) v7;
  unsigned v35 = v5 * v34;
  unsigned v36 = v33 + v35;
  __gm__ int32_t* v37 = v3 + v36;
  using GTShape_5308269488 = pto::Shape<32, 32>;
  using GTStride_5308269488 = pto::Stride<32, 1>;
  GTShape_5308269488 v38 = GTShape_5308269488();
  GTStride_5308269488 v39 = GTStride_5308269488();
  using GT_5308269488 = GlobalTensor<int32_t, GTShape_5308269488, GTStride_5308269488>;
  GT_5308269488 v40 = GT_5308269488(v37, v38, v39);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v41;
  TASSIGN(v41, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v42;
  TASSIGN(v42, v9);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v43;
  TASSIGN(v43, v10);
  TLOAD(v41, v20);
  TLOAD(v42, v30);
  TLOAD(v43, v40);
  TSORT32(v42, v41, v43);
  TSTORE(v40, v43);
  return;
}

template <typename T, uint32_t ROWS_, uint32_t COLS_, uint32_t VALID_R_, uint32_t VALID_C, uint32_t ALIGN_C>
AICORE void runTSORT32( __gm__ T *out, __gm__ T *src, __gm__ uint32_t *idx, __gm__ T *tmp){

    constexpr uint32_t TYPE_COEF = sizeof(float)/sizeof(T);
    using SrcShapeDim5 = pto::Shape<1, 1, 1, ROWS_, COLS_>;
    using SrcStridDim5 = pto::Stride<1, 1, 1, COLS_, 1>;
    using SrcGlobalData = GlobalTensor<T, SrcShapeDim5, SrcStridDim5>;

    using IdxShapeDim5 = pto::Shape<1, 1, 1, ROWS_, COLS_>;
    using IdxStridDim5 = pto::Stride<1, 1, 1, COLS_, 1>;
    using IdxGlobalData = GlobalTensor<uint32_t, IdxShapeDim5, IdxStridDim5>;

    using TmpShapeDim5 = pto::Shape<1, 1, 1, 1, ALIGN_C>;
    using TmpStridDim5 = pto::Stride<1, 1, 1, 1, 1>;
    using TmpGlobalData = GlobalTensor<T, TmpShapeDim5, TmpStridDim5>;

    using OutShapeDim5 = pto::Shape<1, 1, 1, ROWS_, TYPE_COEF * 2 * COLS_>;
    using OutStridDim5 = pto::Stride<1, 1, 1, TYPE_COEF * 2 * COLS_, 1>;
    using OutGlobalData = GlobalTensor<T, OutShapeDim5, OutStridDim5>;

    using SrcTileData = Tile<TileType::Vec, T,    ROWS_, ALIGN_C, BLayout::RowMajor, -1, -1>;
    using IdxTileData = Tile<TileType::Vec, uint32_t, ROWS_, ALIGN_C, BLayout::RowMajor, -1, -1>;
    using DstTileData = Tile<TileType::Vec, T,    ROWS_, TYPE_COEF * 2 * ALIGN_C, BLayout::RowMajor, -1, -1>;
    using TmpTileData = Tile<TileType::Vec, T,    1, ALIGN_C, BLayout::RowMajor>;

    SrcTileData srcTile(VALID_R_, VALID_C);
    IdxTileData idxTile(VALID_R_, ALIGN_C);
    DstTileData dstTile(VALID_R_, VALID_C * TYPE_COEF * 2);
    TmpTileData tmpTile;
    TASSIGN(srcTile, 0x0);
    TASSIGN(idxTile, 0x8000);
    TASSIGN(dstTile, 0x16000);
    TASSIGN(tmpTile, 0x20000);

    SrcGlobalData srcGlobal(src);
    IdxGlobalData idxGlobal(idx);
    OutGlobalData dstGlobal(out);
    TmpGlobalData tmpGlobal(tmp);

    TLOAD(srcTile, srcGlobal);
    TLOAD(idxTile, idxGlobal);
    TLOAD(tmpTile, tmpGlobal);

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TSORT32(dstTile, srcTile, idxTile, tmpTile);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);

    pipe_barrier(PIPE_ALL);
    out = dstGlobal.data();
}

extern "C" __global__ AICORE void launchTSORT32_1(__gm__ uint64_t *out, __gm__ uint64_t *src, __gm__ uint32_t *idx,
        __gm__ uint64_t *tmp)
{
    constexpr uint32_t ROWS = 2;
    constexpr uint32_t COLS = 32;
    constexpr uint32_t VALID_R = 2;
    constexpr uint32_t VALID_C = 32;
    constexpr uint32_t ALIGN_C = (VALID_C + 31 - 1) / 32 * 32;
    runTSORT32<float, ROWS, COLS, VALID_R, VALID_C, ALIGN_C>(
            reinterpret_cast<__gm__ float *>(out),
            reinterpret_cast<__gm__ float *>(src), idx, reinterpret_cast<__gm__ float *>(tmp));
}

extern "C" __global__ AICORE void launchTSORT32_2(__gm__ uint64_t *out, __gm__ uint64_t *src, __gm__ uint32_t *idx,
        __gm__ uint64_t *tmp)
{
    constexpr uint32_t ROWS = 4;
    constexpr uint32_t COLS = 64;
    constexpr uint32_t VALID_R = 4;
    constexpr uint32_t VALID_C = 64;
    constexpr uint32_t ALIGN_C = (VALID_C + 31 - 1) / 32 * 32;
    
    runTSORT32<half, ROWS, COLS, VALID_R, VALID_C, ALIGN_C>(
                reinterpret_cast<__gm__ half *>(out),
                reinterpret_cast<__gm__ half *>(src), idx, reinterpret_cast<__gm__ half *>(tmp));
}

extern "C" __global__ AICORE void launchTSORT32_3(__gm__ uint64_t *out, __gm__ uint64_t *src, __gm__ uint32_t *idx,
        __gm__ uint64_t *tmp)
{
    constexpr uint32_t ROWS = 1;
    constexpr uint32_t COLS = 256 * 32;
    constexpr uint32_t VALID_R = 1;
    constexpr uint32_t VALID_C = 256 * 32;
    constexpr uint32_t ALIGN_C = (VALID_C + 31 - 1) / 32 * 32;
    
    runTSORT32<float, ROWS, COLS, VALID_R, VALID_C, ALIGN_C>(
                reinterpret_cast<__gm__ float *>(out),
                reinterpret_cast<__gm__ float *>(src), idx, reinterpret_cast<__gm__ float *>(tmp));
}

extern "C" __global__ AICORE void launchTSORT32_4(__gm__ uint64_t *out, __gm__ uint64_t *src, __gm__ uint32_t *idx,
        __gm__ uint64_t *tmp)
{
    constexpr uint32_t ROWS = 2;
    constexpr uint32_t COLS = 13;
    constexpr uint32_t VALID_R = 2;
    constexpr uint32_t VALID_C = 13;
    constexpr uint32_t ALIGN_C = (VALID_C * sizeof(float) + 31 - 1) / 32 * 32 / sizeof(float);
    
    runTSORT32<float, ROWS, COLS, VALID_R, VALID_C, ALIGN_C>(
                reinterpret_cast<__gm__ float *>(out),
                reinterpret_cast<__gm__ float *>(src), idx, reinterpret_cast<__gm__ float *>(tmp));
}

template <int32_t testKey>
void launchTSORT32(uint64_t *out, uint64_t *src, uint32_t *idx, uint64_t *tmp, void* stream){
    cout << "launchTSORT32 start!" << endl;
    if constexpr (testKey == 1) {
        launchTSORT32_1<<<1, nullptr, stream>>>(out, src, idx, tmp);
    } else if constexpr (testKey == 2) {
        launchTSORT32_2<<<1, nullptr, stream>>>(out, src, idx, tmp);
    } else if constexpr (testKey == 3) {
        launchTSORT32_3<<<1, nullptr, stream>>>(out, src, idx, tmp);
    } else if constexpr (testKey == 4) {
        launchTSORT32_4<<<1, nullptr, stream>>>(out, src, idx, tmp);
    }
    cout << "launchTSORT32 end!" << endl;
}

template void launchTSORT32<1>(uint64_t *out, uint64_t *src, uint32_t *idx, uint64_t *tmp, void* stream);
template void launchTSORT32<2>(uint64_t *out, uint64_t *src, uint32_t *idx, uint64_t *tmp, void* stream);
template void launchTSORT32<3>(uint64_t *out, uint64_t *src, uint32_t *idx, uint64_t *tmp, void* stream);
template void launchTSORT32<4>(uint64_t *out, uint64_t *src, uint32_t *idx, uint64_t *tmp, void* stream);
