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

    using namespace pto;

    // Copied from PTOAS generated output (with minimal casts for compilation).
    __global__ AICORE void xor_kernel_2d(__gm__ int32_t* v1, __gm__ int32_t* v2) {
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
  using GTShape_5811583968 = pto::Shape<32, 32>;
  using GTStride_5811583968 = pto::Stride<32, 1>;
  GTShape_5811583968 v17 = GTShape_5811583968();
  GTStride_5811583968 v18 = GTStride_5811583968();
  using GT_5811583968 = GlobalTensor<int32_t, GTShape_5811583968, GTStride_5811583968>;
  GT_5811583968 v19 = GT_5811583968((__gm__ int32_t*)v16, v17, v18);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v7);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v21;
  TASSIGN(v21, v8);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v22;
  TASSIGN(v22, v9);
  Tile<TileType::Vec, int32_t, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v22_tmp;
  TASSIGN(v22_tmp, v7);
  TLOAD(v20, v19);
  TLOAD(v21, v19);
  TXOR(v22, v20, v21, v22_tmp);
  unsigned v23 = (unsigned) v5;
  unsigned v24 = v4 * v23;
  unsigned v25 = v4 + v24;
  unsigned v26 = (unsigned) v6;
  unsigned v27 = v4 * v26;
  unsigned v28 = v25 + v27;
  __gm__ int32_t* v29 = v2 + v28;
  using GTShape_5811585568 = pto::Shape<32, 32>;
  using GTStride_5811585568 = pto::Stride<32, 1>;
  GTShape_5811585568 v30 = GTShape_5811585568();
  GTStride_5811585568 v31 = GTStride_5811585568();
  using GT_5811585568 = GlobalTensor<int32_t, GTShape_5811585568, GTStride_5811585568>;
  GT_5811585568 v32 = GT_5811585568((__gm__ int32_t*)v29, v30, v31);
  TSTORE(v32, v22);
  return;
}

    void LaunchTxor(int32_t* v2, int32_t* v1, void* stream)
    {
        (void)stream;
        xor_kernel_2d((__gm__ int32_t*)v1, (__gm__ int32_t*)v2);
    }
