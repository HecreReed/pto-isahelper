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
    __global__ AICORE void rowmax_kernel_2d(__gm__ float* v1, __gm__ float* v2) {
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
  __gm__ float* v15 = v1 + v14;
  using GTShape_4964333648 = pto::Shape<32, 32>;
  using GTStride_4964333648 = pto::Stride<32, 1>;
  GTShape_4964333648 v16 = GTShape_4964333648();
  GTStride_4964333648 v17 = GTStride_4964333648();
  using GT_4964333648 = GlobalTensor<float, GTShape_4964333648, GTStride_4964333648>;
  GT_4964333648 v18 = GT_4964333648((__gm__ float*)v15, v16, v17);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v19;
  TASSIGN(v19, v7);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20_tmp;
  TASSIGN(v20_tmp, v7);
  TLOAD(v19, v18);
  TROWMAX(v20, v19, v20_tmp);
  unsigned v21 = (unsigned) v5;
  unsigned v22 = v4 * v21;
  unsigned v23 = v4 + v22;
  unsigned v24 = (unsigned) v6;
  unsigned v25 = v4 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_4964335184 = pto::Shape<32, 32>;
  using GTStride_4964335184 = pto::Stride<32, 1>;
  GTShape_4964335184 v28 = GTShape_4964335184();
  GTStride_4964335184 v29 = GTStride_4964335184();
  using GT_4964335184 = GlobalTensor<float, GTShape_4964335184, GTStride_4964335184>;
  GT_4964335184 v30 = GT_4964335184((__gm__ float*)v27, v28, v29);
  TSTORE(v30, v20);
  return;
}

    void LaunchTrowmax(float* v2, float* v1, void* stream)
    {
        (void)stream;
        rowmax_kernel_2d((__gm__ float*)v1, (__gm__ float*)v2);
    }
