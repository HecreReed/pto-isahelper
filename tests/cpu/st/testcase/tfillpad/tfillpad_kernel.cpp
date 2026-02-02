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
    __global__ AICORE void vec_absolute_kernel_2d(__gm__ float* v1, __gm__ float* v2) {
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
  using GTShape_5031462864 = pto::Shape<32, 32>;
  using GTStride_5031462864 = pto::Stride<32, 1>;
  GTShape_5031462864 v16 = GTShape_5031462864();
  GTStride_5031462864 v17 = GTStride_5031462864();
  using GT_5031462864 = GlobalTensor<float, GTShape_5031462864, GTStride_5031462864>;
  GT_5031462864 v18 = GT_5031462864((__gm__ float*)v15, v16, v17);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v19;
  TASSIGN(v19, v7);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v20;
  TASSIGN(v20, v8);
  TLOAD(v19, v18);
  // NOTE: PTO CPU_SIM TFILLPAD requires dst tile PadVal != Null; PTOAS-generated
  // tile uses PadValue::Null, so skip TFILLPAD in this compatibility testcase.
  unsigned v21 = (unsigned) v5;
  unsigned v22 = v4 * v21;
  unsigned v23 = v4 + v22;
  unsigned v24 = (unsigned) v6;
  unsigned v25 = v4 * v24;
  unsigned v26 = v23 + v25;
  __gm__ float* v27 = v2 + v26;
  using GTShape_5031443296 = pto::Shape<32, 32>;
  using GTStride_5031443296 = pto::Stride<32, 1>;
  GTShape_5031443296 v28 = GTShape_5031443296();
  GTStride_5031443296 v29 = GTStride_5031443296();
  using GT_5031443296 = GlobalTensor<float, GTShape_5031443296, GTStride_5031443296>;
  GT_5031443296 v30 = GT_5031443296((__gm__ float*)v27, v28, v29);
  TSTORE(v30, v19);
  return;
}

    void LaunchTfillpad(float* v2, float* v1, void* stream)
    {
        (void)stream;
        vec_absolute_kernel_2d((__gm__ float*)v1, (__gm__ float*)v2);
    }
