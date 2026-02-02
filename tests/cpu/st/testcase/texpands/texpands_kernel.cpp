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
    __global__ AICORE void vec_expand_scalar_kernel_2d(__gm__ float* v1) {
  unsigned v2 = 1;
  unsigned v3 = 0;
  float v4 = 3.1400001f;
  int32_t v5 = 32;
  int32_t v6 = 1;
  int64_t v7 = 0;
  using T = float;
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v8;
  TASSIGN(v8, v7);
  TEXPANDS(v8, v4);
  unsigned v9 = (unsigned) v5;
  unsigned v10 = v3 * v9;
  unsigned v11 = v3 + v10;
  unsigned v12 = (unsigned) v6;
  unsigned v13 = v3 * v12;
  unsigned v14 = v11 + v13;
  __gm__ float* v15 = v1 + v14;
  using GTShape_5450892960 = pto::Shape<32, 32>;
  using GTStride_5450892960 = pto::Stride<32, 1>;
  GTShape_5450892960 v16 = GTShape_5450892960();
  GTStride_5450892960 v17 = GTStride_5450892960();
  using GT_5450892960 = GlobalTensor<float, GTShape_5450892960, GTStride_5450892960>;
  GT_5450892960 v18 = GT_5450892960((__gm__ float*)v15, v16, v17);
  TSTORE(v18, v8);
  return;
}

    void LaunchTexpands(float* v1, void* stream)
    {
        (void)stream;
        vec_expand_scalar_kernel_2d((__gm__ float*)v1);
    }
