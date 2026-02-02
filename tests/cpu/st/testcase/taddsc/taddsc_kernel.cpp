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
    __global__ AICORE void vec_add_scalar_kernel_2d(__gm__ float* v1, __gm__ float* v2) {
  unsigned v3 = 1;
  unsigned v4 = 0;
  float v5 = 3.1400001f;
  int32_t v6 = 32;
  int32_t v7 = 1;
  int64_t v8 = 0;
  int64_t v9 = 4096;
  int64_t v10 = 8192;
  using T = float;
  unsigned v11 = (unsigned) v6;
  unsigned v12 = v4 * v11;
  unsigned v13 = v4 + v12;
  unsigned v14 = (unsigned) v7;
  unsigned v15 = v4 * v14;
  unsigned v16 = v13 + v15;
  __gm__ float* v17 = v1 + v16;
  using GTShape_4796562240 = pto::Shape<32, 32>;
  using GTStride_4796562240 = pto::Stride<32, 1>;
  GTShape_4796562240 v18 = GTShape_4796562240();
  GTStride_4796562240 v19 = GTStride_4796562240();
  using GT_4796562240 = GlobalTensor<float, GTShape_4796562240, GTStride_4796562240>;
  GT_4796562240 v20 = GT_4796562240((__gm__ float*)v17, v18, v19);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v21;
  TASSIGN(v21, v8);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v22;
  TASSIGN(v22, v9);
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null> v23;
  TASSIGN(v23, v10);
  TLOAD(v21, v20);
  TLOAD(v22, v20);
  TADDSC(v23, v21, v5, v22);
  unsigned v24 = (unsigned) v6;
  unsigned v25 = v4 * v24;
  unsigned v26 = v4 + v25;
  unsigned v27 = (unsigned) v7;
  unsigned v28 = v4 * v27;
  unsigned v29 = v26 + v28;
  __gm__ float* v30 = v2 + v29;
  using GTShape_4796564496 = pto::Shape<32, 32>;
  using GTStride_4796564496 = pto::Stride<32, 1>;
  GTShape_4796564496 v31 = GTShape_4796564496();
  GTStride_4796564496 v32 = GTStride_4796564496();
  using GT_4796564496 = GlobalTensor<float, GTShape_4796564496, GTStride_4796564496>;
  GT_4796564496 v33 = GT_4796564496((__gm__ float*)v30, v31, v32);
  TSTORE(v33, v23);
  return;
}

    void LaunchTaddsc(float* v2, float* v1, void* stream)
    {
        (void)stream;
        vec_add_scalar_kernel_2d((__gm__ float*)v1, (__gm__ float*)v2);
    }
