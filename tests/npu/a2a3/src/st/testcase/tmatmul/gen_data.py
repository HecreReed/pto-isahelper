#!/usr/bin/python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

import os
import numpy as np

np.random.seed(19)

M = 32
K = 256
N = 32


def write_case(case_name: str, use_bias: bool):
    a = np.random.uniform(-1.0, 1.0, [M, K]).astype(np.float32)
    b = np.random.uniform(-1.0, 1.0, [K, N]).astype(np.float32)
    bias = np.random.uniform(-1.0, 1.0, [N]).astype(np.float32)

    out = a @ b
    if use_bias:
        out = out + bias.reshape(1, N)
    out = out.astype(np.float32)

    a.tofile("a.bin")
    b.tofile("b.bin")
    bias.tofile("bias.bin")
    out.tofile("golden.bin")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(script_dir, "testcases"), exist_ok=True)

    cases = [
        ("TMATMULTest.case_no_bias", False),
        ("TMATMULTest.case_bias", True),
    ]

    cwd = os.getcwd()
    for name, use_bias in cases:
        os.makedirs(name, exist_ok=True)
        os.chdir(name)
        write_case(name, use_bias)
        os.chdir(cwd)

