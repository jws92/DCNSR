# SPDX-FileCopyrightText: Copyright (c) 2023-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This fils is modified from export.py in the original repo.
# Modification: added dcnv4_function_handler for DCNv4 exporting to onnx then tensorrt

# --------------------------------------------------------
# DCNv4
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import time
import argparse

import torch
from tqdm import tqdm

from torch.onnx import register_custom_op_symbolic
import torch.onnx.symbolic_helper as sym_help

from dcnsr import DCNSR


def dcnv4_function_handler(g, *args, **kwargs):
    version_major = int(torch.__version__.split(".")[0])
    if version_major < 2:
        # signature is different between pytorch 1.x and 2.x
        # 1.x: handler(g: torch._C.Graph, n: torch._C.Node, *args, **kwargs)
        # 2.x: handler(g: torch._C.Graph, *args, **kwargs)
        _, args = args[0], args[1:]

    # kh, kw, sh, sw, ph, pw, dh, dw, g, gc, off_s, step, remove_center
    keys = ["kh_i", "kw_i", 
            "sh_i", "sw_i", 
            "ph_i", "pw_i", 
            "dh_i", "dw_i", 
            "group_i", "group_channels_i", 
            "offscale_f", 
            "step_i", "remove_center_i"]
    kw = {}
    # first two are input_feature and offset
    for k, v in zip(keys, args[2:]):
        kw[k] = v
    return g.op("custom_op::DCNv4_Plugin", args[0], args[1], **kw)


def rms_norm_symbolic(g, self, normalized_shape, weight, eps=1e-5):
    axes_list = sym_help._maybe_get_const(normalized_shape, "is")
    if axes_list is None or not axes_list:
        axes = [-1]
    else:
        axes = [-i for i in range(len(axes_list), 0, -1)]

    eps_val = sym_help._maybe_get_const(eps, "f")
    if eps_val is None:
        eps_node = eps
    else:
        eps_node = g.op("Constant", value_t=torch.tensor([eps_val], dtype=torch.float32))

    input_f32 = g.op("Cast", self, to_i=1) # 1: FLOAT
    
    two = g.op("Constant", value_t=torch.tensor([2.0], dtype=torch.float32))
    squared = g.op("Pow", input_f32, two)
    mean = g.op("ReduceMean", squared, axes_i=axes, keepdims_i=1)

    variance_eps = g.op("Add", mean, eps_node)
    std = g.op("Sqrt", variance_eps)
    
    norm = g.op("Div", input_f32, std)
    
    original_type = self.type().scalarType()
    if original_type is not None:
        norm = g.op("Cast", norm, to_i=sym_help.cast_pytorch_to_onnx[original_type])

    if weight is not None and not sym_help._is_none(weight):
        return g.op("Mul", norm, weight)
    
    return norm

register_custom_op_symbolic("aten::rms_norm", rms_norm_symbolic, 17)
register_custom_op_symbolic("prim::PythonOp", dcnv4_function_handler, 1)


@torch.no_grad()
def torch2onnx():
    model = DCNSR(in_chans=3, 
                  out_chans=3,
                  hidden_dim=64,
                  group=4,
                  depths=[2, 2, 2],
                  compress_ratio=8,
                  squeeze_factor=8,
                  exp_ratio=2,
                  up_feats=64,
                  upscale=2,
                  upscale_method='pixelshuffledirect',
                  ls_value=1e-2).cuda()

    weights = torch.load("./weights/dcnsr_x2.pth", map_location='cpu')['params_ema']
    model.load_state_dict(weights, strict=True)
    
    model.eval()

    onnx_name = './weights/dcnsr_x2.onnx'
    torch.onnx.export(model,
                      torch.rand(1, 3, 128, 128).cuda(),
                      onnx_name,
                      input_names=['input'],
                      output_names=['output'],
                      opset_version=23,
                      do_constant_folding=False,
                      training=torch.onnx.TrainingMode.EVAL,
                      dynamo=False)
    
    # import onnx
    # from onnxsim import simplify

    # # load your predefined ONNX model
    # model = onnx.load(onnx_name)

    # # convert model
    # model_simp, check = simplify(model)
    
    # assert check, "Simplified ONNX model could not be validated"
    
    # onnx.save(model_simp, onnx_name)
    # print("Simplified ONNX graphs.\n")


def main():
    torch2onnx()
    print('torch -> onnx: succeess')

if __name__ == '__main__':
    main()
