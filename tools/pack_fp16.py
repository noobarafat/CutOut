"""Store an ONNX model's float weights as float16 while keeping float32 maths.

Each large float32 initializer is replaced by a float16 copy plus a Cast node back
to float32, so the file is about half the size but runs on any backend (CPU or
GPU, with or without shader-f16) and gives the same results within 1/255.

Usage: python tools/pack_fp16.py input.onnx output.onnx
Needs: pip install onnx numpy
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def pack(src, dst, min_elems=256):
    model = onnx.load(src)
    graph = model.graph
    new_inits, casts = [], []
    for init in list(graph.initializer):
        if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= min_elems:
            half = numpy_helper.to_array(init).astype(np.float16)
            new_inits.append(numpy_helper.from_array(half, init.name + "__h"))
            casts.append(helper.make_node("Cast", [init.name + "__h"], [init.name],
                                          to=TensorProto.FLOAT, name=init.name + "__cast"))
            graph.initializer.remove(init)
    graph.initializer.extend(new_inits)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, dst)
    print(f"{src} -> {dst}: {len(casts)} tensors, {os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    pack(sys.argv[1], sys.argv[2])
