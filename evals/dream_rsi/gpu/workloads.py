"""Reference loading and CUDA implementations of the two benchmark forwards."""

from ctypes import c_float, c_int, c_void_p
from importlib import import_module
from math import prod


KERNELBENCH_REVISION = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
TASK_IDS = {"layernorm": "kb_l1_40_layernorm", "convmax": "kb_l2_43_convmax"}
_BLOCK = 256
_LAYER_TILE = 4096


def reference_for(task: str):
    return import_module(f".references.{task}", __package__)


def _layernorm(torch, compiler, module, reference):
    partials_kernel = compiler.kernel(module, "layernorm_partials")
    rows_kernel = compiler.kernel(module, "layernorm_rows")
    affine_kernel = compiler.kernel(module, "layernorm_affine")
    layer = reference.ln
    width = prod(layer.normalized_shape)
    tiles = (width + _LAYER_TILE - 1) // _LAYER_TILE

    def forward(x):
        x = x.contiguous()
        rows = x.numel() // width
        partials = x.new_empty((rows, tiles, 3))
        stats = x.new_empty((rows, 2))
        output = torch.empty_like(x)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        inp = c_void_p(x.data_ptr())
        partial_ptr = c_void_p(partials.data_ptr())
        stats_ptr = c_void_p(stats.data_ptr())
        compiler.launch(partials_kernel, (tiles, rows), _BLOCK, stream,
                        inp, partial_ptr, c_int(width), c_int(_LAYER_TILE))
        compiler.launch(rows_kernel, (rows, 1), _BLOCK, stream,
                        partial_ptr, stats_ptr, c_int(tiles), c_float(layer.eps))
        compiler.launch(affine_kernel, ((width + _BLOCK - 1) // _BLOCK, rows), _BLOCK, stream,
                        inp, c_void_p(layer.weight.data_ptr()), c_void_p(layer.bias.data_ptr()),
                        stats_ptr, c_void_p(output.data_ptr()), c_int(width))
        return output

    return forward


def _convmax(torch, compiler, module, reference):
    reduce_kernel = compiler.kernel(module, "convmax_reduce")

    def forward(x):
        pooled = reference.max_pool(reference.conv(x)).contiguous()
        batch, channels, *spatial = pooled.shape
        sites = prod(spatial)
        output = pooled.new_empty((batch, 1, *spatial))
        stream = torch.cuda.current_stream(x.device).cuda_stream
        compiler.launch(reduce_kernel, ((sites + _BLOCK - 1) // _BLOCK, batch), _BLOCK, stream,
                        c_void_p(pooled.data_ptr()), c_void_p(output.data_ptr()), c_int(channels), c_int(sites))
        return output

    return forward


CANDIDATES = {"layernorm": _layernorm, "convmax": _convmax}
