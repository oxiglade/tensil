"""Synchronized MLX FP32 projection, with original or pre-expanded weights."""
from importlib.metadata import version
import os
import struct
import sys
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

assert version('mlx') == '0.32.4' and mx.metal.is_available()
mx.set_default_device(mx.gpu)
print('mlx', version('mlx'), 'device', mx.default_device(), flush=True)
raw = np.fromfile(sys.argv[1], dtype=np.uint8)
m, g = struct.unpack_from('<II', raw)
k = 32*g
b = raw[8:8+m*g*16].reshape(m, g, 16)
exponents = raw[8+m*g*16:].reshape(m,g)
scales = exponents[:,:,None].astype(np.int32)-127
values = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], np.float32)
codes = np.stack((b & 15, b >> 4), axis=-1).reshape(m,g,32)
w = mx.array(np.ldexp(values[codes], scales).reshape(m,k)).T
mx.eval(w)
oracle = np.fromfile(sys.argv[2], dtype='<f4').reshape(8,m)
ar = np.arange(k)
blocked = 'BLOCKED_FP32' in os.environ
matched = 'MATCHED_PACKED' in os.environ
rows = (8,64,512) if blocked else (1,2,4,8,9,16,64,512)
paths = ['mlx_dense']
if matched:
    rows = (64,65)
    paths.append('mlx_packed')
    packed = mx.array(b.view('<u4').reshape(m,k//8))
    e8m0 = mx.array(exponents)
    mx.eval(packed, e8m0)
reverse = 'REVERSE_SWEEP' in os.environ
if blocked or matched: print(f'mlx_sweep,{2 if reverse else 1}', flush=True)
for n in reversed(rows) if reverse else rows:
    x = np.zeros((n,k), dtype=np.float32)
    for i, row in enumerate(x):
        t = i % 7
        if t < 5: row[[0,1,31,32,k-1][t]] = 1 if i else 1 + 2**-20
        elif t == 5: row[:] = (ar*7+3)%17-8
        else: row[:] = (1+ar%8)*np.where(ar%11<6,-1,1)
        row[k//2] += (i//7)/8
    a = mx.array(x)
    mx.eval(a)
    want = oracle[np.arange(n)%7] + (np.arange(n,dtype=np.float32)//7/8)[:,None]*oracle[7]
    want[0] *= 1 + 2**-20
    for rep in range(13):
        for path in reversed(paths) if (rep + reverse) % 2 else paths:
            start = perf_counter_ns()
            y = a @ w if path == 'mlx_dense' else mx.quantized_matmul(a, packed, e8m0, transpose=True, group_size=32, bits=4, mode='mxfp4')
            mx.eval(y)
            wall = (perf_counter_ns()-start)/1e6
            if rep == 0 or ((blocked or matched) and rep == 12):
                assert y.dtype == mx.float32
                np.testing.assert_array_equal(np.array(y),want)
            tag = 'mlx_sample' if path == 'mlx_dense' else 'mlx_packed_sample'
            print(f'{tag},{n},{rep},{wall:.6f}', flush=True)
