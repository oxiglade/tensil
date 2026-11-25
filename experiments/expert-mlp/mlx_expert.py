import argparse
from importlib.metadata import version
from pathlib import Path
import struct
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np


def packed(path, outputs, inputs):
    data = np.fromfile(path, dtype=np.uint8)
    m, g = struct.unpack_from('<II', data)
    if (m, 32 * g) != (outputs, inputs) or data.size != 8 + m * g * 17:
        raise ValueError(f'{path}: unexpected MXFP4 dimensions or length')
    stop = 8 + m * g * 16
    words = data[8:stop].view('<u4').reshape(m, inputs // 8)
    scales = data[stop:].reshape(m, g)
    return words, scales


def f32(path, shape):
    a = np.fromfile(path, dtype='<f4').reshape(shape)
    if not np.isfinite(a).all():
        raise ValueError(f'{path}: nonfinite FP32 value')
    return a


def project(x, w, scales):
    return mx.quantized_matmul(x, w, scales, transpose=True, group_size=32,
                               bits=4, mode='mxfp4')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('fixture', type=Path)
    parser.add_argument('order', choices=('forward', 'reverse'))
    args = parser.parse_args()
    if version('mlx') != '0.32.4' or not mx.metal.is_available():
        raise RuntimeError('requires MLX 0.32.4 and Metal')
    mx.set_default_device(mx.gpu)
    rows = (1, 64) if args.order == 'forward' else (64, 1)
    print(f'mlx={version("mlx")} numpy={np.__version__} device={mx.default_device()} order={args.order}', flush=True)

    start = perf_counter_ns()
    p = args.fixture
    w1, s1 = packed(p / 'mlp1.bin', 5760, 2880)
    w2, s2 = packed(p / 'mlp2.bin', 2880, 2880)
    b1 = f32(p / 'b1.bin', (5760,))
    b2 = f32(p / 'b2.bin', (2880,))
    host_x = f32(p / 'input.bin', (64, 2880))
    want = f32(p / 'output.bin', (64, 2880))
    read_ms = (perf_counter_ns() - start) / 1e6

    start = perf_counter_ns()
    w1, s1, w2, s2, b1, b2 = map(mx.array, (w1, s1, w2, s2, b1, b2))
    inputs = {n: mx.array(np.ascontiguousarray(host_x[:n])) for n in rows}
    mx.eval(w1, s1, w2, s2, b1, b2, *inputs.values())
    mx.synchronize()
    prepare_ms = (perf_counter_ns() - start) / 1e6
    print(f'file_read_ms={read_ms:.6f} prepare_upload_ms={prepare_ms:.6f}', flush=True)

    for n in rows:
        x = inputs[n]
        dst = np.empty((n, 2880), dtype=np.float32)
        dst.fill(np.nan)
        ref = want[:n].astype(np.float64)
        peak = np.max(np.abs(ref), axis=1)
        mx.synchronize()
        samples = []
        deadline = perf_counter_ns() + 3_000_000_000
        first = None
        while len(samples) < 101:
            start = perf_counter_ns()
            z = project(x, w1, s1) + b1
            gate = mx.minimum(z[:, ::2], 7)
            linear = mx.clip(z[:, 1::2], -7, 7)
            h = (gate * mx.sigmoid(1.702 * gate)) * (linear + 1)
            y = project(h, w2, s2) + b2
            mx.eval(y)
            np.copyto(dst, np.asarray(y), casting='no')
            ms = (perf_counter_ns() - start) / 1e6
            timed = perf_counter_ns() >= deadline
            rep = len(samples) if timed else -1
            if timed:
                samples.append(ms)
            if first is None or rep in (0, 100):
                if first is None:
                    first = ms
                if not np.isfinite(dst).all():
                    raise ValueError(f'{n=} {rep=}: nonfinite output')
                delta = dst.astype(np.float64) - ref
                for i, row in enumerate(delta):
                    max_abs = np.max(np.abs(row))
                    rms = np.sqrt(np.mean(row**2))
                    ref_rms = np.sqrt(np.mean(ref[i]**2))
                    rel_rms = rms / ref_rms if ref_rms else (0. if rms == 0 else np.inf)
                    peak_ratio = max_abs / peak[i] if peak[i] else (0. if max_abs == 0 else np.inf)
                    print(f'error rows={n} rep={rep} row={i} max_abs={max_abs:.9g} rms={rms:.9g} rel_rms={rel_rms:.9g} peak_ratio={peak_ratio:.9g}')
                if not np.all(np.max(np.abs(delta), axis=1) <= 1e-4 * peak):
                    raise ValueError(f'{n=} {rep=}: exceeded 1e-4 of reference row peak')
        print(f'wall_ms rows={n} first={first:.6f} warm_median={median(samples):.6f} samples={samples}', flush=True)


if __name__ == '__main__':
    main()
