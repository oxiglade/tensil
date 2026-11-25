import argparse
from pathlib import Path

import numpy as np

from expert import expand


def read(path, shape):
    return np.fromfile(path, dtype='<f4').reshape(shape)


def project(x, w):
    # Vectorize over batch/output only. Separate ufuncs round each multiplication
    # before the next FP32 add, in increasing input order from positive zero.
    w = np.ascontiguousarray(w.T, dtype=np.float32)
    sums = np.zeros((len(x), w.shape[1]), dtype=np.float32)
    product = np.empty_like(sums)
    for k, column in enumerate(w):
        np.multiply(x[:, k, None], column, out=product)
        np.add(sums, product, out=sums)
    return sums


def check(out, backend):
    x = read(out / 'input.bin', (64, 2880))
    w1, w2 = (expand(out / f'mlp{i}.bin') for i in (1, 2))
    for rows in (1, 64):
        prefix = f'{backend}-{rows}'
        h = read(out / f'{prefix}-h.bin', (rows, 2880))
        for stage, source, w in [('up', x[:rows], w1), ('down', h, w2)]:
            path = out / f'{prefix}-{stage}.bin'
            expected = project(source, w)
            got = read(path, expected.shape)
            assert np.isfinite(expected).all(), f'nonfinite FP32 oracle: {path}'
            bad = got.astype('<f4', copy=False).view('<u4') != expected.astype('<f4', copy=False).view('<u4')
            if bad.any():
                r, c = np.argwhere(bad)[0]
                raise AssertionError(f'{path}: {np.count_nonzero(bad)} mismatches; first [{r}, {c}] '
                                     f'got {got[r, c]!r}, expected {expected[r, c]!r}')
            print(f'{path.name}: {expected.size} exact FP32 outputs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--backend', choices=('scalar', 'cuda', 'metal'), default='scalar')
    args = parser.parse_args()
    check(args.directory, args.backend)
