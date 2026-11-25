import argparse
from pathlib import Path

import numpy as np

from expert import expand, sha


def reference(directory, n):
    x = np.fromfile(directory / f'{n}-x.bin', '<f4').reshape(n, 2880).astype('f8')
    ids = np.fromfile(directory / f'{n}-ids.bin', '<u4').reshape(n, 4)
    gates = np.fromfile(directory / f'{n}-gates.bin', '<f4').reshape(n, 4).astype('f8')
    assert np.isfinite(x).all() and np.isfinite(gates).all() and (gates >= 0).all()
    assert (ids < 32).all() and (np.diff(np.sort(ids, axis=1), axis=1) != 0).all()
    assert np.allclose(gates.sum(axis=1), 1., rtol=0., atol=0.005)
    parts = np.full((n, 4, 2880), np.nan, dtype='f8')
    for e in np.unique(ids):
        tokens, lanes = np.where(ids == e)
        path = directory / f'expert-{e}'
        b1 = np.fromfile(path / 'b1.bin', '<f4').reshape(5760)
        b2 = np.fromfile(path / 'b2.bin', '<f4').reshape(2880)
        up = x[tokens] @ expand(path / 'mlp1.bin').T + b1
        g = np.minimum(up[:, ::2], 7.)
        linear = np.clip(up[:, 1::2], -7., 7.)
        hidden = (g * np.exp(-np.logaddexp(0., -1.702*g))) * (linear + 1.)
        down = hidden @ expand(path / 'mlp2.bin').T + b2
        parts[tokens, lanes] = down * gates[tokens, lanes, None]
    out = parts.sum(axis=1).astype('<f4')
    assert np.isfinite(out).all()
    out.tofile(directory / f'{n}-ref.bin')
    print(f'tokens={n} oracle_sha256={sha(out.tobytes())}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    for n in (1, 512):
        reference(args.directory, n)
