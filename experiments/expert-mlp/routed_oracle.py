import argparse
import json
from pathlib import Path

import numpy as np

from expert import expand, sha


def captured(directory, n):
    x = np.fromfile(directory / f'{n}-x.bin', '<f4').reshape(n, 2880).astype('f8')
    ids = np.fromfile(directory / f'{n}-ids.bin', '<u4').reshape(n, 4)
    gates = np.fromfile(directory / f'{n}-gates.bin', '<f4').reshape(n, 4).astype('f8')
    assert np.isfinite(x).all() and np.isfinite(gates).all() and (gates >= 0).all()
    assert (ids < 32).all() and (np.diff(np.sort(ids, axis=1), axis=1) != 0).all()
    assert np.allclose(gates.sum(axis=1), 1., rtol=0., atol=0.005)
    return x, ids, gates


def expert_sum(directory, x, ids, gates):
    parts = np.full((len(x), 4, 2880), np.nan, dtype='f8')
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
    return out


def softmax(scores):
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def round_bf16(values):
    bits = values.astype('<f4').view('<u4')
    rounded = bits + 0x7fff + ((bits >> 16) & 1)
    return (rounded & np.uint32(0xffff0000)).view('<f4').astype('f8')


def computed(directory, assets):
    header = json.loads((assets / 'header-0.json').read_bytes())
    raw = np.memmap(assets / 'bf16.raw', dtype='<u2', mode='r')

    def router(field, shape):
        spec = header[f'model.layers.0.mlp.router.{field}']
        assert spec['shape'] == shape and spec['dtype'] == 'BF16'
        a, b = spec['data_offsets']
        return raw[a//2:b//2].reshape(shape)

    w = router('weight', [32, 2880])
    w.tofile(directory / 'router-weight.bf16')
    w = (w.astype('<u4') << 16).view('<f4').astype('f8')
    bias = (router('bias', [32]).astype('<u4') << 16).view('<f4')
    bias.tofile(directory / 'router-bias.bin')
    counts = np.zeros(32, dtype=int)
    for n in (1, 32):
        x, captured_ids, captured_gates = captured(directory, n)
        scores = x @ w.T + bias
        assert np.isfinite(scores).all()
        five = np.argsort(-scores, axis=1, kind='stable')[:, :5]
        best = np.take_along_axis(scores, five, axis=1)
        gaps = -np.diff(best, axis=1)
        assert (gaps > 1e-4).all(), gaps.min(axis=0)
        ids = five[:, :4].astype('<u4')
        gates = softmax(best[:, :4])
        by_capture_id = np.take_along_axis(scores, captured_ids, axis=1)
        capture_prediction = round_bf16(softmax(round_bf16(by_capture_id)))
        set_errors = np.count_nonzero(np.any(np.sort(ids) != np.sort(captured_ids), axis=1))
        gate_errors = np.count_nonzero(capture_prediction != captured_gates)
        print(f'tokens={n} capture_set_errors={set_errors} capture_gate_errors={gate_errors} '
              f'min_adjacent_gaps={gaps.min(axis=0).tolist()}', flush=True)
        assert set_errors == 0 and gate_errors == 0
        counts += np.bincount(ids.ravel(), minlength=32)
        out = expert_sum(directory, x, ids, gates)
        ids.tofile(directory / f'{n}-computed-ids.bin')
        out.tofile(directory / f'{n}-computed-ref.bin')
        print(f'tokens={n} computed_oracle_sha256={sha(out.tobytes())}', flush=True)
    print(f'rows=33 expert_counts={counts.tolist()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--computed', metavar='ASSETS', type=Path)
    args = parser.parse_args()
    if args.computed:
        computed(args.directory, args.computed)
    else:
        for n in (1, 512):
            out = expert_sum(args.directory, *captured(args.directory, n))
            out.tofile(args.directory / f'{n}-ref.bin')
            print(f'tokens={n} oracle_sha256={sha(out.tobytes())}', flush=True)
