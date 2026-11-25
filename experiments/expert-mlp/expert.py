import argparse
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen

import numpy as np

URL = 'https://huggingface.co/openai/gpt-oss-20b/resolve/6cee5e81ee83917806bbde320786a8fb61efebee/original/model.safetensors'
MLP1_SHA = '3bef09f2a353ca51a575a717083c317ed2e7565e8cf2a321c4806637d571b816'
E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
FILES = 'mlp1.bin mlp2.bin b1.bin b2.bin input.bin output.bin'.split()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_range(name, start, size):
    end = start + size - 1
    print(f'{name}: bytes {start}-{end} ({size})', flush=True)
    req = Request(f'{URL}?range={start}-{end}', headers={'Range': f'bytes={start}-{end}'})
    try:
        with urlopen(req, timeout=90) as response:
            if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
                raise ValueError('server did not return the requested checkpoint range')
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError('truncated checkpoint range')
        return data
    except Exception as error:
        raise RuntimeError(f'{name}: failed checkpoint range {start}-{end}') from error


def fetch(out, cached_mlp1):
    size, = struct.unpack('<Q', read_range('header length', 0, 8))
    header = json.loads(read_range('header', 8, size))

    def expert(name, spec, length, dtype):
        first, last = spec['data_offsets']
        assert spec['dtype'] == dtype and last - first == spec['shape'][0] * length
        return read_range(name, 8 + size + first, length)

    for i in (1, 2):
        key = f'block.0.mlp.mlp{i}'
        code = header[key + '_weight.blocks']
        scale = header[key + '_weight.scales']
        bias = header[key + '_bias']
        experts, outputs, groups, packing = code['shape']
        assert (experts, outputs, groups, packing) == (32, 5760 if i == 1 else 2880, 90, 16)
        assert scale['shape'] == [experts, outputs, groups] and bias['shape'] == [experts, outputs]
        try:
            packed = (struct.pack('<II', outputs, groups)
                      + expert(key + ' codes', code, outputs * groups * 16, 'U8')
                      + expert(key + ' scales', scale, outputs * groups, 'U8'))
        except RuntimeError as error:
            if i != 1 or cached_mlp1 is None:
                raise
            packed = cached_mlp1.read_bytes()
            if sha(packed) != MLP1_SHA:
                raise ValueError('cached mlp1 SHA-256 does not match pilot') from error
            print(f'{error}; using verified pilot cache', flush=True)
        if i == 1:
            assert sha(packed) == MLP1_SHA
        (out / f'mlp{i}.bin').write_bytes(packed)
        raw = expert(key + ' bias', bias, outputs * 2, 'BF16')
        (np.frombuffer(raw, dtype='<u2').astype('<u4') << 16).astype('<u4').tofile(out / f'b{i}.bin')


def inputs(width, gain):
    # Exact integer xorshift stream, then FP64 affine mapping and one FP32 rounding.
    state = 0x2bc95e27
    samples = np.empty((64, width), dtype='<f4')
    for row in samples:
        for i in range(width):
            state ^= (state << 13) & 0xffffffff
            state ^= state >> 17
            state ^= (state << 5) & 0xffffffff
            row[i] = (state / 2**31 - 1) * gain
    assert np.any(samples[0]) and np.unique(samples, axis=0).shape[0] == 64
    return samples


def expand(path):
    raw = path.read_bytes()
    outputs, groups = struct.unpack_from('<II', raw)
    assert len(raw) == 8 + outputs * groups * 17
    codes = np.frombuffer(raw, np.uint8, outputs * groups * 16, 8).reshape(outputs, groups, 16)
    e = np.frombuffer(raw, np.uint8, outputs * groups, 8 + codes.size).reshape(outputs, groups)
    assert np.all(e != 255)
    powers = np.exp2(e.astype(np.float64) - 127.)[..., None]
    dense = np.empty((outputs, groups, 32), dtype=np.float64)
    dense[..., ::2] = E2M1[codes % 16] * powers
    dense[..., 1::2] = E2M1[codes // 16] * powers
    return dense.reshape(outputs, groups * 32)


def oracle(out, gain):
    x = inputs(2880, gain)
    w1, w2 = (expand(out / f'mlp{i}.bin') for i in (1, 2))
    b1, b2 = (np.fromfile(out / f'b{i}.bin', dtype='<f4').astype(np.float64) for i in (1, 2))
    a = x.astype(np.float64) @ w1.T + b1
    even, odd = a[:, ::2], a[:, 1::2]
    counts = tuple(int(np.count_nonzero(mask)) for mask in (even > 7, odd < -7, odd > 7))
    print('input min/max/RMS:', float(x.min()), float(x.max()), np.sqrt(np.mean(x.astype(np.float64)**2)))
    print('row 0 min/max:', float(x[0].min()), float(x[0].max()))
    print('affine 1 gate min/max:', even.min(), even.max(), 'linear min/max:', odd.min(), odd.max())
    print('clamp counts gate-high/linear-low/linear-high:', counts)
    gate = np.minimum(even, 7.)
    linear = np.clip(odd, -7., 7.)
    z = (gate / (1. + np.exp(-1.702 * gate))) * (linear + 1.)
    y = (z @ w2.T + b2).astype('<f4')
    assert np.isfinite(y).all()
    print('output min/max:', float(y.min()), float(y.max()))
    if not all(counts):
        raise ValueError('fixture must exercise all three clamp directions')
    x.tofile(out / 'input.bin')
    y.tofile(out / 'output.bin')
    for name in FILES:
        data = (out / name).read_bytes()
        print(f'{name} {len(data)} bytes sha256={sha(data)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--cached-mlp1', type=Path)
    parser.add_argument('--oracle-only', action='store_true')
    parser.add_argument('--gain', type=float, default=2.25)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if not args.oracle_only:
        fetch(args.directory, args.cached_mlp1)
    oracle(args.directory, args.gain)
