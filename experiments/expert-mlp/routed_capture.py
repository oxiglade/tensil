import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import resource
import struct
import sys
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import gpt_oss, switch_layers
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import RotatingKVCache
import numpy as np
from tokenizers import Tokenizer


ASSETS = Path('assets')
FIXTURE = Path('fixture')
K = 2880
E = 32


def raw(path, dtype, shape):
    a = np.fromfile(path, dtype=dtype).reshape(shape)
    assert np.isfinite(a).all()
    return a


def capture():
    prompt = ''.join(
        f'Plot {i}: A small garden has basil, mint, and thyme. '
        f'The gardener records sunlight, rainfall, and the height of each plant.\n'
        for i in range(1, 65)
    )
    ids = Tokenizer.from_file(str(ASSETS / 'tokenizer.json')).encode(prompt, add_special_tokens=False).ids[:513]
    assert len(ids) == 513
    Path('prompt.txt').write_text(prompt)
    np.asarray(ids, dtype='<u4').tofile('tokens.u32')
    print(f'prefill tokens={len(ids)-1} continuation token={ids[-1]}', flush=True)

    cfg = gpt_oss.ModelArgs.from_dict(json.loads((ASSETS / 'config.json').read_text()))
    assert (cfg.hidden_size, cfg.num_local_experts, cfg.num_experts_per_tok) == (K, E, 4)
    assert cfg.layer_types[0] == 'sliding_attention'
    layer = gpt_oss.TransformerBlock(cfg)
    h0 = json.loads((ASSETS / 'header-0.json').read_text())
    weights = np.memmap(ASSETS / 'bf16.raw', dtype='<u2', mode='r')
    prefix = 'model.layers.0.'
    dense = []
    for key, spec in h0.items():
        if not key.startswith(prefix) or '.experts.' in key:
            continue
        assert spec['dtype'] == 'BF16'
        a, b = spec['data_offsets']
        dense.append((key.removeprefix(prefix), mx.array(weights[a//2:b//2].reshape(spec['shape'])).view(mx.bfloat16)))
    layer.load_weights(dense, strict=False)

    emb = np.memmap(ASSETS / 'embed.raw', dtype='<u2', mode='r', shape=(cfg.vocab_size, K))
    xall = mx.array(emb[ids]).view(mx.bfloat16)
    cache = RotatingKVCache(max_size=cfg.sliding_window)
    for start, end in ((0, 512), (512, 513)):
        x = xall[None, start:end]
        before = cache.offset
        mask = create_attention_mask(x, cache, window_size=cfg.sliding_window)
        x = x + layer.self_attn(layer.input_layernorm(x), mask, cache)
        x = layer.post_attention_layernorm(x)
        scores, top = gpt_oss.mlx_topk(layer.mlp.router(x), k=4, axis=-1)
        gates = mx.softmax(scores, axis=-1, precise=True)
        print(f'capture rows={end-start} cache_offset={before}->{cache.offset} x={x.dtype} logits={scores.dtype} gates={gates.dtype}', flush=True)
        assert (before, cache.offset) == (start, end)
        x, top, gates = (np.asarray(a.squeeze(0)) for a in (x.astype(mx.float32), top.astype(mx.uint32), gates.astype(mx.float32)))
        assert np.isfinite(x).all() and np.isfinite(gates).all() and (top < E).all()
        assert (np.diff(np.sort(top, axis=-1), axis=-1) != 0).all()
        assert (gates > 0).all() and np.max(np.abs(gates.sum(-1)-1)) < 0.005
        print(f'counts {np.bincount(top.ravel(), minlength=E).tolist()} gate_sum_max_error={np.max(np.abs(gates.sum(-1)-1)):.8g}')
        for label, data, dtype in [('x', x, '<f4'), ('ids', top, '<u4'), ('gates', gates, '<f4')]:
            data.astype(dtype, copy=False).tofile(FIXTURE / f'{end-start}-{label}.bin')

    packed = np.memmap(ASSETS / 'packed.raw', dtype='u1', mode='r')
    first = h0[prefix + 'mlp.experts.down_proj_blocks']['data_offsets'][0]
    for proj, out, name in ((1, 2*K, 'gate_up_proj'), (2, K, 'down_proj')):
        arrays = []
        for suffix, dtype, disk_type in [('blocks', 'U8', 'u1'), ('scales', 'U8', 'u1'), ('bias', 'BF16', '<u2')]:
            spec = h0[f'{prefix}mlp.experts.{name}_{suffix}']
            assert spec['dtype'] == dtype
            a, b = spec['data_offsets']
            source, offset = (weights.view('u1'), 0) if suffix == 'bias' else (packed, first)
            arrays.append(source[a-offset:b-offset].view(disk_type).reshape(spec['shape']))
        codes, scales, bias = arrays
        assert codes.shape == (E, out, 90, 16) and scales.shape == (E, out, 90)
        assert (scales != 255).all()
        for e in range(E):
            dest = FIXTURE / f'expert-{e}'
            dest.mkdir(exist_ok=True)
            with (dest / f'mlp{proj}.bin').open('wb') as f:
                f.write(struct.pack('<II', out, 90))
                f.write(codes[e].tobytes())
                f.write(scales[e].tobytes())
            (bias[e].astype('<u4') << 16).astype('<u4').tofile(dest / f'b{proj}.bin')
    write_manifest()


def write_manifest():
    files = [Path('prompt.txt'), Path('tokens.u32'), *ASSETS.glob('*.json'), *FIXTURE.glob('**/*.bin')]
    with Path('manifest.sha256').open('w') as out:
        for path in sorted(files):
            with path.open('rb') as f:
                print(f'{hashlib.file_digest(f, "sha256").hexdigest()}  {path}', file=out)


def load_experts():
    args = gpt_oss.ModelArgs.from_dict(json.loads((ASSETS / 'config.json').read_text()))
    block = gpt_oss.MLPBlock(args)
    nn.quantize(block.experts, group_size=32, bits=4, mode='mxfp4')
    params = {name: [] for name in ('gate_proj', 'up_proj', 'down_proj')}
    packed_bytes = 0
    for expert in range(E):
        d = FIXTURE / f'expert-{expert}'
        for proj, out, dests in [(1, 2*K, ('gate_proj', 'up_proj')), (2, K, ('down_proj',))]:
            blob = (d / f'mlp{proj}.bin').read_bytes()
            assert struct.unpack_from('<II', blob) == (out, 90)
            stop = 8 + out*K//2
            w = np.frombuffer(blob[8:stop], dtype='<u4').reshape(out, K//8)
            s = np.frombuffer(blob[stop:], dtype='u1').reshape(out, 90)
            b = raw(d / f'b{proj}.bin', '<f4', (out,))
            packed_bytes += w.nbytes + s.nbytes + b.nbytes
            for idx, name in enumerate(dests):
                step = slice(idx, None, len(dests))
                params[name].append((w[step], s[step], b[step]))
    for name, rows in params.items():
        for attr, column in zip(('weight', 'scales', 'bias'), zip(*rows)):
            setattr(block.experts[name], attr, mx.array(np.stack(column)))
    mx.eval(block.experts.parameters())
    mx.synchronize()
    print(f'packed_weight_and_f32_bias_bytes={packed_bytes} peak_rss_bytes={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}', flush=True)
    return block.experts


def replay(mode, order, sizes):
    experts = load_experts()
    for n in (sizes if order == 'forward' else reversed(sizes)):
        def load(label, dtype, shape):
            return raw(FIXTURE / f'{n}-{label}.bin', dtype, shape)

        x, top, gates = (mx.array(a[None]) for a in (load('x','<f4',(n,K)), load('ids','<u4',(n,4)), load('gates','<f4',(n,4))))
        assert (x.dtype, top.dtype, gates.dtype) == (mx.float32, mx.uint32, mx.float32)
        mul = gates[..., None]
        mx.eval(x, top, gates, mul)
        mx.synchronize()
        dst = np.empty((n, K), dtype='<f4')
        ref_path = FIXTURE / f'{n}-ref.bin'
        ref = raw(ref_path, '<f4', (n,K)).astype('f8') if ref_path.exists() else None
        samples = []
        deadline = perf_counter_ns() + (3_000_000_000 if mode == 'time' else 0)
        while len(samples) < (101 if mode == 'time' else 1):
            t0 = perf_counter_ns()
            y = (experts(x, top) * mul).sum(axis=-2)
            mx.eval(y)
            np.copyto(dst, np.asarray(y)[0], casting='no')
            t1 = perf_counter_ns()
            if t1 >= deadline:
                samples.append((t1-t0)/1000)
        assert y.dtype == mx.float32 and y.shape == (1, n, K)
        assert np.isfinite(dst).all()
        if ref is not None:
            err = np.max(np.abs(dst.astype('f8') - ref), axis=1)
            peak = np.max(np.abs(ref), axis=1)
            print(f'rows={n} oracle_max_abs={max(err):.9g} oracle_max_row_ratio={max(err/peak):.9g}', flush=True)
            assert (err <= 1e-4 * peak).all()
        elif mode == 'time':
            raise RuntimeError('timing requires the independent FP64 oracle')
        if mode == 'dump':
            dst.tofile(f'{n}-mlx.bin')
        else:
            a = sorted(samples)
            print(f'rows={n} median_us={a[50]} p90_us={a[90]} samples_us={samples}', flush=True)
    print(f'peak_rss_bytes={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}')


if __name__ == '__main__':
    for module in (gpt_oss, switch_layers):
        path = Path(inspect.getfile(module))
        print(f'{path.name} SHA256={hashlib.sha256(path.read_bytes()).hexdigest()}')
    print('versions', {p:version(p) for p in ('mlx', 'mlx-metal', 'mlx-lm', 'tokenizers', 'numpy')})
    if sys.argv[1] == 'capture':
        capture()
    elif sys.argv[1] == 'prefix32':
        for name, width in [('x', K), ('ids', 4), ('gates', 4), ('ref', K)]:
            source = FIXTURE / f'512-{name}.bin'
            data = source.read_bytes()
            assert len(data) == 512 * width * 4
            (FIXTURE / f'32-{name}.bin').write_bytes(data[:32 * width * 4])
        write_manifest()
    else:
        replay(sys.argv[1], sys.argv[2], tuple(map(int, sys.argv[3:])) or (1, 512))
