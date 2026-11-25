"""Bridge stock capture IDs and compare the bounded correctness arm's four logit rows."""

import json
import math
from pathlib import Path
import struct
import sys


CASES = ('prefill-32', 'decode-32', 'prefill-512', 'decode-512')


def requests(stock):
    tokens = struct.unpack('<512I', (stock / 'tokens.u32').read_bytes())
    forced = json.loads((stock / 'forced.json').read_text())
    return [dict(prompt=list(tokens[:n]), decode_steps=1, continuation=[forced[str(n)]])
            for n in (32, 512)]


def reference(snapshot, reqs, out):
    import mlx.core as mx
    import numpy as np

    mx.set_cache_limit(128 << 20)
    cfg = json.loads((snapshot / 'config.json').read_text())
    weights = mx.load(str(snapshot / 'model.safetensors'))
    assert all(w.dtype == mx.bfloat16 for w in weights.values())
    heads, kv_heads = cfg['num_attention_heads'], cfg['num_key_value_heads']
    d = cfg['hidden_size'] // heads
    embed = weights['model.embed_tokens.weight']
    epsilon = cfg['rms_norm_eps']

    def norm(x, key):
        return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + epsilon) * weights[key].astype(mx.float32)

    def prefix(ids):
        n = len(ids)
        x = embed[mx.array(ids)].astype(mx.float32)
        pos = mx.arange(n)
        freq = mx.power(cfg['rope_theta'], -mx.arange(0, d, 2, dtype=mx.float32) / d)
        phase = pos[:, None, None] * freq[None, None, :]
        cos, sin = mx.cos(phase), mx.sin(phase)
        mask = mx.where(pos[:, None] >= pos[None, :], 0.0, -math.inf)

        def rotate(q):
            lo, hi = mx.split(q, 2, axis=-1)
            return mx.concatenate((lo * cos - hi * sin, hi * cos + lo * sin), axis=-1)

        for i in range(cfg['num_hidden_layers']):
            base = f'model.layers.{i}.'

            def project(z, key, bias=False):
                result = z @ weights[base + key + '.weight'].astype(mx.float32).T
                return result + weights[base + key + '.bias'].astype(mx.float32) if bias else result

            z = norm(x, base + 'input_layernorm.weight')
            q, k, v = (project(z, f'self_attn.{p}_proj', True).reshape(n, nh, d)
                       for p, nh in zip('qkv', (heads, kv_heads, kv_heads)))
            q = rotate(q).transpose(1, 0, 2)
            k = mx.repeat(rotate(k), heads // kv_heads, axis=1).transpose(1, 2, 0)
            v = mx.repeat(v, heads // kv_heads, axis=1).transpose(1, 0, 2)
            p = mx.softmax(q @ k / math.sqrt(d) + mask, axis=-1)
            x = x + project((p @ v).transpose(1, 0, 2).reshape(n, -1), 'self_attn.o_proj')
            z = norm(x, base + 'post_attention_layernorm.weight')
            g = project(z, 'mlp.gate_proj')
            x = x + project(g * mx.sigmoid(g) * project(z, 'mlp.up_proj'), 'mlp.down_proj')
            mx.eval(x)
        logits = norm(x[-1:], 'model.norm.weight') @ embed.astype(mx.float32).T
        mx.eval(logits)
        return np.asarray(logits).reshape(-1)

    rows = [prefix(req['prompt'] + req['continuation'][:step]) for req in reqs for step in (0, 1)]
    np.save(out, np.stack(rows))


def compare(stock, tensil, oracle):
    import numpy as np

    actual = np.asarray([json.loads(line) for line in tensil.read_text().splitlines()], dtype=np.float32)
    fp32 = np.load(oracle)
    assert actual.ndim == 2 and actual.shape == fp32.shape and actual.shape[0] == len(CASES)
    forced = json.loads((stock / 'forced.json').read_text())

    def nll(row, target):
        shifted = row.astype(np.float64) - row.max()
        return float(np.log(np.exp(shifted).sum()) - shifted[target])

    ok = True
    for case, row, ref in zip(CASES, actual, fp32):
        stock_row = np.fromfile(stock / f'{case}.logits.bin', dtype='<f4')
        phase, length = case.split('-')
        target = forced[length] if phase == 'prefill' else int(stock_row.argmax())
        for label, expected in (('stock-bf16', stock_row), ('independent-fp32', ref)):
            assert expected.shape == row.shape and np.isfinite([row, expected]).all()
            delta = row.astype(np.float64) - expected
            maximum, rms = float(np.abs(delta).max()), float(np.sqrt(np.mean(delta ** 2)))
            top = int(row.argmax()), int(expected.argmax())
            print(json.dumps(dict(case=case, reference=label, top1=top, max_abs=maximum, rms=rms,
                                  target=target, target_kind='forced' if phase == 'prefill' else 'stock-top1',
                                  target_logits=[float(row[target]), float(expected[target])],
                                  target_nll=[nll(row, target), nll(expected, target)])))
            if label == 'independent-fp32':
                ok &= top[0] == top[1] and maximum < 0.002
    if not ok:
        sys.exit('independent FP32 agreement check failed (top-1 or max abs >= 0.002)')


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    paths = [Path(arg) for arg in args]
    if mode == 'requests':
        print(json.dumps(requests(*paths)))
    elif mode == 'reference':
        snapshot, request_path, out = paths
        reference(snapshot, json.loads(request_path.read_text()), out)
    elif mode == 'compare':
        compare(*paths)
    else:
        sys.exit('expected requests, reference, or compare')
