"""Compare local stock gpt-oss-20b and its FP32-widened weights at the last logit row."""
import os
import sys
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model


def bench(checkpoint, fixture, precision, order):
    assert precision in ('fp32', 'stock') and order in ('capture', 'forward', 'reverse')
    if precision == 'fp32':
        assert os.environ.get('MLX_ENABLE_TF32') == '0'
    else:
        assert 'MLX_ENABLE_TF32' not in os.environ
    model, _ = load_model(checkpoint, lazy=True)
    if precision == 'fp32':
        model.set_dtype(mx.float32)
        # mlx-lm 0.32.2 ignores truncate=false. Its fast.rope takes periods, not inverse frequencies.
        half = model.args.head_dim // 2
        scaling = model.args.rope_scaling
        assert scaling['truncate'] is False
        turns = np.array([scaling['beta_fast'], scaling['beta_slow']])
        low, high = half * np.log(scaling['original_max_position_embeddings'] / (2*np.pi*turns)) / np.log(model.args.rope_theta)
        i = np.arange(half)
        ramp = np.clip((i-low)/(high-low), 0, 1)
        inv = (1-ramp + ramp/scaling['factor']) / model.args.rope_theta ** (i/half)
        periods = mx.array((1/inv).astype('f4'))
        mx.eval(periods)
        for layer in model.layers:
            layer.self_attn.rope._freqs = periods
    dtype = mx.float32 if precision == 'fp32' else mx.bfloat16
    assert model.lm_head.weight.dtype == model.model.embed_tokens.weight.dtype == dtype
    for layer in model.layers:
        assert layer.self_attn.q_proj.weight.dtype == layer.mlp.router.weight.dtype == dtype
        assert layer.mlp.experts.up_proj.weight.dtype == mx.uint32
        assert layer.mlp.experts.up_proj.scales.dtype == mx.uint8
    mx.eval(model.parameters())
    tokens = np.fromfile(fixture / 'tokens.u32', dtype='<u4')
    assert tokens.size >= 512
    dst = np.empty(201088, dtype='<f4')
    for n in ([512, 32] if order == 'reverse' else [32, 512]):
        samples = [[], []]
        prompt = mx.array(tokens[:n][None])
        mx.eval(prompt)
        warm = perf_counter_ns() + 3_000_000_000
        while len(samples[0]) < 21:
            cache = model.make_cache()
            ids = prompt
            pair = []
            for step, name in enumerate((f'prefill-{n}', f'decode-{n}')):
                start = perf_counter_ns()
                y = model.model(ids, cache=cache)
                logits = model.lm_head(y[:, -1:, :])
                assert logits.dtype == dtype
                logits = logits.astype(mx.float32)
                mx.eval(logits, *[x for c in cache for x in (c.keys, c.values)])
                np.copyto(dst, np.asarray(logits).reshape(-1), casting='no')
                best = dst.argmax()
                pair.append((perf_counter_ns() - start) / 1e6)
                assert all(c.offset == n + step for c in cache)
                if order == 'capture':
                    assert np.isfinite(dst).all()
                    suffix = '' if precision == 'fp32' else '.stock'
                    dst.tofile(fixture / f'{name}{suffix}.logits.bin')
                    print(name, precision, 'top1', best, flush=True)
                if step == 0:
                    ids = mx.array([[int(best)]], dtype=mx.uint32)
                    mx.eval(ids)
            if order == 'capture':
                break
            if perf_counter_ns() >= warm:
                for times, ms in zip(samples, pair):
                    times.append(ms)
        if order != 'capture':
            print(f'precision={precision} prompt={n} prefill_ms={samples[0]} decode_ms={samples[1]}', flush=True)


if __name__ == '__main__':
    root, fixture, precision, order = sys.argv[1:]
    bench(Path(root), Path(fixture), precision, order)
