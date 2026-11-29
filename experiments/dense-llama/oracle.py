"""Export the pinned SmolLM2-135M weights and uncached FP64 last-token references."""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np


def capture(path, dest, ids):
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'
        f.seek(0)
        length, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(length))
    dest.mkdir(exist_ok=True)
    weights = {}
    for key, spec in header.items():
        if key == '__metadata__':
            continue
        assert spec['dtype'] == 'BF16'
        start, end = spec['data_offsets']
        bits = np.memmap(path, '<u2', 'r', offset=8+length+start, shape=tuple(spec['shape']))
        assert bits.nbytes == end - start
        bits.tofile(dest / key)
        weights[key] = (bits.astype('<u4') << 16).view('<f4').astype('f8')
    np.array(ids, '<u4').tofile(dest / 'tokens.u32')

    def rms(x, w):
        return x * w / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)

    for step in range(4):
        embed = weights['model.embed_tokens.weight']
        x = embed[ids]
        n = len(x)
        theta = np.outer(np.arange(n), 100000.0 ** (-np.arange(32)/32))
        rotor = np.exp(1j * theta[:, None, :])

        def rotate(x):
            pair = (x[..., :32] + 1j * x[..., 32:]) * rotor
            return np.concatenate((pair.real, pair.imag), axis=-1)

        for layer in range(30):
            def w(name):
                return weights[f'model.layers.{layer}.{name}.weight']
            h = rms(x, w('input_layernorm'))
            q, k, v = [(h @ w(f'self_attn.{p}_proj').T).reshape(n, -1, 64) for p in 'qkv']
            q = rotate(q)
            k = np.repeat(rotate(k), 3, axis=1)
            v = np.repeat(v, 3, axis=1)
            scores = np.einsum('thd,shd->hts', q, k) / 8
            scores[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
            p = np.exp(scores - scores.max(-1, keepdims=True))
            attn = np.einsum('hts,shd->thd', p / p.sum(-1, keepdims=True), v)
            x += attn.reshape(n, -1) @ w('self_attn.o_proj').T
            if layer == 0 and step == 1:
                np.array(ids, '<u4').tofile(dest / 'attention-ids.u32')
                x.astype('<f4').tofile(dest / 'attention-residual.f32')
            h = rms(x, w('post_attention_layernorm'))
            gate = h @ w('mlp.gate_proj').T
            up = h @ w('mlp.up_proj').T
            x += (gate / (1 + np.exp(-gate)) * up) @ w('mlp.down_proj').T
        logits = rms(x[-1], weights['model.norm.weight']) @ embed.T
        assert np.isfinite(logits).all()
        logits.astype('<f4').tofile(dest / f'logits-{step}.f32')
        ids.append(int(logits.argmax()))
        print(f'step={step} reference_id={ids[-1]}', flush=True)


if __name__ == '__main__':
    capture(Path(sys.argv[1]), Path(sys.argv[2]), list(map(int, sys.argv[3:])))
