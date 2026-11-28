"""Check native-shard loading and cached decoding against full-prefix Python math."""

import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile


def project(x, weights, bias=None):
    y = [sum(a * b for a, b in zip(x, row)) for row in weights]
    return y if bias is None else add(y, bias)


def add(x, y):
    return [a + b for a, b in zip(x, y)]


def norm(x, weights):
    scale = math.sqrt(sum(a * a for a in x) / len(x) + 0.003)
    return [a * b / scale for a, b in zip(x, weights)]


def rotate(x, pos):
    result = []
    for a, b, c, d in zip(x[::4], x[1::4], x[2::4], x[3::4]):
        u, v = pos, pos / math.sqrt(19.0)
        result += [a * math.cos(u) - c * math.sin(u), b * math.cos(v) - d * math.sin(v),
                   c * math.cos(u) + a * math.sin(u), d * math.cos(v) + b * math.sin(v)]
    return result


def oracle(weights, ids):
    embed = weights['model.embed_tokens.weight']
    x = [embed[i] for i in ids]
    for layer in range(2):
        def w(name):
            return weights[f'model.layers.{layer}.{name}']

        z = [norm(row, w('input_layernorm.weight')) for row in x]
        q, k, v = ([project(row, w(f'self_attn.{p}_proj.weight'), w(f'self_attn.{p}_proj.bias'))
                    for row in z] for p in 'qkv')
        q = [rotate(row, pos) for pos, row in enumerate(q)]
        k = [rotate(row, pos) for pos, row in enumerate(k)]
        result = []
        for pos, qr in enumerate(q):
            mixed = []
            for head in range(4):
                at = (head // 2) * 4
                qh = qr[head * 4:head * 4 + 4]
                scores = [sum(a * b for a, b in zip(qh, kr[at:at + 4])) / 2 for kr in k[:pos + 1]]
                probs = [math.exp(s - max(scores)) for s in scores]
                mixed += [sum(p * row[i] for p, row in zip(probs, v)) / sum(probs)
                          for i in range(at, at + 4)]
            r = add(x[pos], project(mixed, w('self_attn.o_proj.weight')))
            z = norm(r, w('post_attention_layernorm.weight'))
            g, u = (project(z, w(f'mlp.{name}_proj.weight')) for name in ('gate', 'up'))
            result.append(add(r, project([a * b / (1 + math.exp(-a)) for a, b in zip(g, u)],
                                         w('mlp.down_proj.weight'))))
        x = result
    return project(norm(x[-1], weights['model.norm.weight']), embed)


def fixture(root):
    config = dict(model_type='qwen2', hidden_act='silu', hidden_size=16, intermediate_size=21,
                  num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2, vocab_size=13,
                  max_position_embeddings=12, rms_norm_eps=0.003, rope_theta=19.0,
                  tie_word_embeddings=True)
    (root / 'config.json').write_text(json.dumps(config))
    shapes = {'model.embed_tokens.weight': [13, 16], 'model.norm.weight': [16]}
    for i in range(2):
        for name, shape in [('input_layernorm.weight', [16]), ('post_attention_layernorm.weight', [16]),
                            *[(f'self_attn.{p}_proj.weight', [n, 16])
                              for p, n in zip('qkvo', [16, 8, 8, 16])],
                            *[(f'self_attn.{p}_proj.bias', [n]) for p, n in zip('qkv', [16, 8, 8])],
                            ('mlp.gate_proj.weight', [21, 16]), ('mlp.up_proj.weight', [21, 16]),
                            ('mlp.down_proj.weight', [16, 21])]:
            shapes[f'model.layers.{i}.{name}'] = shape

    rng = random.Random(37)
    weights, index, shards = {}, {}, []
    for i in range(2):
        path = root / f'fixture-{i}.safetensors'
        header, payload = {}, bytearray()
        for key in list(shapes)[i::2]:
            shape = shapes[key]
            center = 1 if 'norm.weight' in key else 0
            bits = [struct.pack('<f', center + rng.uniform(-0.47, 0.47))[2:]
                    for _ in range(math.prod(shape))]
            values = [struct.unpack('<f', b'\0\0' + b)[0] for b in bits]
            weights[key] = values if len(shape) == 1 else [values[j:j + shape[1]]
                                                            for j in range(0, len(values), shape[1])]
            start = len(payload)
            payload.extend(b''.join(bits))
            header[key] = dict(dtype='BF16', shape=shape, data_offsets=[start, len(payload)])
            index[key] = path.name
        write_shard(path, header, payload)
        shards.append((path, header, payload))
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': index}))
    return weights, shards


def write_shard(path, header, payload):
    header = json.dumps(header, sort_keys=True).encode()
    header += b' ' * (-len(header) % 8)
    path.write_bytes(struct.pack('<Q', len(header)) + header + payload)


def check(binary, backend, root):
    weights, shards = fixture(root)
    prompt, continuation = [2, 11, 5, 2, 8], [12, 4, 1]
    request = root / 'request.json'
    requests = [dict(prompt=prompt, decode_steps=3, continuation=continuation),
                dict(prompt=[10, 3], decode_steps=1)]
    request.write_text(json.dumps(requests))
    reference = []
    for req in requests:
        ids = req['prompt'].copy()
        for step in range(req['decode_steps'] + 1):
            row = oracle(weights, ids)
            reference.append(row)
            if step < req['decode_steps']:
                ids.append(req['continuation'][step] if 'continuation' in req else max(range(13), key=row.__getitem__))
    expected_ids = [max(range(13), key=row.__getitem__) for row in reference]
    capture = root / 'logits.jsonl'
    args = [backend, str(root), str(request)]
    tolerance = 2e-5 if backend == 'scalar' else 2e-4
    for cap in [5, 3, 1]:
        precision = ['--working-precision', 'fp32'] if cap == 3 else []
        result = subprocess.check_output([binary, *precision, *args, str(cap), str(capture)], text=True)
        storage, *steps = map(json.loads, result.splitlines())
        assert all(r['working_precision'] == 'fp32' for r in [storage, *steps])
        assert storage['embedding_bytes'] == 416
        assert storage['tied_duplicate_bytes'] == (0 if backend == 'scalar' else 416)
        assert storage['last_row_f32_bytes'] == 64 and storage['last_row_copy_bytes'] == 0
        assert storage['host_logit_copy_bytes'] == 52
        assert storage['kv_f32_bytes'] == 1024
        assert [step['input_rows'] for step in steps] == [5, 1, 1, 1, 2, 1]
        assert [step['position'] for step in steps] == [5, 6, 7, 8, 2, 3]
        assert [step['chunks'] for step in steps] == [(n + cap - 1) // cap for n in [5, 1, 1, 1, 2, 1]]
        assert [step['argmax'] for step in steps] == expected_ids
        logits = [json.loads(line) for line in capture.read_text().splitlines()]
        assert len(logits) == len(reference) and all(len(row) == 13 for row in logits)
        assert all(math.isfinite(value) for row in logits for value in row)
        error = max(abs(a - b) for row, ref in zip(logits, reference) for a, b in zip(row, ref))
        assert error < tolerance, (cap, error)
        result = subprocess.check_output([binary, *precision, *args, str(cap), '--token-only'], text=True)
        storage, *steps = map(json.loads, result.splitlines())
        assert storage['host_logit_copy_bytes'] == 0
        assert [step['argmax'] for step in steps] == expected_ids
        print(f'{backend} cap={cap} steps=6 max_abs={error:.3g} token IDs match')

    allowed = [7, 2, 4]
    request.write_text(json.dumps([dict(requests[0], allowed_tokens=allowed), requests[1]]))
    result = subprocess.check_output([binary, *args, '3', '--token-only'], text=True)
    storage, *steps = map(json.loads, result.splitlines())
    assert storage['host_logit_copy_bytes'] == 0
    expected = [max(sorted(allowed), key=row.__getitem__) for row in reference[:4]]
    assert [s['argmax'] for s in steps] == expected + expected_ids[4:]
    for ids, error in [([], 'no allowed token'), ([13], 'allowed token outside vocabulary')]:
        request.write_text(json.dumps(dict(requests[0], allowed_tokens=ids)))
        result = subprocess.run([binary, *args, '3', '--token-only'], capture_output=True, text=True)
        assert result.returncode != 0 and error in result.stderr, result.stderr

    path, header, payload = shards[0]
    key = 'model.embed_tokens.weight'
    entry = header[key]
    # ID 6 is not in the prompt: its weight affects only its own output logit.
    offset = entry['data_offsets'][0] + 6 * 16 * 2
    for value in [math.inf, -math.inf, math.nan]:
        modified = payload.copy()
        modified[offset:offset + 2] = struct.pack('<f', value)[2:]
        write_shard(path, header, modified)
        weights[key][6][0] = value
        row = oracle(weights, prompt)
        for mode, fields in [([], {}), (['--token-only'], {}),
                             (['--token-only'], {'allowed_tokens': [3] if math.isnan(value) else [6]})]:
            request.write_text(json.dumps(dict(prompt=prompt, decode_steps=0, **fields)))
            result = subprocess.run([binary, *args, '3', *mode], capture_output=True, text=True)
            if math.isnan(value):
                assert result.returncode != 0 and 'invalid top-k input or output' in result.stderr, result.stderr
            else:
                assert math.isinf(row[6]) and result.returncode == 0, result.stderr
                assert json.loads(result.stdout.splitlines()[-1])['argmax'] == max(fields.get('allowed_tokens', range(13)), key=row.__getitem__)
    print('full-logit and token-only generation accepted both infinities and rejected NaN')
    request.write_text(json.dumps(dict(prompt=prompt, decode_steps=0)))
    for change, message in [({'data_offsets': [1, 417]}, 'overlap or leave a gap'),
                            ({'shape': [16, 13]}, 'expected [13, 16]'),
                            ({'dtype': 'I32'}, 'only dense BF16/F32 supported')]:
        write_shard(path, {**header, key: {**entry, **change}}, payload)
        result = subprocess.run([binary, *args, '3'], capture_output=True, text=True)
        assert result.returncode != 0 and message in result.stderr, result.stderr
    print('rejected shifted offset, transposed shape, and packed dtype')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='qwen25-tiny-') as temp:
        check(sys.argv[1], sys.argv[2], Path(temp))
