"""Export local gpt-oss-20b safetensors into the Rust model caller's layout."""
import json
import math
import struct
import sys
from pathlib import Path


def load_index(root):
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    tensors = {}
    for shard in sorted(set(index.values())):
        path = root / shard
        with path.open('rb') as f:
            length, = struct.unpack('<Q', f.read(8))
            header = json.loads(f.read(length))
        for key, entry in header.items():
            if key == '__metadata__':
                continue
            first, end = entry['data_offsets']
            size = {'BF16': 2, 'U8': 1}[entry['dtype']]
            assert index[key] == shard and key not in tensors
            assert 0 <= first <= end <= path.stat().st_size - 8 - length
            assert end - first == math.prod(entry['shape']) * size
            tensors[key] = path, 8 + length + first, entry['dtype'], entry['shape']
    assert tensors.keys() == index.keys()
    return tensors


def copy_tensor(tensors, key, shape, dtype, out, *, expert=None, widen=False):
    path, offset, disk_type, disk_shape = tensors[key]
    assert disk_type == dtype and disk_shape == ([32] if expert is not None else []) + shape
    length = math.prod(shape) * (2 if dtype == 'BF16' else 1)
    with path.open('rb') as f:
        f.seek(offset + (expert or 0) * length)
        while length:
            size = min(length, 1 << 20)
            data = f.read(size)
            if len(data) != size:
                raise EOFError(key)
            if widen:
                assert dtype == 'BF16'
                wide = bytearray(2 * size)
                wide[2::4], wide[3::4] = data[::2], data[1::2]
                data = wide
            out.write(data)
            length -= size


def export(root, out):
    config = json.loads((root / 'config.json').read_text())
    assert config['layer_types'] == ['sliding_attention', 'full_attention'] * 12
    assert config['hidden_size'] == config['intermediate_size'] == 2880
    assert config['vocab_size'] == 201088 and not config['tie_word_embeddings']
    tensors = load_index(root)
    out.mkdir(exist_ok=False)
    for key, name in [('model.embed_tokens.weight', 'embed_tokens'), ('lm_head.weight', 'lm_head')]:
        with (out / f'{name}.bf16').open('xb') as f:
            copy_tensor(tensors, key, [201088, 2880], 'BF16', f)
    with (out / 'norm.weight.bin').open('xb') as f:
        copy_tensor(tensors, 'model.norm.weight', [2880], 'BF16', f, widen=True)
    for layer in range(24):
        dest = out / f'layer-{layer}'
        dest.mkdir()
        prefix = f'model.layers.{layer}.'
        dense = [('self_attn.sinks', 'self_attn.sinks', [64])]
        for norm in ['input_layernorm.weight', 'post_attention_layernorm.weight']:
            dense.append((norm, norm, [2880]))
        for proj, n, k in [('self_attn.q_proj', 4096, 2880), ('self_attn.k_proj', 512, 2880),
                           ('self_attn.v_proj', 512, 2880), ('self_attn.o_proj', 2880, 4096),
                           ('mlp.router', 32, 2880)]:
            for field, shape in [('weight', [n, k]), ('bias', [n])]:
                dense.append((f'{proj}.{field}', f'{proj}.linear.{field}', shape))
        for key, filename, shape in dense:
            with (dest / f'{filename}.bin').open('xb') as f:
                copy_tensor(tensors, prefix + key, shape, 'BF16', f, widen=True)
        for expert in range(32):
            expert_dir = dest / f'expert-{expert}'
            expert_dir.mkdir()
            for i, (name, rows) in enumerate([('gate_up_proj', 5760), ('down_proj', 2880)], 1):
                key = prefix + f'mlp.experts.{name}'
                with (expert_dir / f'mlp{i}.bin').open('xb') as f:
                    f.write(struct.pack('<II', rows, 90))
                    copy_tensor(tensors, key + '_blocks', [rows, 90, 16], 'U8', f, expert=expert)
                    copy_tensor(tensors, key + '_scales', [rows, 90], 'U8', f, expert=expert)
                with (expert_dir / f'b{i}.bin').open('xb') as f:
                    copy_tensor(tensors, key + '_bias', [rows], 'BF16', f, expert=expert, widen=True)


if __name__ == '__main__':
    root, out = map(Path, sys.argv[1:])
    export(root, out)
