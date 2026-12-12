import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer


def prompt_ids():
    root = Path('target/checkpoint/tokenizer')
    pins = {
        'merges.txt': '38e3006b0c2382dc853454c0643ce3d6f62544c7d6ded433d8d15dab639f0b5b',
        'special_tokens_map.json': 'c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac',
        'tokenizer_config.json': 'bcb9e9b99ade175fd52690228f0bfec7ee69353dc285799555ab16ae298e6501',
        'vocab.json': 'f27915ca8a787e651ea25684f581739403b46354a9a5be29a5afad0112d60d46',
    }
    for name, expected in pins.items():
        assert sha256((root / name).read_bytes()).hexdigest() == expected, name
    tokenizer = CLIPTokenizer.from_pretrained(root, local_files_only=True)
    prompts = ['', 'a lighthouse by the sea']
    ids = tokenizer(prompts, padding='max_length', max_length=77, truncation=True, return_tensors='pt').input_ids
    assert ids[0].tolist() == [0] + [1] * 76
    eos = ids[1].tolist().index(1)
    assert 1 < eos < 40 and (ids[1, eos:] == 1).all()
    Path('target/prompts.json').write_text(json.dumps(prompts))
    return ids


@torch.inference_mode()
def generate(prompt):
    assert transformers.__version__ == '4.57.3'
    root = Path('target/checkpoint/text_encoder')
    config = root / 'config.json'
    weights = root / 'pytorch_model.bin'
    assert sha256(config.read_bytes()).hexdigest() == 'a73785efda6a6b4e54d82c23a87f56d3cd3b7d1c05308167b560e1a216f27ce2'
    assert sha256(weights.read_bytes()).hexdigest() == '9d56720d7eb5270ea803289848671ddcc3de5c80a56641e88148136d2de28ed8'
    torch.set_num_threads(1)
    cfg = CLIPTextConfig.from_json_file(config)
    cfg._attn_implementation = 'eager'
    model = CLIPTextModel(cfg).eval()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    state.pop('text_model.embeddings.position_ids')
    model.load_state_dict(state, strict=True)
    prefix = 'prompt-' if prompt else ''
    ids = prompt_ids() if prompt else torch.tensor([[0, 2, 1, 1, 1, 1, 1], [0, 41, 83, 41, 6, 117, 2]])
    Path(f'target/{prefix}clip-ids.json').write_text(json.dumps(ids.tolist()))
    state['original'] = model(ids).last_hidden_state.contiguous()
    changes = [('last', -1), ('first', 0)]
    if prompt:
        changes.append(('pad', 40))
    for name, pos in changes:
        changed = ids.clone()
        changed[1, pos] = 999
        state[name] = model(changed).last_hidden_state.contiguous()
    with patch('transformers.models.clip.modeling_clip._create_4d_causal_attention_mask', return_value=None):
        state['unmasked'] = model(ids).last_hidden_state.contiguous()
    for layer in model.text_model.encoder.layers:
        layer.mlp.activation_fn = torch.nn.GELU()
    state['gelu'] = model(ids).last_hidden_state.contiguous()
    path = Path(f'target/{prefix}clip.safetensors')
    save_file(state, path)
    path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', action='store_true')
    generate(parser.parse_args().prompt)
