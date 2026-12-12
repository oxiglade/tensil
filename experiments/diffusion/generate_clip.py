import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel


@torch.inference_mode()
def generate():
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
    ids = torch.tensor([[0, 2, 1, 1, 1, 1, 1], [0, 41, 83, 41, 6, 117, 2]])
    Path('target/clip-ids.json').write_text(json.dumps(ids.tolist()))
    state['original'] = model(ids).last_hidden_state.contiguous()
    for name, pos in [('last', -1), ('first', 0)]:
        changed = ids.clone()
        changed[1, pos] = 999
        state[name] = model(changed).last_hidden_state.contiguous()
    with patch('transformers.models.clip.modeling_clip._create_4d_causal_attention_mask', return_value=None):
        state['unmasked'] = model(ids).last_hidden_state.contiguous()
    for layer in model.text_model.encoder.layers:
        layer.mlp.activation_fn = torch.nn.GELU()
    state['gelu'] = model(ids).last_hidden_state.contiguous()
    path = Path('target/clip.safetensors')
    save_file(state, path)
    path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    generate()
