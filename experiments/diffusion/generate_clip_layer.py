from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import save_file
from transformers import CLIPTextConfig
from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask
from transformers.models.clip.modeling_clip import CLIPEncoderLayer


def causal(x):
    return _create_4d_causal_attention_mask(x.shape[:2], x.dtype, device=x.device)


def sequential_sum(x):
    values = np.cumsum(x.numpy(), axis=-1)
    return torch.from_numpy(values[..., -1:].copy())


def sequential_matmul(a, b):
    # Bound the product temporary when the inner dimension is 3072.
    columns = b.transpose(-1, -2)
    return torch.stack([sequential_sum(row.unsqueeze(-2) * columns).squeeze(-1)
                        for row in a.unbind(-2)], dim=-2)


def evaluate(layer, x, variant=None):
    sequential = x.dtype == torch.float32
    matmul = sequential_matmul if sequential else torch.matmul
    attn = layer.self_attn
    mlp = layer.mlp

    def norm(module, values):
        eps = 1e-6 if variant == 'epsilon' else module.eps
        if variant == 'no_affine':
            return F.layer_norm(values, (768,), eps=eps)
        if variant == 'swap_affine':
            module = layer.layer_norm2 if module is layer.layer_norm1 else layer.layer_norm1
        if not sequential:
            return F.layer_norm(values, (768,), module.weight, module.bias, eps)
        centered = values - sequential_sum(values) / 768
        variance = sequential_sum(centered.square()) / 768
        return centered / (variance + eps).sqrt() * module.weight + module.bias

    def linear(module, values):
        return matmul(values, module.weight.T) + module.bias

    h = x if variant == 'post_norm' else norm(layer.layer_norm1, x)
    heads = 8 if variant == 'head_count' else attn.num_heads

    def project(module):
        values = matmul(h, module.weight.T)
        if variant != 'no_qkv_bias':
            values = values + module.bias
        if variant == 'no_transpose':
            return values.reshape(2, heads, 77, -1)
        return values.reshape(2, 77, heads, -1).transpose(1, 2)

    q, k, v = map(project, (attn.q_proj, attn.k_proj, attn.v_proj))
    scores = matmul(q * q.shape[-1]**-0.5, k.transpose(-1, -2))
    mask = causal(x)
    if variant == 'transpose_mask':
        mask = mask.transpose(-1, -2)
    elif variant == 'exclude_diagonal':
        mask = mask.clone()
        mask.diagonal(dim1=-2, dim2=-1).fill_(torch.finfo(x.dtype).min)
        mask[:, :, 0, 0] = 0
    if variant not in ('unmasked', 'late_mask'):
        scores = scores + mask
    if sequential:
        exp = (scores - scores.amax(-1, keepdim=True)).exp()
        p = exp / sequential_sum(exp)
    else:
        p = scores.softmax(-1)
    if variant == 'late_mask':
        p = p.tril()
    if not sequential and variant is None:
        effective = p.square().sum(-1).reciprocal()
        print('mean effective keys at 0/1/38/76', effective.mean((0, 1))[[0, 1, 38, 76]].tolist())
    context = matmul(p, v).transpose(1, 2).reshape_as(x)
    y = (h if variant == 'normalized_residual' else x) + linear(attn.out_proj, context)
    if variant == 'post_norm':
        y = norm(layer.layer_norm1, y)
        h = y
    else:
        h = norm(layer.layer_norm2, y)
    hidden = linear(mlp.fc1, h)
    if variant in ('tanh', 'none'):
        hidden = F.gelu(hidden, approximate=variant)
    else:
        hidden = hidden * (1.702 * hidden).sigmoid()
    out = y + linear(mlp.fc2, hidden)
    return norm(layer.layer_norm2, out) if variant == 'post_norm' else out


@torch.inference_mode()
def generate():
    torch.manual_seed(1)
    torch.set_num_threads(1)
    # The eager attention implementation forces softmax to FP32 even on double inputs.
    config = CLIPTextConfig(hidden_size=768, intermediate_size=3072, num_attention_heads=12,
                            hidden_act='quick_gelu', attn_implementation='sdpa')
    print('torch', torch.__version__, 'transformers', transformers.__version__,
          config.hidden_act, config.layer_norm_eps, config.num_attention_heads)
    layer = CLIPEncoderLayer(config).eval()
    for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
        assert proj.bias.abs().max() > 0
    x = torch.randn(2, 77, 768)
    x[:, 1] *= 0.01
    for norm in (layer.layer_norm1, layer.layer_norm2):
        norm.weight.uniform_(0.75, 1.25)
        norm.bias.uniform_(-0.25, 0.25)
    tensors = {'layer.' + name: v.clone() for name, v in layer.state_dict().items()}
    tensors['input'] = x
    single = layer(x, None, causal(x))[0]
    scalar = evaluate(layer, x)
    x = x.double()
    # Transformers fills its mask with finfo(dtype).min before casting it to dtype.
    torch.set_default_dtype(torch.float64)
    reference = layer.double()(x, None, causal(x))[0]
    torch.testing.assert_close(evaluate(layer, x), reference, atol=1e-12, rtol=1e-12)
    fp32 = (single - reference).abs().max()
    seq = (scalar - reference).abs().max()
    limit = torch.tensor([9.128910e-6], dtype=torch.float32)
    print('fp32', fp32.item(), 'sequential', seq.item(), 'limit', limit.item())
    for name, error in (('fp32', fp32), ('sequential', seq)):
        measured = (4 * error).float().item()
        if not 0 < measured <= limit.item():
            raise ValueError(f'expected 0 < 4 x {name} error <= {limit.item()}, got {measured}')
    tensors['output'] = reference.float()
    tensors['limit'] = limit
    for variant in ('unmasked', 'transpose_mask', 'exclude_diagonal', 'late_mask', 'no_qkv_bias',
                    'none', 'tanh', 'post_norm', 'normalized_residual', 'epsilon', 'head_count',
                    'no_transpose', 'no_affine', 'swap_affine'):
        ratio = (evaluate(layer, x, variant) - reference).abs().max() / limit.item()
        print(variant, ratio.item(), 'times limit')
        assert ratio > 1
    path = Path('target/clip_layer.safetensors')
    save_file(tensors, path)
    print(sha256(path.read_bytes()).hexdigest(), path)


if __name__ == '__main__':
    generate()
