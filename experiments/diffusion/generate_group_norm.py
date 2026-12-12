from hashlib import sha256
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import Transformer2DModel
from safetensors.torch import save_file


def sequential(x, eps):
    groups = x.numpy().reshape(2, 32, -1)

    def mean(values):
        return np.cumsum(values, axis=-1)[..., -1:] / values.shape[-1]

    centered = groups - mean(groups)
    normalized = centered / np.sqrt(mean(centered * centered) + eps)
    return torch.from_numpy(normalized).reshape_as(x)


@torch.inference_mode()
def generate():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    norm = Transformer2DModel(in_channels=320, num_attention_heads=8, attention_head_dim=40,
                              cross_attention_dim=768, norm_num_groups=32).norm.eval()
    print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'eps', norm.eps)
    norm.weight.uniform_(0.5, 1.5)
    norm.bias.uniform_(-0.5, 0.5)
    scale = torch.logspace(-2, 0, 32).reshape(1, 32, 1)
    shift = torch.linspace(0.5, 7.5, 32) * torch.tensor([[1.0], [-1.0]])
    x = ((torch.randn(2, 32, 40960) + shift.unsqueeze(-1)) * scale).reshape(2, 320, 64, 64)
    tensors = {'input': x, 'norm.weight': norm.weight.clone(), 'norm.bias': norm.bias.clone()}
    single = norm(x)
    scalar = sequential(x, norm.eps) * norm.weight[:, None, None] + norm.bias[:, None, None]
    x = x.double()
    reference = norm.double()(x)
    tensors['output'] = reference.float()

    def errors(y):
        return (y - reference).abs().reshape(2, 32, -1).amax(-1)

    fp32 = errors(single)
    seq = errors(scalar)
    limits = 4 * torch.maximum(fp32, seq)
    tensors['limit'] = limits.float().flatten()
    groups = x.reshape(2, 32, -1)
    var, mean = torch.var_mean(groups, -1, correction=0, keepdim=True)
    for batch in range(2):
        for g in range(32):
            i = batch, g
            print(batch, g, 'mean/sigma', (mean[i].abs() / var[i].sqrt()).item(),
                  'variance', var[i].item(), 'fp32', fp32[i].item(), 'sequential', seq[i].item())
    print('limits', tensors['limit'].tolist())

    def affine(z, weight=norm.weight, bias=norm.bias):
        return z.reshape_as(x) * weight[:, None, None] + bias[:, None, None]

    def normalize(z):
        variance, center = torch.var_mean(z, -1, correction=0, keepdim=True)
        return (z - center) / (variance + norm.eps).sqrt()

    def wrong(name, y):
        ratios = errors(y) / limits
        print(name, 'ratios', ratios.flatten().tolist())
        print(name, 'rejected groups', (ratios > 1).sum().item(), 'max', ratios.max().item())
        assert ratios.max() > 1

    z = normalize(groups)
    torch.testing.assert_close(affine(z), reference)
    wrong('one_group', affine(normalize(x.reshape(2, 1, -1))))
    wrong('per_channel', affine(normalize(x.reshape(2, 320, -1))))
    interleaved = x.reshape(2, 10, 32, -1).transpose(1, 2).flatten(2)
    wrong('interleaved', affine(normalize(interleaved).reshape(2, 32, 10, -1).transpose(1, 2)))
    wrong('channels_last', norm(x.reshape(2, -1, 320).transpose(1, 2)).transpose(1, 2).reshape_as(x))
    pooled = normalize(groups.transpose(0, 1).flatten(1))
    wrong('pooled', affine(pooled.reshape(32, 2, -1).transpose(0, 1)))
    wrong('group_affine', affine(z, norm.weight[::10].repeat_interleave(10),
                                norm.bias[::10].repeat_interleave(10)))
    wrong('resnet_eps', affine((groups - mean) / (var + 1e-5).sqrt()))
    wrong('outside_sqrt', affine((groups - mean) / (var.sqrt() + norm.eps)))
    wrong('sample_variance', affine((groups - mean) / (groups.var(-1, keepdim=True) + norm.eps).sqrt()))
    path = Path('target/group_norm.safetensors')
    save_file(tensors, path)
    print(sha256(path.read_bytes()).hexdigest(), path)


if __name__ == '__main__':
    generate()
