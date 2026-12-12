from hashlib import sha256
from pathlib import Path

import diffusers
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.downsampling import Downsample2D
from safetensors.torch import save_file


def sequential(x, conv, shape):
    columns = F.unfold(x, conv.kernel_size, padding=conv.padding, stride=conv.stride)
    rows = columns.transpose(1, 2).contiguous().numpy()
    result = np.empty((len(x), conv.out_channels, rows.shape[1]), dtype=np.float32)
    condition = np.empty_like(result)
    for channel, kernel in enumerate(conv.weight.flatten(1).numpy()):
        products = rows * kernel
        magnitude = np.abs(products).sum(-1, dtype=np.float64)
        total = products.sum(-1, dtype=np.float64)
        condition[:, channel] = magnitude / np.abs(total)
        np.cumsum(products, axis=-1, out=products)
        result[:, channel] = products[..., -1]
    print('condition p50/p99/max', np.quantile(condition, [.5, .99, 1]))
    return torch.from_numpy(result).reshape(shape) + conv.bias[:, None, None]


@torch.inference_mode()
def generate(name, shape):
    torch.manual_seed(1)
    layer = Downsample2D(shape[1], use_conv=True).eval()
    conv = layer.conv
    print(name, shape, 'stride', conv.stride, 'padding', conv.padding)
    x = torch.randn(shape)
    tensors = {'input': x, 'conv.weight': conv.weight.clone(), 'conv.bias': conv.bias.clone()}
    single = layer(x)
    scalar = sequential(x, conv, single.shape)
    x = x.double()
    reference = layer.double()(x)
    tensors['output'] = reference.float()
    fp32 = (single - reference).abs().max()
    seq = (scalar - reference).abs().max()
    limit = 4 * torch.maximum(fp32, seq)
    print('fp32', fp32.item(), 'sequential', seq.item(), 'limit', limit.item())
    tensors['limit'] = limit.float().reshape(1)

    def wrong(label, y):
        ratio = (y - reference).abs().max() / limit
        print(label, ratio.item(), 'times limit')
        assert ratio > 100

    def apply(w):
        return F.conv2d(x, w, conv.bias, stride=conv.stride, padding=conv.padding)

    w = conv.weight
    wrong('iohw', apply(w.transpose(0, 1)))
    wrong('flipped', apply(w.flip((2, 3))))
    wrong('hw', apply(w.transpose(2, 3)))
    wrong('no_bias', reference - conv.bias[:, None, None])
    wrong('channels_last', layer(x.reshape(len(x), *shape[2:], shape[1]).permute(0, 3, 1, 2)))
    shifted = F.pad(x, (0, 1, 0, 1))
    wrong('row_phase', layer(shifted[:, :, 1:, :-1]))
    asymmetric = F.conv2d(shifted, w, conv.bias, stride=conv.stride)
    if asymmetric.shape == reference.shape:
        wrong('vae_padding', asymmetric)
    else:
        print('vae_padding', asymmetric.shape, 'instead of', reference.shape)
    path = Path('target') / f'{name}.safetensors'
    save_file(tensors, path)
    print(sha256(path.read_bytes()).hexdigest(), path)


if __name__ == '__main__':
    print('torch', torch.__version__, 'diffusers', diffusers.__version__)
    torch.set_num_threads(1)
    generate('downsample_odd', (1, 4, 5, 9))
    generate('downsample', (2, 320, 64, 64))
