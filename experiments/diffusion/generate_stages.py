from hashlib import sha256
from pathlib import Path

import diffusers
import torch
from diffusers import UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor, Attention
from safetensors.torch import save_file


@torch.inference_mode()
def generate():
    torch.manual_seed(1)
    net = UNet2DConditionModel(
        block_out_channels=(64, 128, 256, 256),
        down_block_types=('CrossAttnDownBlock2D',) * 3 + ('DownBlock2D',),
        up_block_types=('UpBlock2D',) + ('CrossAttnUpBlock2D',) * 3,
        cross_attention_dim=48,
        attention_head_dim=8,
        layers_per_block=2,
        norm_num_groups=32,
    ).eval()
    net.set_attn_processor(AttnProcessor())
    blocks = [*net.down_blocks, net.mid_block, *net.up_blocks]
    for block, width in zip(blocks, [8, 16, 32, None, 32, None, 32, 16, 8], strict=True):
        heads = {(m.heads, m.to_q.out_features // m.heads) for m in block.modules() if isinstance(m, Attention)}
        print(type(block).__name__, 'heads and width', heads)
        assert heads == ({(8, width)} if width else set())
    latent = torch.randn(1, 4, 8, 16)
    text = torch.randn(2, 11, 48)
    norms = [m for m in net.modules() if isinstance(m, (torch.nn.GroupNorm, torch.nn.LayerNorm))]
    assert net.conv_norm_out in norms
    for layer in norms:
        layer.weight.uniform_(0.8, 1.2)
        layer.bias.uniform_(-0.2, 0.2)
    tensors = net.state_dict()
    for name, value in tensors.items():
        assert value.min() < value.max(), name
    tensors.update(latent=latent, text=text)

    def predict(x, context):
        u, c = net(x.repeat(2, 1, 1, 1), 801, encoder_hidden_states=context).sample.chunk(2)
        return torch.cat((u, c, u + 3.5 * (c - u)))

    single = predict(latent, text)
    net.double()
    reference = predict(latent.double(), text.double())
    limit = 4 * (single - reference).abs().flatten(1).amax(1)
    print('limits u, c, guided', limit.tolist())
    assert (reference[0] - reference[1]).abs().max() > 100 * limit.max()
    block = net.down_blocks[0].attentions[0].transformer_blocks[0]
    block.norm1, block.norm2 = block.norm2, block.norm1
    swapped = predict(latent.double(), text.double())
    ratio = (swapped - reference).abs().flatten(1).amax(1) / limit
    print('swapped norms, times limit', ratio.tolist())
    assert ratio.min() > 100
    tensors.update(output=reference.float(), limit=limit.float())
    path = Path('target/stages.safetensors')
    save_file(tensors, path)
    print(sha256(path.read_bytes()).hexdigest(), path)


if __name__ == '__main__':
    print('torch', torch.__version__, 'diffusers', diffusers.__version__)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    generate()
